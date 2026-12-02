"""BA72 centroid trajectory as AZ70/AZ71 tilt from horizontal to vertical, physical units.

Sweeps the AZ70/AZ71 neighbour tilt from 1.0 (horizontal, no blocking) down
to 0.0 (vertical, max blocking) in `--n-steps` increments, tracing the actual
flux bitmap at each step and computing its centroid directly from the ray
tracer's own bitmap_u/e (bottom-left origin, u increasing upward) -- NOT via
ARTIST's `bitmap_coordinates_to_target_coordinates`, which inverts the u axis
relative to how the bitmap was actually filled (see
project_artist_bitmap_to_world_u_sign_bug.md: verified on this exact
BA72/AZ70/AZ71 setup, world-Z said blocking moves the centroid DOWN by 0.177m
while the native bitmap convention says it moves UP by 0.178m -- same
magnitude, opposite sign).

Plots the centroid trajectory (coloured by tilt) over the no-blocking flux
image, in physical units (metres) over the full target-plate extent, up = up.

Usage
-----
    python ba72_centroid_tilt_sweep_physical.py --surface real   # "Deflectometry ON"
    python ba72_centroid_tilt_sweep_physical.py --surface ideal  # "Deflectometry OFF"
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import aimed_neighbour_surfaces, one_hot_mask  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
HELIOSTAT_ID = "BA72"
BLOCKER_NAMES = ["AZ70", "AZ71"]
TARGET_NAME = "solar_tower_juelich_lower"
NEIGHBOURHOOD_DIR = _ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID
STAGE1_CHECKPOINT = (
    _ROOT / "outputs" / "new_mapping_function" / "ba72_occlusion" / "stage1_only"
    / "stage1_checkpoint.pt"
)
OUT_DIR = _ROOT / "outputs" / "new_mapping_function" / "ba72_occlusion" / "plots"
SUN_INCIDENT_RAY_DIRECTION = [0.037787847220897675, 0.4960194528102875, -0.8674888014793396, 0.0]


def load_stage1_kinematics(kinematic, device: torch.device) -> None:
    ckpt = torch.load(STAGE1_CHECKPOINT, map_location=device)
    kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
    kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
    kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
    kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
    kinematic._base_position_deviation = ckpt["base_pos"].clone().to(device)


def _target_name_lookup(scenario, target_index: int) -> str:
    names = []
    for group in scenario.solar_tower.target_areas:
        names.extend(group.names)
    return names[target_index]


def render(hg, scenario, sun, tgt, aim_point, mask, blocker_rows, tilt, device):
    surfaces = aimed_neighbour_surfaces(
        hg, scenario, sun[0], int(tgt.item()), device,
        fixed_tilt_rows=blocker_rows, fixed_tilt=tilt,
    )
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point, incident_ray_directions=sun,
            active_heliostats_mask=mask, device=device,
        )
        ray_tracer = HeliostatRayTracer(
            scenario=scenario, heliostat_group=hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=7,
        )
        ray_tracer.blocking_active = True
        ray_tracer.blocking_heliostat_surfaces_active = surfaces
        with exact_blocking():
            flux, _, _, bf = ray_tracer.trace_rays(
                incident_ray_directions=sun, active_heliostats_mask=mask,
                target_area_indices=tgt, device=device,
            )
    return flux[0].detach().cpu(), float(1.0 - bf.item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", choices=["real", "ideal"], required=True)
    parser.add_argument("--n-steps", type=int, default=20)
    parser.add_argument("--rays", type=int, default=10)
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    scenario_path = NEIGHBOURHOOD_DIR / ("scenario.h5" if args.surface == "real" else "scenario_ideal.h5")
    label = "ON" if args.surface == "real" else "OFF"

    device = get_device()
    with h5py.File(scenario_path) as fh:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([100, 100]),
        )
    scenario.set_number_of_rays(args.rays)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kinematic = hg.kinematics
    hel_idx = hg.names.index(HELIOSTAT_ID)
    n_hel = hg.number_of_heliostats
    blocker_rows = [hg.names.index(b) for b in BLOCKER_NAMES]
    load_stage1_kinematics(kinematic, device)

    sun = torch.tensor(SUN_INCIDENT_RAY_DIRECTION, dtype=torch.float, device=device).view(1, 4)
    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)
    mask = one_hot_mask(hel_idx, 1, n_hel, device)

    planar_areas = next(t for t in scenario.solar_tower.target_areas if hasattr(t, "dimensions"))
    target_name = _target_name_lookup(scenario, target_index)
    planar_index = planar_areas.names.index(target_name)
    width_m, height_m = planar_areas.dimensions[planar_index].tolist()

    tilts = np.linspace(1.0, 0.0, args.n_steps)  # horizontal (no block) -> vertical (max block)
    records = []
    flux_horizontal = None
    for tilt in tilts:
        flux, bf = render(hg, scenario, sun, tgt, aim_point, mask, blocker_rows, float(tilt), device)
        if flux_horizontal is None:
            flux_horizontal = flux
        bc = get_center_of_mass(bitmaps=flux.unsqueeze(0))
        e_px, u_px = float(bc[0, 0]), float(bc[0, 1])
        res_u, res_e = flux.shape
        e_m = e_px / (res_e - 1) * width_m
        u_m = u_px / (res_u - 1) * height_m
        records.append({"tilt": float(tilt), "blocked_fraction": bf, "e_m": e_m, "u_m": u_m})
        print(f"tilt={tilt:.3f}  blocked={bf*100:5.2f}%  centroid=({e_m:.3f}, {u_m:.3f}) m")

    e_arr = np.array([r["e_m"] for r in records])
    u_arr = np.array([r["u_m"] for r in records])
    tilt_arr = np.array([r["tilt"] for r in records])
    bf_arr = np.array([r["blocked_fraction"] for r in records])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2))

    norm_bg = (flux_horizontal / flux_horizontal.sum()).numpy()
    ax1.imshow(norm_bg, cmap="Greys", origin="lower", extent=[0, width_m, 0, height_m],
               aspect="equal", alpha=0.6)
    ax1.plot(e_arr, u_arr, "-", c="gray", lw=1.2, alpha=0.7, zorder=4)
    sc = ax1.scatter(e_arr, u_arr, c=tilt_arr, cmap="viridis_r", s=70, zorder=5,
                      label="centroid (colour = tilt)")
    ax1.scatter(e_arr[0], u_arr[0], marker="o", s=110, c="deepskyblue", edgecolor="k", linewidths=0.8,
                zorder=6, label="no blocking (horizontal)")
    ax1.scatter(e_arr[-1], u_arr[-1], marker="X", s=110, c="red", edgecolor="k", linewidths=0.8,
                zorder=6, label="max blocking (vertical)")
    ax1.set_title("Centroid trajectory over no-blocking flux image")
    ax1.set_xlabel("target e [m] (as seen standing in field, facing tower)")
    ax1.set_ylabel("target u [m] (up)")
    ax1.set_aspect("equal")
    pad_e = max(0.4, (e_arr.max() - e_arr.min()) * 0.6)
    pad_u = max(0.4, (u_arr.max() - u_arr.min()) * 0.6)
    ax1.set_xlim(e_arr.min() - pad_e, e_arr.max() + pad_e)
    ax1.set_ylim(u_arr.min() - pad_u, u_arr.max() + pad_u)
    ax1.legend(loc="upper right", fontsize=8)
    fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04, label="tilt (1=horizontal/no block, 0=vertical/max block)")

    ax2.plot(bf_arr * 100, u_arr, "-o", c="tab:blue", ms=4)
    ax2.scatter(bf_arr[0] * 100, u_arr[0], marker="o", s=110, c="deepskyblue", edgecolor="k", linewidths=0.8, zorder=5)
    ax2.scatter(bf_arr[-1] * 100, u_arr[-1], marker="X", s=110, c="red", edgecolor="k", linewidths=0.8, zorder=5)
    ax2.set_title("Centroid height vs. blocked fraction")
    ax2.set_xlabel("blocked fraction of rays [%]")
    ax2.set_ylabel("target u [m] (up)")

    total_shift = float(np.hypot(e_arr[-1] - e_arr[0], u_arr[-1] - u_arr[0]))
    direction = "UP" if u_arr[-1] > u_arr[0] else "DOWN"
    fig.suptitle(
        f"{HELIOSTAT_ID} - Deflectometry {label} - {'/'.join(BLOCKER_NAMES)} tilt sweep, "
        f"{args.n_steps} steps, horizontal -> vertical\n"
        f"centroid shift = {total_shift * 1000:.1f} mm, direction = {direction} "
        f"(u: {u_arr[0]:.3f} m -> {u_arr[-1]:.3f} m), blocked fraction: {bf_arr[0]:.1%} -> {bf_arr[-1]:.1%}"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = OUT_DIR / f"ba72_centroid_tilt_sweep_physical_{args.surface}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")
    print(f"total centroid shift = {total_shift*1000:.2f} mm, direction = {direction}")


if __name__ == "__main__":
    main()
