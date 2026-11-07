"""BA72 raytraced flux image, unblocked vs. blocked (AZ70/AZ71 vertical), physical units.

Renders the actual flux bitmap (not a per-point scatter) at two neighbour
tilts -- horizontal (tilt=1, no blocking) and vertical (tilt=0, max blocking,
`aimed_neighbour_surfaces(..., fixed_tilt=0.0)`) -- for BA72's own
neighbourhood scenario, real or ideal surface. Both images are divided by the
UNBLOCKED image's own peak intensity, so values run [0, 1] with the unblocked
panel peaking at 1.0 -- the blocked panel's lower peak then directly shows
how much intensity blocking removed, on one shared colour scale. Shown in
physical units (metres) over the full target-plate extent with
`origin="lower"` so u increases upward (`get_center_of_mass`/the raytracer's
own bitmap layout puts row 0 = target's bottom edge -- see
mirror_inversion_check_physical.py's docstring for why `origin="upper"`
would be backwards here).

Usage
-----
    python ba72_flux_comparison_physical.py --surface real   # "Deflectometry ON"
    python ba72_flux_comparison_physical.py --surface ideal  # "Deflectometry OFF"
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

    flux_unblocked, bf_unblocked = render(hg, scenario, sun, tgt, aim_point, mask, blocker_rows, 1.0, device)
    flux_blocked, bf_blocked = render(hg, scenario, sun, tgt, aim_point, mask, blocker_rows, 0.0, device)
    print(f"blocked fraction: unblocked={bf_unblocked:.4f}  vertical-blocked={bf_blocked:.4f}")

    # Normalized to [0, 1] by the UNBLOCKED image's own peak, so both panels share one scale and
    # the blocked panel's lower peak directly shows the intensity lost to blocking.
    peak = float(flux_unblocked.max())
    norm_unblocked = (flux_unblocked / peak).numpy()
    norm_blocked = (flux_blocked / peak).numpy()
    vmax = 1.0

    def _cent_m(flux_2d: torch.Tensor) -> tuple[float, float]:
        bc = get_center_of_mass(bitmaps=flux_2d.unsqueeze(0))
        e_px, u_px = float(bc[0, 0]), float(bc[0, 1])
        res_u, res_e = flux_2d.shape
        return e_px / (res_e - 1) * width_m, u_px / (res_u - 1) * height_m

    cent_unblocked = _cent_m(flux_unblocked)
    cent_blocked = _cent_m(flux_blocked)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, img, cent, bf, title in zip(
        axes, [norm_unblocked, norm_blocked], [cent_unblocked, cent_blocked],
        [bf_unblocked, bf_blocked],
        [f"no blocking ({'/'.join(BLOCKER_NAMES)} horizontal)", f"blocked ({'/'.join(BLOCKER_NAMES)} vertical)"],
    ):
        im = ax.imshow(img, cmap="inferno", origin="lower", vmin=0, vmax=vmax,
                        extent=[0, width_m, 0, height_m], aspect="equal")
        ax.scatter(*cent, marker="+", s=160, c="deepskyblue", linewidths=2.2, zorder=5, label="centroid")
        ax.set_title(f"{title}\nblocked fraction = {bf:.1%}")
        ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
        ax.set_ylabel("target u [m] (up)")
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="flux density / unblocked peak [0-1]")

    fig.suptitle(
        f"{HELIOSTAT_ID} - Deflectometry {label} - flux comparison, {'/'.join(BLOCKER_NAMES)} horizontal vs. vertical\n"
        f"centroid: no-block ({cent_unblocked[0]:.2f}, {cent_unblocked[1]:.2f}) m -> "
        f"blocked ({cent_blocked[0]:.2f}, {cent_blocked[1]:.2f}) m, "
        f"target plate {width_m:.2f} m x {height_m:.2f} m"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = OUT_DIR / f"ba72_flux_comparison_physical_{args.surface}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")
    print(f"centroid no-block = {cent_unblocked} m, blocked = {cent_blocked} m")


if __name__ == "__main__":
    main()
