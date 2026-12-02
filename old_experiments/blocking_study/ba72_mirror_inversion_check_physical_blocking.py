"""BA72 mirror-to-target mapping, physical units, WITH blocking from AZ70/AZ71.

Same plot as `ba72_mirror_inversion_check_physical.py` (mirror surface,
bottom-half-only, top-half-only, merged; colour = continuous mirror height,
blue=bottom, red=top; axes in metres over the full target-plate extent, up =
up), but with BA72's real neighbours AZ70/AZ71 set to VERTICAL (tilt=0, max
blocking per `aimed_neighbour_surfaces`) and blocking switched on via
`brute_blocking.exact_blocking()` (ARTIST's own LBVH blocking filter is known
buggy -- see project_artist_lbvh_blocking_bug.md).

Any mirror surface point whose rays are MORE THAN 50% blocked (averaged over
its `--rays` rays) is drawn in BLACK instead of its height-gradient colour --
in the mirror-surface panel (the blocked point itself) and in every target
panel (where that point's ray would have landed, before blocking removed it).

Usage
-----
    python ba72_mirror_inversion_check_physical_blocking.py --surface real   # "Deflectometry ON"
    python ba72_mirror_inversion_check_physical_blocking.py --surface ideal  # "Deflectometry OFF"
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

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import aimed_neighbour_surfaces, one_hot_mask  # noqa: E402
from brute_blocking import capture_blocking_mask, capture_target_intersections, exact_blocking  # noqa: E402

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
BITMAP_RESOLUTION = 256  # artist.util.indices.bitmap_resolution default
BLOCKED_THRESHOLD = 0.5  # fraction of a point's rays that must be blocked to call the point "blocked"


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

    local_xy = hg.surface_points[hel_idx, :, :2].detach().cpu().numpy()

    surfaces = aimed_neighbour_surfaces(
        hg, scenario, sun[0], target_index, device,
        fixed_tilt_rows=blocker_rows, fixed_tilt=0.0,  # vertical, max block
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
        with exact_blocking(), capture_blocking_mask() as blk, capture_target_intersections() as captured:
            _, _, _, bf = ray_tracer.trace_rays(
                incident_ray_directions=sun, active_heliostats_mask=mask,
                target_area_indices=tgt, device=device,
            )
    print(f"blocked fraction (rays) = {1.0 - bf.item():.4f}")

    # blk["blocked"]: [1, n_rays, n_points], ~1 = blocked. Average over rays -> per-point blocked frac.
    per_point_blocked = blk["blocked"][0].mean(dim=0).cpu().numpy()
    blocked = per_point_blocked > BLOCKED_THRESHOLD
    print(f"mirror points blocked (>{BLOCKED_THRESHOLD*100:.0f}% of their rays): {blocked.mean() * 100:.1f} %")

    e_px = captured["bitmap_e"][0].mean(dim=0).cpu().numpy()
    u_px = captured["bitmap_u"][0].mean(dim=0).cpu().numpy()
    e = e_px / (BITMAP_RESOLUTION - 1) * width_m
    u = u_px / (BITMAP_RESOLUTION - 1) * height_m

    mirror_height = local_xy[:, 1]
    bottom_mask = mirror_height < 0.0
    top_mask = ~bottom_mask
    corr = np.corrcoef(mirror_height[~blocked], u[~blocked])[0, 1]
    vmin, vmax = float(mirror_height.min()), float(mirror_height.max())

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))

    ax = axes[0, 0]
    sc = ax.scatter(local_xy[~blocked, 0], local_xy[~blocked, 1], c=mirror_height[~blocked], cmap="coolwarm",
                     s=4, linewidths=0, vmin=vmin, vmax=vmax, zorder=1)
    ax.scatter(local_xy[blocked, 0], local_xy[blocked, 1], c="black", s=4, linewidths=0, zorder=2,
               label=f"blocked by {'/'.join(BLOCKER_NAMES)} (vertical)")
    ax.set_title(f"{HELIOSTAT_ID} mirror surface\n(colour = local height; black = blocked point)")
    ax.set_xlabel("mirror width [m]"); ax.set_ylabel("mirror height [m]")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=7)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="mirror height [m]")

    def _target_panel(ax, mask_, title):
        keep = mask_ & ~blocked
        blk_ = mask_ & blocked
        sc = ax.scatter(e[keep], u[keep], c=mirror_height[keep], cmap="coolwarm", s=4, linewidths=0,
                         vmin=vmin, vmax=vmax, zorder=1)
        ax.scatter(e[blk_], u[blk_], c="black", s=4, linewidths=0, zorder=2,
                   label="would-be rays from blocked points")
        ax.set_title(title)
        ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
        ax.set_ylabel("target u [m] (up)")
        ax.set_aspect("equal")
        ax.set_xlim(0, width_m)
        ax.set_ylim(0, height_m)
        ax.legend(loc="upper right", fontsize=7)
        return sc

    _target_panel(axes[0, 1], bottom_mask, "Rays from BOTTOM-half mirror points only\n(blue, mirror height < 0)")
    _target_panel(axes[1, 0], top_mask, "Rays from TOP-half mirror points only\n(red, mirror height > 0)")
    sc_merged = _target_panel(axes[1, 1], np.ones_like(bottom_mask, dtype=bool),
                               "Merged: rays from ALL mirror points\n(same colour scale)")
    fig.colorbar(sc_merged, ax=axes[1, 1], fraction=0.046, pad=0.04, label="mirror height [m] (source point)")

    fig.suptitle(
        f"{HELIOSTAT_ID} - Deflectometry {label} - {'/'.join(BLOCKER_NAMES)} VERTICAL (blocking on)\n"
        f"unblocked-only correlation(mirror-height, target-u) = {corr:.3f}, "
        f"blocked fraction = {1.0 - bf.item():.1%}, target plate {width_m:.2f} m x {height_m:.2f} m, up = up"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=3.0)
    out = OUT_DIR / f"ba72_mirror_inversion_check_physical_blocking_{args.surface}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")
    print(f"unblocked-only correlation(mirror_height, target_u_metres) = {corr:.4f}")


if __name__ == "__main__":
    main()
