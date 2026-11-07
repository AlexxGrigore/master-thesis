"""BA72 mirror-to-target mapping, coloured by facet, physical units.

Same 2x2 layout as `mirror_inversion_check_physical.py` (mirror surface,
bottom-half-only, top-half-only, merged), same BA72 setup (own neighbourhood
scenario with real deflectometry, trained Stage-1 kinematics, fixed sun
direction) as `ba72_mirror_inversion_check_by_facet.py` -- but every point is
coloured by which of the 4 facets it came from (one colour gradient per
facet, corner-to-corner) instead of by continuous mirror height, and the
target axes are in metres over the FULL target-plate extent with u increasing
upward (no `invert_yaxis()` -- see mirror_inversion_check_physical.py's
docstring for why that matters).

"Bottom-half"/"top-half" here means the bottom-row facets (bottom-left +
bottom-right) vs. the top-row facets (top-left + top-right), matching the
physical mirror-height split used in the non-faceted version.

Usage
-----
    python ba72_mirror_inversion_check_by_facet_physical.py --surface real   # "Deflectometry ON"
    python ba72_mirror_inversion_check_by_facet_physical.py --surface ideal  # "Deflectometry OFF"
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
from matplotlib.lines import Line2D  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import one_hot_mask  # noqa: E402
from brute_blocking import capture_target_intersections  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
HELIOSTAT_ID = "BA72"
TARGET_NAME = "solar_tower_juelich_lower"
NEIGHBOURHOOD_DIR = _ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID
STAGE1_CHECKPOINT = (
    _ROOT / "outputs" / "new_mapping_function" / "ba72_occlusion" / "stage1_only"
    / "stage1_checkpoint.pt"
)
OUT_DIR = _ROOT / "outputs" / "new_mapping_function" / "ba72_occlusion" / "plots"
SUN_INCIDENT_RAY_DIRECTION = [0.037787847220897675, 0.4960194528102875, -0.8674888014793396, 0.0]
BITMAP_RESOLUTION = 256  # artist.util.indices.bitmap_resolution default

# facet_id 0..3 layout, per project_facet_plot_verified_real_inversion.md
FACET_LABELS = ["top-left", "top-right", "bottom-left", "bottom-right"]
FACET_CMAPS = ["Blues", "Greens", "Reds", "Oranges"]
BOTTOM_FACETS = [2, 3]
TOP_FACETS = [0, 1]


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
    scenario.set_number_of_rays(3)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kinematic = hg.kinematics
    hel_idx = hg.names.index(HELIOSTAT_ID)
    n_hel = hg.number_of_heliostats
    load_stage1_kinematics(kinematic, device)

    sun = torch.tensor(SUN_INCIDENT_RAY_DIRECTION, dtype=torch.float, device=device).view(1, 4)
    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)
    mask = one_hot_mask(hel_idx, 1, n_hel, device)

    # Planar target-area dimensions in metres: [width (e), height (u)].
    planar_areas = next(t for t in scenario.solar_tower.target_areas if hasattr(t, "dimensions"))
    target_name = _target_name_lookup(scenario, target_index)
    planar_index = planar_areas.names.index(target_name)
    width_m, height_m = planar_areas.dimensions[planar_index].tolist()

    local_xy = hg.surface_points[hel_idx, :, :2].detach().cpu().numpy()
    n_facets = hg.number_of_facets_per_heliostat
    n_points = local_xy.shape[0]
    points_per_facet = n_points // n_facets
    facet_id = np.repeat(np.arange(n_facets), points_per_facet)
    assert facet_id.shape[0] == n_points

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
        with capture_target_intersections() as captured:
            ray_tracer.trace_rays(
                incident_ray_directions=sun, active_heliostats_mask=mask,
                target_area_indices=tgt, device=device,
            )

    e_px = captured["bitmap_e"][0].mean(dim=0).cpu().numpy()
    u_px = captured["bitmap_u"][0].mean(dim=0).cpu().numpy()
    e = e_px / (BITMAP_RESOLUTION - 1) * width_m
    u = u_px / (BITMAP_RESOLUTION - 1) * height_m
    mirror_height = local_xy[:, 1]

    def _facet_gradient_kwargs(f: int):
        h = mirror_height[facet_id == f]
        vmin, vmax = (0.0, float(h.max())) if abs(h.max()) >= abs(h.min()) else (float(h.min()), 0.0)
        return dict(cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))

    ax = axes[0, 0]
    for f in range(n_facets):
        pts = facet_id == f
        ax.scatter(local_xy[pts, 0], local_xy[pts, 1], c=mirror_height[pts], s=4, linewidths=0,
                   **_facet_gradient_kwargs(f))
    ax.set_title(f"{HELIOSTAT_ID} mirror surface\n(colour = facet, gradient = local height within facet)")
    ax.set_xlabel("mirror width [m]"); ax.set_ylabel("mirror height [m]")
    ax.set_aspect("equal")

    def _target_panel(ax, facets, title):
        for f in facets:
            pts = facet_id == f
            ax.scatter(e[pts], u[pts], c=mirror_height[pts], s=4, linewidths=0,
                       **_facet_gradient_kwargs(f))
        ax.set_title(title)
        ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
        ax.set_ylabel("target u [m] (up)")
        ax.set_aspect("equal")
        ax.set_xlim(0, width_m)
        ax.set_ylim(0, height_m)

    _target_panel(axes[0, 1], BOTTOM_FACETS, "Rays from BOTTOM-row facets only\n(bottom-left + bottom-right)")
    _target_panel(axes[1, 0], TOP_FACETS, "Rays from TOP-row facets only\n(top-left + top-right)")
    _target_panel(axes[1, 1], range(n_facets), "Merged: rays from ALL facets\n(same 4 colour gradients)")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=plt.get_cmap(FACET_CMAPS[i])(0.7), markersize=8, label=FACET_LABELS[i])
        for i in range(n_facets)
    ]
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=4.0)
    fig.legend(handles=legend_handles, loc="upper center", ncol=n_facets, bbox_to_anchor=(0.5, 0.97), fontsize=9)

    fig.suptitle(
        f"{HELIOSTAT_ID} - Deflectometry {label} - per facet, physical units\n"
        f"target plate: {width_m:.2f} m (e) x {height_m:.2f} m (u), up = up",
        y=1.04,
    )
    out = OUT_DIR / f"ba72_mirror_inversion_check_by_facet_physical_{args.surface}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
