"""Facet-coloured variant of `ba72_mirror_inversion_check.py`.

Same BA72 setup (own neighbourhood scenario, trained Stage-1 kinematics,
fixed sun direction) as the original ON/OFF slides, but every surface point
is coloured by which of the 4 facets it belongs to instead of by continuous
mirror height, and rays are split by facet row instead of by height sign.

Usage
-----
    python ba72_mirror_inversion_check_by_facet.py --surface real   # "Deflectometry ON"
    python ba72_mirror_inversion_check_by_facet.py --surface ideal  # "Deflectometry OFF"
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
from matplotlib.colors import ListedColormap  # noqa: E402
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

FACET_LABELS = ["top-left", "top-right", "bottom-left", "bottom-right"]
FACET_COLOURS = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
FACET_CMAPS = ["Blues", "Greens", "Reds", "Oranges"]


def load_stage1_kinematics(kinematic, device: torch.device) -> None:
    ckpt = torch.load(STAGE1_CHECKPOINT, map_location=device)
    kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
    kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
    kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
    kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
    kinematic._base_position_deviation = ckpt["base_pos"].clone().to(device)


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

    e = captured["bitmap_e"][0].mean(dim=0).cpu().numpy()
    u = captured["bitmap_u"][0].mean(dim=0).cpu().numpy()
    mirror_height = local_xy[:, 1]

    e_lim = (e.min() - 5, e.max() + 5)
    u_lim = (u.min() - 5, u.max() + 5)  # NOT inverted: raw u is unflipped, large u = physically higher

    fig = plt.figure(figsize=(11, 15))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.15, 1.15], hspace=0.32, wspace=0.28)

    ax0 = fig.add_subplot(gs[0, :])
    for f in range(n_facets):
        pts = facet_id == f
        h = mirror_height[pts]
        vmin, vmax = (0, h.max()) if abs(h.max()) >= abs(h.min()) else (h.min(), 0)
        ax0.scatter(local_xy[pts, 0], h, c=h, cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax,
                    s=4, linewidths=0)
    ax0.set_title(f"{HELIOSTAT_ID} mirror surface\n(colour = facet, gradient = local height within facet)")
    ax0.set_xlabel("mirror width [m]"); ax0.set_ylabel("mirror height [m]")
    ax0.set_aspect("equal")

    rng = np.random.default_rng(0)
    for f in range(n_facets):
        row, col = divmod(f, 2)
        ax = fig.add_subplot(gs[1 + row, col])
        ax.scatter(e, u, color="lightgrey", s=3, linewidths=0, alpha=0.5, zorder=1)

        pts = np.flatnonzero(facet_id == f)
        pts = rng.permutation(pts)
        h = mirror_height[pts]
        vmin, vmax = (0, h.max()) if abs(h.max()) >= abs(h.min()) else (h.min(), 0)
        ax.scatter(e[pts], u[pts], c=h, cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax,
                   s=4, linewidths=0, zorder=2)

        ax.set_title(f"{FACET_LABELS[f]} facet\nhighlighted against all rays (grey)")
        ax.set_xlabel("bitmap e [px]"); ax.set_ylabel("bitmap u [px] (up -->)")
        ax.set_aspect("equal")
        ax.set_xlim(*e_lim)
        ax.set_ylim(*u_lim)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=FACET_COLOURS[i], markersize=8, label=FACET_LABELS[i])
        for i in range(n_facets)
    ] + [Line2D([0], [0], marker="o", color="w", markerfacecolor="lightgrey", markersize=8, label="all other rays")]
    fig.legend(handles=legend_handles, loc="upper center", ncol=len(legend_handles), bbox_to_anchor=(0.5, 0.985), fontsize=9)

    fig.suptitle(f"{HELIOSTAT_ID} - Deflectometry {label} - per facet", y=1.01)
    out = OUT_DIR / f"ba72_mirror_inversion_check_by_facet_{args.surface}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
