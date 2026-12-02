"""Show the centroid-vs-true-aim gap directly on two flux images.

Companion to `be25_centroid_scatter_no_blocking.py`: that script summarizes
the gap numerically across 99 sun positions. This picks the two most extreme
samples from that sweep's own results -- the one whose centroid sits
furthest EAST of the true aim point, and the one furthest WEST -- and renders
their flux images side by side, with the true aim point (where the mirror's
ideal normal reflection intersects the target) and the actual flux centroid
both marked, so the shift is visible directly on the image, not just as a
number.

Uses BE25's real deflectometry surface, no blocking, same convention as the
scatter sweep. Rays are higher here than in the sweep purely for a cleaner
image; the centroid is recomputed at this resolution (not copied from the
sweep) so the marker matches what is actually drawn.

Usage
-----
    python be25_centroid_flux_examples.py
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from blocking_utils import one_hot_mask  # noqa: E402
from heliostat_context import load_neighbourhood_scenario, target_plate_dimensions  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from utils.synth_data import apply_perturbations  # noqa: E402
from be25_centroid_scatter_no_blocking import (  # noqa: E402
    ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape, calibrated_sunshape_std_mrad,
    load_stored_perturbation,
)

log = logging.getLogger(__name__)

TARGET_NAME = "solar_tower_juelich_lower"


def _scatter_json(heliostat_id: str) -> pathlib.Path:
    return (
        _here.parents[2] / "outputs" / "new_mapping_function" / "centroid_scatter" / heliostat_id
        / "centroid_scatter.json"
    )


def _trace(scenario, hg, hel_idx, sun, target_index, aim_point, device, seed=7):
    n_hel = hg.number_of_heliostats
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point.view(1, 4), incident_ray_directions=sun.view(1, 4),
            active_heliostats_mask=mask, device=device,
        )
        ray_tracer = HeliostatRayTracer(
            scenario=scenario, heliostat_group=hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=seed,
        )
        flux, _, _, _ = ray_tracer.trace_rays(
            incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
            target_area_indices=torch.tensor([target_index], device=device), device=device,
        )
    bitmap_res = ray_tracer.bitmap_resolution
    bc = get_center_of_mass(bitmaps=flux, device=device)
    centroid_enu = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bc, bitmap_resolution=bitmap_res,
        solar_tower=scenario.solar_tower, target_area_indices=torch.tensor([target_index], device=device),
        device=device,
    )[0, :3].cpu().numpy()
    return flux[0].detach().cpu().numpy(), centroid_enu, bitmap_res


def _enu_to_plate_meters(point_enu: np.ndarray, center_enu: np.ndarray, width: float,
                          height: float) -> tuple[float, float]:
    """Physical position on the target plate, in metres from its BOTTOM-LEFT corner
    (x = east/right, y = up), the project's standard flux-image convention. Built
    directly from the already-validated world-ENU centroid/aim coordinates, not by
    re-deriving pixel math.
    """
    x_m = (point_enu[0] - center_enu[0]) + width / 2.0
    y_m = (point_enu[2] - center_enu[2]) + height / 2.0
    return x_m, y_m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heliostat-id", default="BE25")
    parser.add_argument("--surface-points", type=int, default=50)
    parser.add_argument("--rays", type=int, default=500)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    HELIOSTAT_ID = args.heliostat_id
    SCATTER_JSON = _scatter_json(HELIOSTAT_ID)

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    scatter_data = json.loads(SCATTER_JSON.read_text())
    records = scatter_data["records"]
    most_east = max(records, key=lambda r: r["east_offset_mrad"])
    most_west = min(records, key=lambda r: r["east_offset_mrad"])
    log.info(f"most east: {most_east['sample_id']} ({most_east['east_offset_mrad']:+.4f} mrad east)")
    log.info(f"most west: {most_west['sample_id']} ({most_west['east_offset_mrad']:+.4f} mrad east)")

    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        HELIOSTAT_ID, "real", device, surface_points_per_facet=args.surface_points
    )
    scenario.set_number_of_rays(args.rays)

    # Use the same calibrated sunshape the scatter sweep used (stored in its
    # own JSON), so the visual matches the numbers exactly rather than
    # re-deriving it and risking a mismatch.
    sunshape_std_mrad = scatter_data.get("sunshape_std_mrad") or calibrated_sunshape_std_mrad(HELIOSTAT_ID)
    if sunshape_std_mrad is None:
        log.warning(f"No calibrated sunshape for {HELIOSTAT_ID}; using ARTIST default {ARTIST_DEFAULT_SUNSHAPE_STD_MRAD} mrad")
        sunshape_std_mrad = ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(scenario, args.rays, sunshape_std_mrad, device)
    log.info(f"sunshape std: {sunshape_std_mrad:.3f} mrad")
    hg = scenario.heliostat_field.heliostat_groups[0]
    hel_idx = hg.names.index(HELIOSTAT_ID)

    # Use the same kinematic perturbation the scatter sweep used (stored in
    # its own JSON), so the visual matches the numbers exactly.
    perturbation_path = scatter_data.get("perturbation_json")
    if perturbation_path:
        pert = load_stored_perturbation(pathlib.Path(perturbation_path), HELIOSTAT_ID,
                                         hg.number_of_heliostats, hel_idx, device)
        apply_perturbations(hg.kinematics, pert, device)
        log.info(f"Applied kinematic perturbation from {perturbation_path}")

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]
    aim_enu = aim_point[:3].detach().cpu().numpy()
    width, height = target_plate_dimensions(scenario, target_index)
    hel_dist_m = float(np.linalg.norm(aim_enu - hg.positions[hel_idx, :3].detach().cpu().numpy()))

    samples = {s["sample_id"]: s for s in load_train_sun_positions()}

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, rec, title in (
        (axes[0], most_east, "furthest EAST of true aim"),
        (axes[1], most_west, "furthest WEST of true aim"),
    ):
        s = samples[rec["sample_id"]]
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        flux, centroid_enu, bitmap_res = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, device)
        dist_mrad = float(np.linalg.norm(centroid_enu - aim_enu) / hel_dist_m * 1000.0)

        aim_xy = _enu_to_plate_meters(aim_enu, aim_enu, width, height)
        centroid_xy = _enu_to_plate_meters(centroid_enu, aim_enu, width, height)

        # Physical units, metres from the target plate's BOTTOM-LEFT corner,
        # up = up (see feedback_flux_bitmap_up_down_flip.md /
        # project_bitmap_u_axis_convention_bug.md for why this convention
        # matters here and how it was verified, not assumed).
        ax.imshow(flux, cmap="inferno", origin="upper", extent=[0, width, 0, height])
        ax.scatter(*aim_xy, marker="+", s=90, color="#00BFFF", linewidths=1.5, zorder=5, label="true aim point")
        ax.scatter(*centroid_xy, marker="x", s=60, color="#FF1493", linewidths=1.5, zorder=5, label="flux centroid")
        ax.set_title(
            f"{rec['sample_id']}  az={s['sun_azimuth_deg']:.1f} deg  el={s['sun_elevation_deg']:.1f} deg\n"
            f"{title}: {dist_mrad:.4f} mrad",
            fontsize=11,
        )
        ax.set_xlabel("east [m] (from target's left edge)")
        ax.set_ylabel("up [m] (from target's bottom edge)")
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

        # The shift is a small fraction of the target plate, so a zoomed
        # inset around the two markers is needed to actually see it.
        from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes

        pad_m = max(0.05 * width, 3.0 * abs(centroid_xy[0] - aim_xy[0]), 3.0 * abs(centroid_xy[1] - aim_xy[1]))
        cx, cy = (aim_xy[0] + centroid_xy[0]) / 2.0, (aim_xy[1] + centroid_xy[1]) / 2.0
        x0, x1 = cx - pad_m, cx + pad_m
        y0, y1 = cy - pad_m, cy + pad_m
        axins = zoomed_inset_axes(ax, zoom=width / (x1 - x0) * 0.22, loc="lower left",
                                   bbox_to_anchor=(0.02, 0.02), bbox_transform=ax.transAxes, borderpad=0)
        axins.imshow(flux, cmap="inferno", origin="upper", extent=[0, width, 0, height])
        axins.scatter(*aim_xy, marker="+", s=90, color="#00BFFF", linewidths=1.5, zorder=5)
        axins.scatter(*centroid_xy, marker="x", s=60, color="#FF1493", linewidths=1.5, zorder=5)
        axins.set_xlim(x0, x1)
        axins.set_ylim(y0, y1)
        axins.set_xticks([])
        axins.set_yticks([])
        for spine in axins.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(1.5)
        mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="white", lw=1.0, zorder=3)

    fig.suptitle(
        f"{HELIOSTAT_ID}: two most extreme samples from the no-blocking centroid-scatter sweep",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()

    out_dir = args.output_dir or SCATTER_JSON.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "centroid_flux_examples.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
