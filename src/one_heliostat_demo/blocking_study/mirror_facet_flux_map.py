"""Mirror-to-target mapping, one facet highlighted at a time, physical units.

Generalized from `ba72_mirror_inversion_check_by_facet_highlight_physical.py`:
takes `--heliostat-id` instead of assuming BA72, and by default loops over 3
representative sun positions (sunrise, noon, sunset -- see
`sun_positions.select_sunrise_noon_sunset`) instead of one fixed sun
direction, so the same figure set can be reproduced for a different
heliostat under identical sun conditions.

For each of the 4 facets: full target-plate flux image in grey (all rays,
all facets), with just that facet's rays overplotted in colour (gradient =
local mirror height within the facet, one hue per facet, dark-to-light --
see `facet_colors.py` for why this replaced the old white-fading sequential
colormaps). Physical-units, full-extent, non-inverted axes throughout (no
`invert_yaxis()` / sign flip -- see `heliostat_context.py` docstring and
project memory on the bitmap-to-world up/down bug this avoids).

Writes one PNG per facet plus a combined summary, per sun position.

Usage
-----
    python mirror_facet_flux_map.py --heliostat-id BA72 --surface real
    python mirror_facet_flux_map.py --heliostat-id BA72 --surface ideal
    python mirror_facet_flux_map.py --heliostat-id BA72 --surface real --sun-sample 0027
"""

from __future__ import annotations

import argparse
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
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blocking_utils import one_hot_mask  # noqa: E402
from brute_blocking import capture_target_intersections  # noqa: E402
from facet_colors import FACET_CMAPS, FACET_LABELS, BACKGROUND_COLOUR, facet_norm  # noqa: E402
from heliostat_context import (  # noqa: E402
    BITMAP_RESOLUTION, TARGET_NAME, default_out_dir, default_stage1_checkpoint,
    facet_ids_for_points, load_neighbourhood_scenario, load_stage1_kinematics,
    looks_reachable, target_plate_dimensions,
)
from sun_positions import sunrise_noon_sunset_candidates, load_train_sun_positions  # noqa: E402

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heliostat-id", default="BA72")
    parser.add_argument("--surface", choices=["real", "ideal"], required=True)
    parser.add_argument("--sun-sample", default=None,
                         help="use this exact dataset sample id instead of the sunrise/noon/sunset default")
    parser.add_argument("--stage1-checkpoint", default=None, type=pathlib.Path,
                         help="default: outputs/new_mapping_function/<id>_occlusion/stage1_only/stage1_checkpoint.pt")
    parser.add_argument("--out-dir", default=None, type=pathlib.Path,
                         help="default: new_outputs/<id>/flux_maps")
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    heliostat_id = args.heliostat_id
    label = "ON" if args.surface == "real" else "OFF"
    checkpoint_path = args.stage1_checkpoint or default_stage1_checkpoint(heliostat_id)
    out_dir = args.out_dir or default_out_dir(heliostat_id, "flux_maps")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    scenario = load_neighbourhood_scenario(heliostat_id, args.surface, device)
    scenario.set_number_of_rays(3)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kinematic = hg.kinematics
    hel_idx = hg.names.index(heliostat_id)
    n_hel = hg.number_of_heliostats
    load_stage1_kinematics(kinematic, checkpoint_path, device)

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    width_m, height_m = target_plate_dimensions(scenario, target_index)

    local_xy = hg.surface_points[hel_idx, :, :2].detach().cpu().numpy()
    n_facets = hg.number_of_facets_per_heliostat
    facet_id = facet_ids_for_points(hg, hel_idx)
    mirror_height = local_xy[:, 1]

    if args.sun_sample is not None:
        samples = load_train_sun_positions()
        sun_candidates = {f"sample_{args.sun_sample}": [next(s for s in samples if s["sample_id"] == args.sun_sample)]}
    else:
        sun_candidates = sunrise_noon_sunset_candidates()

    def _draw_full_mirror_panel(ax):
        for f in range(n_facets):
            pts = facet_id == f
            h = mirror_height[pts]
            vmin, vmax = facet_norm(h)
            ax.scatter(local_xy[pts, 0], local_xy[pts, 1], c=h, cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax,
                       s=4, linewidths=0)
        ax.set_title(f"{heliostat_id} mirror surface\n(colour = facet, gradient = local height within facet)")
        ax.set_xlabel("mirror width [m]"); ax.set_ylabel("mirror height [m]")
        ax.set_aspect("equal")

    def _draw_facet_panel(ax, f: int, e: np.ndarray, u: np.ndarray):
        ax.scatter(e, u, color=BACKGROUND_COLOUR, s=3, linewidths=0, alpha=0.5, zorder=1)
        pts = facet_id == f
        h = mirror_height[pts]
        vmin, vmax = facet_norm(h)
        ax.scatter(e[pts], u[pts], c=h, cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax,
                   s=4, linewidths=0, zorder=2)
        ax.set_title("...lands here on the target\n(grey = full flux image, all facets)")
        ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
        ax.set_ylabel("target u [m] (up)")
        ax.set_aspect("equal")
        ax.set_xlim(0, width_m)
        ax.set_ylim(0, height_m)

    def _trace(sun_record: dict):
        sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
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
        return e_px, u_px

    for sun_label, candidates in sun_candidates.items():
        sun_record = candidates[0]
        e_px, u_px = _trace(sun_record)
        for fallback in candidates[1:]:
            if looks_reachable(e_px, u_px):
                break
            log.warning(f"[{sun_label}] sample {sun_record['sample_id']} (el={sun_record['sun_elevation_deg']:.1f} deg) "
                        f"misses the target for {heliostat_id} (unreachable orientation); "
                        f"falling back to sample {fallback['sample_id']}")
            sun_record = fallback
            e_px, u_px = _trace(sun_record)
        if not looks_reachable(e_px, u_px):
            log.warning(f"[{sun_label}] no candidate sample landed cleanly on target for {heliostat_id}; "
                        f"using sample {sun_record['sample_id']} anyway")

        e = e_px / (BITMAP_RESOLUTION - 1) * width_m
        u = u_px / (BITMAP_RESOLUTION - 1) * height_m

        tag = f"{args.surface}_{sun_label}"

        # Combined summary: shared mirror-surface plot on top, 4 per-facet
        # target-landing plots (2x2) underneath.
        fig = plt.figure(figsize=(12, 16))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.0], hspace=0.4, wspace=0.28)

        ax_mirror = fig.add_subplot(gs[0, :])
        _draw_full_mirror_panel(ax_mirror)

        for f in range(n_facets):
            row, col = divmod(f, 2)
            ax = fig.add_subplot(gs[1 + row, col])
            _draw_facet_panel(ax, f, e, u)

        az, el = sun_record["sun_azimuth_deg"], sun_record["sun_elevation_deg"]
        fig.suptitle(
            f"{heliostat_id} - Deflectometry {label} - {sun_label} (az {az:.0f} deg, el {el:.0f} deg)\n"
            f"facets highlighted one at a time - target plate: {width_m:.2f} m (e) x {height_m:.2f} m (u), up = up",
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = out_dir / f"{heliostat_id.lower()}_facet_flux_{tag}_combined.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
