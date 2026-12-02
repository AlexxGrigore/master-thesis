"""Mirror-to-target mapping WITH blocking, one facet highlighted at a time.

Generalized + restructured from `ba72_mirror_inversion_check_physical_blocking.py`:

  * `--heliostat-id` instead of assuming BA72; `--blockers` instead of a
    hardcoded AZ70/AZ71 (defaults to the 2 nearest other heliostats in the
    scenario -- see `heliostat_context.nearest_neighbour_names` and
    project_artist_lbvh_blocking_bug.md on why only the closest couple of
    neighbours ever matter).
  * Loops over 3 representative sun positions (sunrise, noon, sunset) by
    default instead of one fixed sun direction.
  * Mirror-surface panel now uses the same "one hue per facet, dark-to-light
    gradient = local height within that facet" colouring as
    `mirror_facet_flux_map.py` (see `facet_colors.py`), instead of a single
    continuous coolwarm-by-height scale -- so this plot and the no-blocking
    per-facet plot read as the same visual language.
  * The 3 target-plate panels (bottom-half / top-half / merged) are replaced
    by 4 per-facet panels (one facet's rays highlighted at a time, same as
    `mirror_facet_flux_map.py`), each additionally showing that facet's
    blocked/would-be-blocked rays in black.

Blockers are set to VERTICAL (tilt=0, max block) and made to FACE the
studied heliostat's own (sun-independent) line of sight to the target,
via `blocking_utils.blocker_rotation_facing_direction` -- not the sun's
azimuth (`blocker_rotation_for_sun`, used by the original BA72 script).
Facing the sun rotates the blocker's plane with sun position independently
of the ray path it's meant to block, so its face-on/edge-on angle to that
ray path can swing wildly across a sun sweep: at BA72's sunrise sample the
sun-facing convention put the blocker's plane almost exactly edge-on
(~88.5 deg off face-on) to BA72's reflected ray, producing almost no
blocking despite the pose nominally being "maximum block". Facing the
target instead keeps the blocker face-on to the ray path it actually
needs to intercept, so "maximum block" means the same thing at every sun
position.

Blocking goes through `brute_blocking.exact_blocking()` (ARTIST's own LBVH
blocking filter is known buggy -- see project_artist_lbvh_blocking_bug.md).
A mirror surface point whose rays are MORE THAN 50% blocked (averaged over
its `--rays` rays) is drawn in BLACK instead of its facet-gradient colour,
both in the mirror-surface panel (the blocked point itself) and in its
facet's target panel (where its ray would have landed, before blocking
removed it).

Usage
-----
    python mirror_facet_blocking_map.py --heliostat-id BA72 --surface real
    python mirror_facet_blocking_map.py --heliostat-id BA72 --surface real --blockers AZ70,AZ71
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

from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces, one_hot_mask,
)
from brute_blocking import capture_blocking_mask, capture_target_intersections, exact_blocking  # noqa: E402
from facet_colors import (  # noqa: E402
    BACKGROUND_COLOUR, BLOCKED_COLOUR, FACET_CMAPS, FACET_LABELS, facet_norm,
)
from heliostat_context import (  # noqa: E402
    BITMAP_RESOLUTION, TARGET_NAME, default_out_dir, default_stage1_checkpoint,
    facet_ids_for_points, load_neighbourhood_scenario, load_stage1_kinematics,
    nearest_neighbour_names, looks_reachable, target_plate_dimensions,
)
from sun_positions import sunrise_noon_sunset_candidates, load_train_sun_positions  # noqa: E402

log = logging.getLogger(__name__)

BLOCKED_THRESHOLD = 0.5  # fraction of a point's rays that must be blocked to call the point "blocked"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heliostat-id", default="BA72")
    parser.add_argument("--surface", choices=["real", "ideal"], required=True)
    parser.add_argument("--blockers", default=None,
                         help="comma-separated heliostat ids to force VERTICAL (max block); "
                              "default: the 2 nearest other heliostats in the scenario")
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--sun-sample", default=None,
                         help="use this exact dataset sample id instead of the sunrise/noon/sunset default")
    parser.add_argument("--stage1-checkpoint", default=None, type=pathlib.Path,
                         help="default: outputs/new_mapping_function/<id>_occlusion/stage1_only/stage1_checkpoint.pt")
    parser.add_argument("--out-dir", default=None, type=pathlib.Path,
                         help="default: new_outputs/<id>/blocking_maps")
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    heliostat_id = args.heliostat_id
    label = "ON" if args.surface == "real" else "OFF"
    checkpoint_path = args.stage1_checkpoint or default_stage1_checkpoint(heliostat_id)
    out_dir = args.out_dir or default_out_dir(heliostat_id, "blocking_maps")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    scenario = load_neighbourhood_scenario(heliostat_id, args.surface, device)
    scenario.set_number_of_rays(args.rays)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kinematic = hg.kinematics
    hel_idx = hg.names.index(heliostat_id)
    n_hel = hg.number_of_heliostats
    n_facets = hg.number_of_facets_per_heliostat
    load_stage1_kinematics(kinematic, checkpoint_path, device)

    blocker_names = args.blockers.split(",") if args.blockers else nearest_neighbour_names(hg, hel_idx, k=2)
    blocker_rows = [hg.names.index(b) for b in blocker_names]
    log.info(f"blockers: {blocker_names}")

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    width_m, height_m = target_plate_dimensions(scenario, target_index)

    local_xy = hg.surface_points[hel_idx, :, :2].detach().cpu().numpy()
    facet_id = facet_ids_for_points(hg, hel_idx)
    mirror_height = local_xy[:, 1]

    # BA72's own reflected-ray direction to the target: fixed regardless of sun position
    # (a heliostat always aims to reflect toward the same physical target). Used to orient
    # the blockers' "vertical" pose so it faces the ray path it's meant to intercept, instead
    # of the sun's azimuth (see module docstring).
    hel_pos = hg.positions[hel_idx, :3].detach().cpu().numpy()
    target_pos = aim_point.view(-1)[:3].detach().cpu().numpy()
    to_target_direction = torch.tensor(target_pos - hel_pos, dtype=torch.float)
    blocker_rotation = blocker_rotation_facing_direction(to_target_direction, 0.0)  # vertical, max block

    if args.sun_sample is not None:
        samples = load_train_sun_positions()
        sun_candidates = {f"sample_{args.sun_sample}": [next(s for s in samples if s["sample_id"] == args.sun_sample)]}
    else:
        sun_candidates = sunrise_noon_sunset_candidates()

    def _draw_mirror_panel(ax, blocked: np.ndarray):
        for f in range(n_facets):
            facet_mask = facet_id == f
            vmin, vmax = facet_norm(mirror_height[facet_mask])
            keep = facet_mask & ~blocked
            if keep.any():
                ax.scatter(local_xy[keep, 0], local_xy[keep, 1], c=mirror_height[keep], cmap=FACET_CMAPS[f],
                           vmin=vmin, vmax=vmax, s=4, linewidths=0, zorder=1)
        ax.scatter(local_xy[blocked, 0], local_xy[blocked, 1], c=BLOCKED_COLOUR, s=4, linewidths=0, zorder=2,
                   label=f"blocked by {'/'.join(blocker_names)} (vertical, facing target)")
        ax.set_title(f"{heliostat_id} mirror surface\n(colour = facet, gradient = local height; black = blocked)")
        ax.set_xlabel("mirror width [m]"); ax.set_ylabel("mirror height [m]")
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=7)

    def _draw_facet_panel(ax, f: int, e: np.ndarray, u: np.ndarray, blocked: np.ndarray):
        ax.scatter(e, u, color=BACKGROUND_COLOUR, s=3, linewidths=0, alpha=0.5, zorder=1)
        facet_mask = facet_id == f
        vmin, vmax = facet_norm(mirror_height[facet_mask])
        keep = facet_mask & ~blocked
        blk = facet_mask & blocked
        if keep.any():
            ax.scatter(e[keep], u[keep], c=mirror_height[keep], cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax,
                       s=4, linewidths=0, zorder=2)
        if blk.any():
            ax.scatter(e[blk], u[blk], c=BLOCKED_COLOUR, s=4, linewidths=0, zorder=3,
                       label="would-be rays from blocked points")
        ax.set_title(f"{FACET_LABELS[f]} facet\n(grey = full flux image, all facets; black = blocked)")
        ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
        ax.set_ylabel("target u [m] (up)")
        ax.set_aspect("equal")
        ax.set_xlim(0, width_m)
        ax.set_ylim(0, height_m)
        if blk.any():
            ax.legend(loc="upper right", fontsize=7)

    def _trace(sun_record: dict):
        sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
        surfaces = aimed_neighbour_surfaces(hg, scenario, sun[0], target_index, device)  # everyone aimed normally
        for row in blocker_rows:
            surfaces[row] = manually_rotated_surfaces(hg, row, blocker_rotation).to(device)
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
        e_px = captured["bitmap_e"][0].mean(dim=0).cpu().numpy()
        u_px = captured["bitmap_u"][0].mean(dim=0).cpu().numpy()
        return e_px, u_px, blk, bf

    for sun_label, candidates in sun_candidates.items():
        sun_record = candidates[0]
        e_px, u_px, blk, bf = _trace(sun_record)
        for fallback in candidates[1:]:
            if looks_reachable(e_px, u_px):
                break
            log.warning(f"[{sun_label}] sample {sun_record['sample_id']} (el={sun_record['sun_elevation_deg']:.1f} deg) "
                        f"misses the target for {heliostat_id} (unreachable orientation); "
                        f"falling back to sample {fallback['sample_id']}")
            sun_record = fallback
            e_px, u_px, blk, bf = _trace(sun_record)
        if not looks_reachable(e_px, u_px):
            log.warning(f"[{sun_label}] no candidate sample landed cleanly on target for {heliostat_id}; "
                        f"using sample {sun_record['sample_id']} anyway")

        blocked_ray_fraction = 1.0 - bf.item()
        log.info(f"[{sun_label}] blocked fraction (rays) = {blocked_ray_fraction:.4f}")

        # blk["blocked"]: [1, n_rays, n_points], ~1 = blocked. Average over rays -> per-point blocked frac.
        per_point_blocked = blk["blocked"][0].mean(dim=0).cpu().numpy()
        blocked = per_point_blocked > BLOCKED_THRESHOLD
        log.info(f"[{sun_label}] mirror points blocked (>{BLOCKED_THRESHOLD*100:.0f}% of their rays): "
                  f"{blocked.mean() * 100:.1f} %")

        e = e_px / (BITMAP_RESOLUTION - 1) * width_m
        u = u_px / (BITMAP_RESOLUTION - 1) * height_m

        if (~blocked).sum() >= 2:
            corr = float(np.corrcoef(mirror_height[~blocked], u[~blocked])[0, 1])
        else:
            corr = float("nan")

        fig = plt.figure(figsize=(12, 16))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.0], hspace=0.4, wspace=0.28)

        ax_mirror = fig.add_subplot(gs[0, :])
        _draw_mirror_panel(ax_mirror, blocked)

        for f in range(n_facets):
            row, col = divmod(f, 2)
            ax = fig.add_subplot(gs[1 + row, col])
            _draw_facet_panel(ax, f, e, u, blocked)

        az, el = sun_record["sun_azimuth_deg"], sun_record["sun_elevation_deg"]
        fig.suptitle(
            f"{heliostat_id} - Deflectometry {label} - {'/'.join(blocker_names)} VERTICAL, facing target (blocking on) - "
            f"{sun_label} (az {az:.0f} deg, el {el:.0f} deg)\n"
            f"unblocked-only correlation(mirror-height, target-u) = {corr:.3f}, "
            f"blocked fraction = {blocked_ray_fraction:.1%}, target plate {width_m:.2f} m x {height_m:.2f} m, up = up",
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        tag = f"{args.surface}_{sun_label}"
        out = out_dir / f"{heliostat_id.lower()}_facet_blocking_{tag}.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"wrote {out}")
        print(f"[{sun_label}] unblocked-only correlation(mirror_height, target_u_metres) = {corr:.4f}")


if __name__ == "__main__":
    main()
