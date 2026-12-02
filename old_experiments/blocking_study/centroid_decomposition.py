"""Per-facet centroid drift under blocking, and a check that per-facet
centroids recombine into the whole-mirror centroid.

Two figures per heliostat/surface/sun-position:

  1. DRIFT: the same mirror-surface + 4-facet-panel layout as
     `mirror_facet_blocking_map.py`, with each facet panel additionally
     marking that facet's own centroid BEFORE blocking (mean landing position
     over all its rays) and AFTER blocking (mean landing position over only
     its surviving/unblocked rays), joined by an arrow labelled with the
     drift in mm. Both come from the SAME trace: blocking never changes where
     a ray geometrically lands (`capture_target_intersections`'s bitmap_e/u
     are computed purely from ray-plane geometry, independent of the blocking
     mask), only whether it counts -- so "before" is just the mean over the
     whole facet and "after" is the mean over the facet excluding blocked
     points, no second trace needed.

  2. DECOMPOSITION CHECK: does averaging the 4 facets' centroids reproduce
     the whole-mirror centroid? Before blocking, yes, exactly -- every facet
     has the same number of surface points, and the plain average of equal-
     sized groups' means is always the grand mean. After blocking the facets
     lose very unequal fractions of their points, so a PLAIN average of the 4
     "after" centroids does NOT reproduce the true whole-mirror "after"
     centroid (it implicitly gives a nearly-empty facet the same vote as a
     nearly-full one); the fix is to weight each facet's "after" centroid by
     how many of its points survived, which reconstructs the true centroid
     exactly (again a plain identity: a pooled mean is the count-weighted
     average of its group means). The figure shows all of: full-mirror
     centroid, plain average (matches before, misses after), and
     count-weighted average (matches both).

Usage
-----
    python centroid_decomposition.py --heliostat-id BA72 --surface real
    python centroid_decomposition.py --heliostat-id BA72 --surface ideal
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
from facet_colors import BACKGROUND_COLOUR, FACET_CMAPS, FACET_LABELS, facet_norm  # noqa: E402
from heliostat_context import (  # noqa: E402
    BITMAP_RESOLUTION, TARGET_NAME, default_out_dir, default_stage1_checkpoint,
    facet_ids_for_points, load_neighbourhood_scenario, load_stage1_kinematics,
    looks_reachable, nearest_neighbour_names, target_plate_dimensions,
)
from sun_positions import load_train_sun_positions, sunrise_noon_sunset_candidates  # noqa: E402

log = logging.getLogger(__name__)

BLOCKED_THRESHOLD = 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heliostat-id", default="BA72")
    parser.add_argument("--surface", choices=["real", "ideal"], required=True)
    parser.add_argument("--blockers", default=None,
                         help="comma-separated heliostat ids; default: the 2 nearest other heliostats")
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--sun-sample", default=None,
                         help="use this exact dataset sample id instead of the sunrise/noon/sunset default")
    parser.add_argument("--stage1-checkpoint", default=None, type=pathlib.Path)
    parser.add_argument("--out-dir", default=None, type=pathlib.Path,
                         help="default: new_outputs/<id>/centroid_decomposition")
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    heliostat_id = args.heliostat_id
    label = "ON" if args.surface == "real" else "OFF"
    checkpoint_path = args.stage1_checkpoint or default_stage1_checkpoint(heliostat_id)
    out_dir = args.out_dir or default_out_dir(heliostat_id, "centroid_decomposition")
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

    hel_pos = hg.positions[hel_idx, :3].detach().cpu().numpy()
    target_pos = aim_point.view(-1)[:3].detach().cpu().numpy()
    to_target_direction = torch.tensor(target_pos - hel_pos, dtype=torch.float)
    blocker_rotation = blocker_rotation_facing_direction(to_target_direction, 0.0)  # vertical, max block, face target

    if args.sun_sample is not None:
        samples = load_train_sun_positions()
        sun_candidates = {f"sample_{args.sun_sample}": [next(s for s in samples if s["sample_id"] == args.sun_sample)]}
    else:
        sun_candidates = sunrise_noon_sunset_candidates()

    def _trace(sun_record: dict):
        sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
        surfaces = aimed_neighbour_surfaces(hg, scenario, sun[0], target_index, device)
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
        per_point_blocked = blk["blocked"][0].mean(dim=0).cpu().numpy()
        blocked = per_point_blocked > BLOCKED_THRESHOLD
        return e_px, u_px, blocked, float(1.0 - bf.item())

    def _draw_mirror_panel(ax, blocked: np.ndarray):
        for f in range(n_facets):
            facet_mask = facet_id == f
            vmin, vmax = facet_norm(mirror_height[facet_mask])
            keep = facet_mask & ~blocked
            if keep.any():
                ax.scatter(local_xy[keep, 0], local_xy[keep, 1], c=mirror_height[keep], cmap=FACET_CMAPS[f],
                           vmin=vmin, vmax=vmax, s=4, linewidths=0, zorder=1)
        ax.scatter(local_xy[blocked, 0], local_xy[blocked, 1], c="black", s=4, linewidths=0, zorder=2,
                   label=f"blocked by {'/'.join(blocker_names)} (vertical, facing target)")
        ax.set_title(f"{heliostat_id} mirror surface\n(colour = facet, gradient = local height; black = blocked)")
        ax.set_xlabel("mirror width [m]"); ax.set_ylabel("mirror height [m]")
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=7)

    for sun_label, candidates in sun_candidates.items():
        sun_record = candidates[0]
        e_px, u_px, blocked, blocked_ray_fraction = _trace(sun_record)
        for fallback in candidates[1:]:
            if looks_reachable(e_px, u_px):
                break
            log.warning(f"[{sun_label}] sample {sun_record['sample_id']} (el={sun_record['sun_elevation_deg']:.1f} deg) "
                        f"misses the target for {heliostat_id} (unreachable orientation); "
                        f"falling back to sample {fallback['sample_id']}")
            sun_record = fallback
            e_px, u_px, blocked, blocked_ray_fraction = _trace(sun_record)
        if not looks_reachable(e_px, u_px):
            log.warning(f"[{sun_label}] no candidate sample landed cleanly on target for {heliostat_id}; "
                        f"using sample {sun_record['sample_id']} anyway")

        e = e_px / (BITMAP_RESOLUTION - 1) * width_m
        u = u_px / (BITMAP_RESOLUTION - 1) * height_m

        # Per-facet before/after centroids. "Before" = mean over ALL of a facet's points
        # (blocking doesn't move a ray's geometric landing point, only whether it counts).
        before_e = np.zeros(n_facets); before_u = np.zeros(n_facets)
        after_e = np.full(n_facets, np.nan); after_u = np.full(n_facets, np.nan)
        after_n = np.zeros(n_facets)
        for f in range(n_facets):
            fm = facet_id == f
            before_e[f] = e[fm].mean()
            before_u[f] = u[fm].mean()
            surv = fm & ~blocked
            after_n[f] = surv.sum()
            if surv.any():
                after_e[f] = e[surv].mean()
                after_u[f] = u[surv].mean()

        full_before = (float(e.mean()), float(u.mean()))
        full_after = (float(e[~blocked].mean()), float(u[~blocked].mean()))
        avg_before = (float(before_e.mean()), float(before_u.mean()))
        avg_after_plain = (float(np.nanmean(after_e)), float(np.nanmean(after_u)))
        w = after_n / after_n.sum()
        avg_after_weighted = (float(np.nansum(after_e * w)), float(np.nansum(after_u * w)))

        az, el = sun_record["sun_azimuth_deg"], sun_record["sun_elevation_deg"]

        # ---------------- Figure 1: per-facet drift ----------------
        fig = plt.figure(figsize=(12, 20))
        gs = fig.add_gridspec(4, 2, height_ratios=[1.15, 1.0, 1.0, 1.0], hspace=0.45, wspace=0.28)
        ax_mirror = fig.add_subplot(gs[0, :])
        _draw_mirror_panel(ax_mirror, blocked)

        for f in range(n_facets):
            row, col = divmod(f, 2)
            ax = fig.add_subplot(gs[1 + row, col])
            fm = facet_id == f
            ax.scatter(e, u, color=BACKGROUND_COLOUR, s=3, linewidths=0, alpha=0.5, zorder=1)
            vmin, vmax = facet_norm(mirror_height[fm])
            keep = fm & ~blocked
            if keep.any():
                ax.scatter(e[keep], u[keep], c=mirror_height[keep], cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax,
                           s=4, linewidths=0, zorder=2)
            blk_ = fm & blocked
            if blk_.any():
                ax.scatter(e[blk_], u[blk_], c="black", s=4, linewidths=0, zorder=3)

            bx, by = before_e[f], before_u[f]
            axf, ayf = after_e[f], after_u[f]
            if not np.isnan(axf):
                drift_mm = 1000 * float(np.hypot(axf - bx, ayf - by))
                ax.annotate("", xy=(axf, ayf), xytext=(bx, by),
                            arrowprops=dict(arrowstyle="-|>", color="white", lw=1.6,
                                             shrinkA=0, shrinkB=0), zorder=5)
                ax.scatter([axf], [ayf], marker="X", s=140, facecolor="#39d6c8", edgecolor="black",
                           linewidths=1.0, zorder=7, label="after")
                title_extra = f" – drift {drift_mm:.0f} mm"
            else:
                title_extra = " – fully blocked"
            ax.scatter([bx], [by], marker="o", s=110, facecolor="white", edgecolor="black",
                       linewidths=1.2, zorder=6, label="before")
            ax.set_title(f"{FACET_LABELS[f]} facet{title_extra}")
            ax.set_xlabel("target e [m] (as seen standing in field, facing tower)")
            ax.set_ylabel("target u [m] (up)")
            ax.set_aspect("equal")
            ax.set_xlim(0, width_m); ax.set_ylim(0, height_m)
            if f == 0:
                ax.legend(loc="upper right", fontsize=7)

        # Whole-mirror (cumulated flux) panel: same style as the per-facet
        # ones above, but over all facets combined -- so the reader can
        # compare each facet's own drift against what the SUMMED flux image
        # actually does (partial cancellation across facets is visible here).
        ax_full = fig.add_subplot(gs[3, :])
        ax_full.scatter(e, u, color=BACKGROUND_COLOUR, s=3, linewidths=0, alpha=0.5, zorder=1)
        for f in range(n_facets):
            fm = facet_id == f
            vmin, vmax = facet_norm(mirror_height[fm])
            keep = fm & ~blocked
            if keep.any():
                ax_full.scatter(e[keep], u[keep], c=mirror_height[keep], cmap=FACET_CMAPS[f],
                                 vmin=vmin, vmax=vmax, s=4, linewidths=0, zorder=2)
        if blocked.any():
            ax_full.scatter(e[blocked], u[blocked], c="black", s=4, linewidths=0, zorder=3)

        fbx, fby = full_before
        fax, fay = full_after
        full_drift_mm = 1000 * float(np.hypot(fax - fbx, fay - fby))
        ax_full.annotate("", xy=(fax, fay), xytext=(fbx, fby),
                          arrowprops=dict(arrowstyle="-|>", color="white", lw=1.6,
                                           shrinkA=0, shrinkB=0), zorder=5)
        ax_full.scatter([fax], [fay], marker="X", s=160, facecolor="#39d6c8", edgecolor="black",
                         linewidths=1.2, zorder=7, label="after")
        ax_full.scatter([fbx], [fby], marker="o", s=130, facecolor="white", edgecolor="black",
                         linewidths=1.4, zorder=6, label="before")
        ax_full.set_title(f"whole mirror (cumulated flux) – drift {full_drift_mm:.0f} mm")
        ax_full.set_xlabel("target e [m] (as seen standing in field, facing tower)")
        ax_full.set_ylabel("target u [m] (up)")
        ax_full.set_aspect("equal")
        ax_full.set_xlim(0, width_m); ax_full.set_ylim(0, height_m)
        ax_full.legend(loc="upper right", fontsize=7)

        fig.suptitle(
            f"{heliostat_id} - Deflectometry {label} - {sun_label} (az {az:.0f} deg, el {el:.0f} deg)\n"
            f"per-facet centroid drift under blocking - {', '.join(blocker_names)} vertical, facing target",
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out1 = out_dir / f"{heliostat_id.lower()}_centroid_drift_{args.surface}_{sun_label}.png"
        fig.savefig(out1, dpi=140)
        plt.close(fig)
        print(f"wrote {out1}")

        # ---------------- Figure 2: decomposition check ----------------
        pts = [full_before, avg_before, full_after, avg_after_plain, avg_after_weighted]
        pad = max(0.35, max(abs(p[0] - full_before[0]) for p in pts) * 2.2,
                   max(abs(p[1] - full_before[1]) for p in pts) * 2.2)
        cx = (full_before[0] + full_after[0]) / 2
        cy = (full_before[1] + full_after[1]) / 2

        fig2, (axL, axR) = plt.subplots(1, 2, figsize=(13, 6.2))
        for ax in (axL, axR):
            ax.scatter(e, u, color=BACKGROUND_COLOUR, s=3, linewidths=0, alpha=0.35, zorder=1)
            ax.set_xlim(cx - pad, cx + pad); ax.set_ylim(cy - pad, cy + pad)
            ax.set_xlabel("target e [m]"); ax.set_ylabel("target u [m] (up)")
            ax.set_aspect("equal")

        d_before_mm = 1000 * float(np.hypot(full_before[0] - avg_before[0], full_before[1] - avg_before[1]))
        axL.scatter(*full_before, marker="o", s=220, facecolor="none", edgecolor="#22334d", linewidths=2.6,
                    zorder=5, label="full-mirror centroid")
        axL.scatter(*avg_before, marker="+", s=260, color="#e8792d", linewidths=2.8, zorder=6,
                    label="plain average of 4 facets")
        axL.set_title(f"Before blocking\noffset {d_before_mm:.3f} mm")
        axL.legend(loc="upper right", fontsize=8)

        d_plain_mm = 1000 * float(np.hypot(full_after[0] - avg_after_plain[0], full_after[1] - avg_after_plain[1]))
        d_weighted_mm = 1000 * float(np.hypot(full_after[0] - avg_after_weighted[0], full_after[1] - avg_after_weighted[1]))
        axR.scatter(*full_after, marker="o", s=220, facecolor="none", edgecolor="#22334d", linewidths=2.6,
                    zorder=5, label="full-mirror centroid")
        axR.scatter(*avg_after_plain, marker="^", s=170, color="#c0392b", zorder=6,
                    label="plain average of 4 facets")
        axR.scatter(*avg_after_weighted, marker="+", s=260, color="#e8792d", linewidths=2.8, zorder=7,
                    label="ray-count-weighted average")
        axR.set_title(f"After blocking\nplain average off by {d_plain_mm:.1f} mm, weighted off by {d_weighted_mm:.3f} mm")
        axR.legend(loc="upper right", fontsize=8)

        fig2.suptitle(
            f"{heliostat_id} - Deflectometry {label} - {sun_label} (az {az:.0f} deg, el {el:.0f} deg)\n"
            f"does averaging the 4 facet centroids reproduce the whole-mirror centroid?",
            y=1.02,
        )
        fig2.tight_layout()
        out2 = out_dir / f"{heliostat_id.lower()}_centroid_decomposition_{args.surface}_{sun_label}.png"
        fig2.savefig(out2, dpi=140, bbox_inches="tight")
        plt.close(fig2)
        print(f"wrote {out2}")
        print(f"[{sun_label}] before offset={d_before_mm:.4f} mm | after plain={d_plain_mm:.3f} mm weighted={d_weighted_mm:.4f} mm")


if __name__ == "__main__":
    main()
