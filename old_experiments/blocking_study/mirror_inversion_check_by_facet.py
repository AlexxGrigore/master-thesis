"""Per-facet variant of `mirror_inversion_check.py`.

Every surface point is coloured by which of the 4 facets it belongs to
(top-left/top-right/bottom-left/bottom-right), with a within-facet gradient
(each facet gets its own sequential colormap, driven by the point's local
height) so you can also see how position *within* a facet maps to the
target, not just which facet a point came from.

Layout: the mirror surface on top, then one target panel PER FACET below.
Each of those four panels plots every ray as a light grey dot first (so the
full target footprint is visible), then re-draws only that panel's own
facet on top in colour -- so you can pick that facet's rays out of the full
scatter instead of only seeing pairwise (top-row/bottom-row) splits.

Usage
-----
    python mirror_inversion_check_by_facet.py --heliostat-id AA35 --sun-sample 0027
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
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from blocking_utils import apply_stage1_checkpoint, apply_stage2_json, one_hot_mask  # noqa: E402
from brute_blocking import capture_target_intersections  # noqa: E402
from validate_blocking_flux import configure, load_context, load_train_sun_positions  # noqa: E402

log = logging.getLogger(__name__)

FACET_LABELS = ["top-left", "top-right", "bottom-left", "bottom-right"]
FACET_COLOURS = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]  # blue, green, red, orange (flat swatch, for legends)
FACET_CMAPS = ["Blues", "Greens", "Reds", "Oranges"]           # within-facet gradient, dark = facet's own top edge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heliostat-id", required=True)
    parser.add_argument("--sun-sample", required=True)
    parser.add_argument("--surface-points", type=int, default=100)
    parser.add_argument("--rays", type=int, default=3)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--stage2-json", default=None)
    parser.add_argument("--out-suffix", default=None)
    args = parser.parse_args()
    heliostat_id = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.out_suffix is not None:
        out_name = f"{heliostat_id}{args.out_suffix}"
    else:
        out_name = f"{heliostat_id}_trained" if (args.checkpoint or args.stage2_json) else heliostat_id
    configure(heliostat_id, out_name=out_name)
    from validate_blocking_flux import PLOT_DIR  # noqa: E402
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    scenario, hg, hel_idx, target_index, aim_point, hel_dist_m = load_context(
        device, surface_points_per_facet=args.surface_points, rays_per_surface_point=args.rays,
    )
    n_hel = hg.number_of_heliostats
    if args.checkpoint:
        apply_stage1_checkpoint(hg.kinematics, args.checkpoint, heliostat_id, device)
        log.info(f"Applied trained Stage-1 checkpoint: {args.checkpoint}")
    if args.stage2_json:
        apply_stage2_json(hg.kinematics, args.stage2_json, hel_idx, device)
        log.info(f"Applied Stage-2 kinematic parameters: {args.stage2_json}")

    samples = load_train_sun_positions()
    sun_record = next(s for s in samples if s["sample_id"] == args.sun_sample)
    sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
    tgt = torch.tensor([target_index], device=device)

    local_xy = hg.surface_points[hel_idx, :, :2].detach().cpu().numpy()
    n_facets = hg.number_of_facets_per_heliostat
    n_points = local_xy.shape[0]
    points_per_facet = n_points // n_facets
    facet_id = np.repeat(np.arange(n_facets), points_per_facet)
    assert facet_id.shape[0] == n_points, "surface points not evenly divisible by facet count"

    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point.view(1, 4), incident_ray_directions=sun,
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
    u_lim = (u.min() - 5, u.max() + 5)  # NOT inverted: raw u is a direct, unflipped proxy for
    # real-world height (ARTIST only flips "e", never "u"), so large u = physically higher on the
    # target. Drawing it with matplotlib's default (increasing u = up on screen) matches reality.

    fig = plt.figure(figsize=(11, 15))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.15, 1.15], hspace=0.32, wspace=0.28)

    # ---------------- mirror surface (top, spans both columns) ----------------
    ax0 = fig.add_subplot(gs[0, :])
    for f in range(n_facets):
        pts = facet_id == f
        h = mirror_height[pts]
        vmin, vmax = (0, h.max()) if abs(h.max()) >= abs(h.min()) else (h.min(), 0)
        ax0.scatter(local_xy[pts, 0], h, c=h, cmap=FACET_CMAPS[f], vmin=vmin, vmax=vmax,
                    s=4, linewidths=0)
    ax0.set_title(f"{heliostat_id} mirror surface\n(colour = facet, gradient = local height within facet)")
    ax0.set_xlabel("mirror width [m]"); ax0.set_ylabel("mirror height [m]")
    ax0.set_aspect("equal")

    # ---------------- one target panel per facet ----------------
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

    fig.suptitle(f"{heliostat_id} sample {args.sun_sample}: mirror-to-target mapping, per facet", y=1.01)
    out = PLOT_DIR / "mirror_inversion_check_by_facet.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
