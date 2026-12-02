"""Presentation figure: the pure-projection funnel, conceptual (no pixel term).

No pixel-term blend anymore (projection_weight=1.0, "pure" config). Top: one
real CDF-vs-CDF comparison (the 'e' direction, scale 16) with the point-by-
point gap shown, captioned as "average distance between the two curves".
Below: the funnel from those 15 differences down to one final number - 4
direction means -> per-scale average -> 3 scales -> weighted sum. Structural
counts are shown; specific computed loss values are intentionally omitted so
the figure reads as "how it works", not "what it gave for this one sample".
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SRC)]

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from blocking_utils import one_hot_mask
from brute_blocking import exact_blocking
from heliostat_context import load_neighbourhood_scenario
from paired_centroid_study import DATA, OUT, experiment
from plot_projection_lines_ba72 import restore

from artist_extensions.projection_loss import MultiScaleProjectionLoss

SAMPLE_INDEX = 5
SCALES = (16, 32, 64)
COLOR_GT = "#54c6eb"
COLOR_PRED = "#f9b233"
OUTPUT = OUT / "orientation_only"

DIRECTIONS = ["e", "u", "diag_pos", "diag_neg"]
DIR_COLORS = {"e": "#0b6e9c", "u": "#c22b2b", "diag_pos": "#1c7a34", "diag_neg": "#b36b00"}
DIR_LABELS = {"e": "e", "u": "u", "diag_pos": "diag+", "diag_neg": "diag-"}
EXAMPLES = [6, 11]
EX_COLORS = ["#8a2b2b", "#5a2b8a"]


def main() -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        experiment.HELIOSTAT, "real", device, surface_points_per_facet=100
    )
    scenario.set_number_of_rays(experiment.RAYS)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    row = hg.names.index(experiment.HELIOSTAT)
    mask = one_hot_mask(row, 1, hg.number_of_heliostats, device)

    truth = torch.load(DATA / "truth_checkpoint.pt", weights_only=False)
    stage1_checkpoint = torch.load(OUT / "stage1/stage1_checkpoint.pt", weights_only=False)
    sample = sorted((DATA / "paired/test").glob("*.npz"))[SAMPLE_INDEX]
    data = np.load(sample)
    sun = torch.from_numpy(data["sun"]).unsqueeze(0)
    motor = torch.from_numpy(data["motor"]).unsqueeze(0)
    target = torch.tensor([int(data["target"])])

    def render(checkpoint: dict) -> torch.Tensor:
        restore(kin, checkpoint)
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
            (kin._base_position_deviation[row : row + 1], torch.zeros(1, 1)), dim=1
        )
        hg.align_surfaces_with_motor_positions(motor, mask, device)
        tracer = HeliostatRayTracer(
            scenario=scenario,
            heliostat_group=hg,
            blocking_active=False,
            world_size=1,
            rank=0,
            batch_size=1,
            random_seed=experiment.RAY_SEED,
        )
        with exact_blocking():
            flux, _, _, _ = tracer.trace_rays(
                incident_ray_directions=sun,
                active_heliostats_mask=mask,
                target_area_indices=target,
                device=device,
            )
        return flux[0].detach().unsqueeze(0)

    gt_flux = render(truth)
    pred_flux = render(stage1_checkpoint)

    loss_fn = MultiScaleProjectionLoss(scales=SCALES)
    target_norm = loss_fn._normalize_image(gt_flux)
    pred_norm = loss_fn._normalize_image(pred_flux)

    def pool(t, scale):
        return torch.nn.functional.adaptive_avg_pool2d(t.unsqueeze(1), (scale, scale)).squeeze(1)

    gt_16 = pool(target_norm, 16)
    pred_16 = pool(pred_norm, 16)
    gt_p = loss_fn._normalize_projection(loss_fn._projection(gt_16, 16, "e"))[0].numpy()
    pred_p = loss_fn._normalize_projection(loss_fn._projection(pred_16, 16, "e"))[0].numpy()
    gt_cdf = np.cumsum(gt_p)
    pred_cdf = np.cumsum(pred_p)

    dir_counts = {16: {}, 32: {}, 64: {}}
    for scale in SCALES:
        rc = scale
        diag = 2 * scale - 1
        dir_counts[scale] = {"e": rc - 1, "u": rc - 1, "diag_pos": diag - 1, "diag_neg": diag - 1}

    fig = plt.figure(figsize=(22, 17))
    gs_cdf = fig.add_gridspec(1, 1, left=0.30, right=0.70, top=0.965, bottom=0.72)
    gs_diagram = fig.add_gridspec(1, 1, left=0.0, right=1.0, top=0.70, bottom=0.02)

    # ---- Top: one real CDF-vs-CDF comparison ----
    ax_cdf = fig.add_subplot(gs_cdf[0, 0])
    x16 = np.arange(16)
    ax_cdf.plot(x16, gt_cdf, color=COLOR_GT, lw=2.4, label="GT CDF")
    ax_cdf.plot(x16, pred_cdf, color=COLOR_PRED, lw=2.4, label="predicted CDF")
    ax_cdf.fill_between(x16, gt_cdf, pred_cdf, color="#999999", alpha=0.35, lw=0)
    for i, c in zip(EXAMPLES, EX_COLORS):
        y0, y1 = gt_cdf[i], pred_cdf[i]
        ax_cdf.annotate("", xy=(i, y1), xytext=(i, y0), arrowprops=dict(arrowstyle="<->", color=c, lw=2.0))
        ax_cdf.scatter([i, i], [y0, y1], color=c, s=45, zorder=5, edgecolor="black", linewidth=0.6)
    ax_cdf.text(EXAMPLES[0], max(gt_cdf[EXAMPLES[0]], pred_cdf[EXAMPLES[0]]) + 0.10, r"$d_i$", color=EX_COLORS[0], fontsize=13, ha="center", fontweight="bold")
    ax_cdf.text(EXAMPLES[1], max(gt_cdf[EXAMPLES[1]], pred_cdf[EXAMPLES[1]]) + 0.10, r"$d_j$", color=EX_COLORS[1], fontsize=13, ha="center", fontweight="bold")
    ax_cdf.set_title("compare the two CDFs, point by point ('e' direction, scale 16)", fontsize=13.5, fontweight="bold")
    ax_cdf.set_xlabel("column index (0-15)")
    ax_cdf.legend(fontsize=9.5, loc="lower right", framealpha=0.9)
    ax_cdf.set_ylim(0, 1.3)
    ax_cdf.set_xticks(x16)

    # ---- Diagram ----
    ax = fig.add_subplot(gs_diagram[0, 0])
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, text, *, fc="#f4f4f4", ec="#888888", fs=11, fw="normal", tc="black"):
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.35",
            facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=fw, color=tc, zorder=3)
        return x + w / 2, y, x + w / 2, y + h

    def arrow(x0, y0, x1, y1, color="#666666", lw=1.5):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=2, shrinkB=2), zorder=1,
        )

    # ---- 4 direction boxes, scale 16 ----
    dxs = [4, 22, 40, 58]
    dir_box_w = 15
    dir_box_y = 26
    dir_centers = {}
    for d, dx in zip(DIRECTIONS, dxs):
        n = dir_counts[16][d]
        highlight = d == "e"
        cx, by, tx, ty = box(
            dx, dir_box_y, dir_box_w, 11,
            f"{DIR_LABELS[d]}\n{n} diffs\nmean |Δ|  →  $L_{{{DIR_LABELS[d]}}}$",
            fc="white" if not highlight else "#eaf3fa",
            ec=DIR_COLORS[d], fs=10.5, fw="bold", tc=DIR_COLORS[d],
        )
        dir_centers[d] = (cx, by)

    cluster_cx = sum(c for c, _ in dir_centers.values()) / 4
    ax.text(cluster_cx, 41.5, "scale 16x16", ha="center", fontsize=13, fontweight="bold")
    ax.text(59, 48.5, "average |distance| across all 15 points  →  1 number for this direction", ha="center", fontsize=12.5, style="italic")
    e_cx, _ = dir_centers["e"]
    arrow(e_cx, 45.5, e_cx, dir_box_y + 11 + 0.6, color=EX_COLORS[0], lw=1.8)

    proj16_cx, proj16_y = cluster_cx, 13
    box(proj16_cx - 15, proj16_y, 30, 9, "average of 4 directions\n=  loss @ 16x16", fc="#eef3fb", ec="#345", fs=11, fw="bold")
    for d in DIRECTIONS:
        cx, by = dir_centers[d]
        arrow(cx, by, proj16_cx, proj16_y + 9, color=DIR_COLORS[d])

    # ---- Scales 32 and 64, collapsed ----
    scale_bottoms = {}
    for scale, cx in ((32, 87.5), (64, 107)):
        counts = "+".join(str(dir_counts[scale][d]) for d in DIRECTIONS)
        box(
            cx - 8.5, 13, 17, 25,
            f"scale {scale}x{scale}\n(same recipe)\n\n{counts} diffs\n→ 4 dir. means\n→ average\n=  loss @ {scale}",
            fc="#f6f6f6", ec="#888", fs=9.5,
        )
        scale_bottoms[scale] = (cx, 13)

    # ---- Final weighted sum ----
    final_cx, final_y = 61, 1
    box(final_cx - 28, final_y, 56, 9, "weighted sum across scales\n0.5×L16 + 0.3×L32 + 0.2×L64", fc="#fdeee0", ec="#b8601a", fs=11.5, fw="bold")
    arrow(proj16_cx, proj16_y, final_cx - 20, final_y + 9, color="#345")
    arrow(*scale_bottoms[32], final_cx, final_y + 9, color="#888")
    arrow(*scale_bottoms[64], final_cx + 20, final_y + 9, color="#888")

    fig.suptitle(
        "From CDF differences to one loss number - pure projection loss, no pixel term",
        fontsize=17, fontweight="bold", y=0.995,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_pure_pipeline.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
