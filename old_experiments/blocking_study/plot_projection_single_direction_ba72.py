"""Presentation figure: zoom into just the 'e' (horizontal) marginal.

One BA72 ground-truth flux image, pooled to 16x16. Walks through exactly two
of the 16 vertical integration lines explicitly (one number each), waves at
the remaining 14, then shows the full 16-value marginal and how it becomes a
CDF (normalize to unit mass, then cumulative sum).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
SCALE = 16
DIRECTION = "e"
LINE1_COL = 6
LINE2_COL = 9
COLOR1 = "#54c6eb"
COLOR2 = "#f9b233"
MUTED = "#5a5a5a"
OUTPUT = OUT / "orientation_only"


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
    sample = sorted((DATA / "paired/test").glob("*.npz"))[SAMPLE_INDEX]
    data = np.load(sample)
    sun = torch.from_numpy(data["sun"]).unsqueeze(0)
    motor = torch.from_numpy(data["motor"]).unsqueeze(0)
    target = torch.tensor([int(data["target"])])

    restore(kin, truth)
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
    gt_flux = flux[0].detach().numpy()

    loss_fn = MultiScaleProjectionLoss()
    gt_t = torch.from_numpy(gt_flux).float().unsqueeze(0)
    gt_norm = loss_fn._normalize_image(gt_t)
    pooled = torch.nn.functional.adaptive_avg_pool2d(
        gt_norm.unsqueeze(1), (SCALE, SCALE)
    ).squeeze(1)
    img = pooled[0].numpy()

    raw = loss_fn._projection(pooled, SCALE, DIRECTION)[0].numpy()
    normalized = loss_fn._normalize_projection(loss_fn._projection(pooled, SCALE, DIRECTION))[0].numpy()
    cdf = np.cumsum(normalized)

    fig = plt.figure(figsize=(15, 13))
    gs_top = fig.add_gridspec(1, 12, left=0.06, right=0.97, top=0.90, bottom=0.55, wspace=0.35)
    gs_mid = fig.add_gridspec(1, 1, left=0.08, right=0.95, top=0.46, bottom=0.28)
    gs_bot = fig.add_gridspec(1, 1, left=0.08, right=0.95, top=0.20, bottom=0.03)

    def draw_image(ax, highlight_col=None, color=None, faint_cols=None):
        ax.imshow(img, origin="upper", cmap="inferno", vmin=0, vmax=img.max(), interpolation="nearest")
        h = img.shape[0]
        if faint_cols:
            for c in faint_cols:
                ax.plot([c, c], [0, h - 1], color="#bbbbbb", lw=0.7, alpha=0.35)
        if highlight_col is not None:
            ax.plot([highlight_col, highlight_col], [0, h - 1], color=color, lw=3.2)
        ax.set_xlim(-0.5, img.shape[1] - 0.5); ax.set_ylim(h - 0.5, -0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("black")

    ax1 = fig.add_subplot(gs_top[0, 0:3])
    draw_image(ax1, LINE1_COL, COLOR1)
    ax1.set_title(f"line 1 (column {LINE1_COL})", fontsize=13, color=COLOR1, fontweight="bold")
    ax1.text(
        0.5, -0.10, f"sum along this line = {raw[LINE1_COL]:.3f}",
        transform=ax1.transAxes, ha="center", va="top", fontsize=11.5, color=COLOR1, fontweight="bold",
    )

    ax2 = fig.add_subplot(gs_top[0, 3:6])
    draw_image(ax2, LINE2_COL, COLOR2)
    ax2.set_title(f"line 2 (column {LINE2_COL})", fontsize=13, color=COLOR2, fontweight="bold")
    ax2.text(
        0.5, -0.10, f"sum along this line = {raw[LINE2_COL]:.3f}",
        transform=ax2.transAxes, ha="center", va="top", fontsize=11.5, color=COLOR2, fontweight="bold",
    )

    other_cols = [c for c in range(SCALE) if c not in (LINE1_COL, LINE2_COL)]
    ax3 = fig.add_subplot(gs_top[0, 6:9])
    draw_image(ax3, faint_cols=other_cols)
    ax3.set_title("...", fontsize=20, color="white", fontweight="bold")
    ax3.text(
        0.5, -0.10, "14 more lines\n→ 14 more numbers",
        transform=ax3.transAxes, ha="center", va="top", fontsize=12, color="#333333", fontweight="bold",
    )

    ax4 = fig.add_subplot(gs_top[0, 9:12])
    ax4.axis("off")
    ax4.text(
        0.5, 0.55, "→", fontsize=40, ha="center", va="center", fontweight="bold",
    )
    ax4.text(
        0.5, 0.15, "16 numbers total:\nthe 'e' marginal", ha="center", va="center", fontsize=12.5, fontweight="bold",
    )

    ax_bar = fig.add_subplot(gs_mid[0, 0])
    colors = [COLOR1 if c == LINE1_COL else COLOR2 if c == LINE2_COL else MUTED for c in range(SCALE)]
    bars = ax_bar.bar(np.arange(SCALE), raw, color=colors, edgecolor="black", linewidth=0.5)
    for c in (LINE1_COL, LINE2_COL):
        ax_bar.text(c, raw[c], f"{raw[c]:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax_bar.set_xticks(np.arange(SCALE))
    ax_bar.set_xlabel("column index (0-15)", fontsize=11)
    ax_bar.set_ylabel("raw sum along line", fontsize=11)
    ax_bar.set_title("the full 'e' marginal - one bar per line", fontsize=13, fontweight="bold")

    ax_cdf = fig.add_subplot(gs_bot[0, 0])
    x = np.arange(SCALE)
    ax_cdf.plot(x, cdf, color="#333333", lw=2.0, zorder=2)
    ax_cdf.fill_between(x, cdf, 0, color="#cccccc", alpha=0.4, lw=0, zorder=1)
    ax_cdf.scatter([LINE1_COL], [cdf[LINE1_COL]], color=COLOR1, s=110, zorder=3, edgecolor="black")
    ax_cdf.scatter([LINE2_COL], [cdf[LINE2_COL]], color=COLOR2, s=110, zorder=3, edgecolor="black")
    ax_cdf.set_xticks(np.arange(SCALE))
    ax_cdf.set_xlabel("column index (0-15)", fontsize=11)
    ax_cdf.set_ylabel("cumulative sum", fontsize=11)
    ax_cdf.set_title(
        "normalize the 16 numbers to unit mass, then cumulative-sum → CDF (this is what smooth-L1 compares)",
        fontsize=12.5, fontweight="bold",
    )
    ax_cdf.set_ylim(0, 1.05)

    fig.text(
        0.5, 0.965,
        "Zooming into one direction: the 'e' (horizontal) marginal, at scale 16x16 (BA72, ground truth)",
        ha="center", fontsize=15, fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_single_direction_mechanism.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
