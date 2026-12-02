"""Presentation figure: how the projection-loss NUMBER actually gets computed.

GT branch: pooled flux -> line 1 -> its CDF (one of 16 lines in the 'e'
direction at scale 16). Predicted branch: the raw predicted flux -> pooled ->
line 1 at the same column -> its CDF. Then the two CDFs are compared point by
point with smooth-L1 - this figure shows that comparison explicitly and
spells out the formula term by term.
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
LINE_COL = 6
COLOR_GT = "#54c6eb"
COLOR_PRED = "#f9b233"
OUTPUT = OUT / "orientation_only"
DELTA = 0.02


def smooth_l1(diff: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(diff)
    return np.where(absolute < delta, 0.5 * diff**2 / delta, absolute - 0.5 * delta)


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

    def render(checkpoint: dict) -> np.ndarray:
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
        return flux[0].detach().numpy()

    gt_flux = render(truth)
    pred_flux = render(stage1_checkpoint)

    loss_fn = MultiScaleProjectionLoss()

    def pool(flux: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(flux).float().unsqueeze(0)
        norm = loss_fn._normalize_image(t)
        pooled = torch.nn.functional.adaptive_avg_pool2d(norm.unsqueeze(1), (SCALE, SCALE)).squeeze(1)
        return pooled

    gt_pooled = pool(gt_flux)
    pred_pooled = pool(pred_flux)
    gt_img = gt_pooled[0].numpy()
    pred_img = pred_pooled[0].numpy()

    gt_norm_proj = loss_fn._normalize_projection(loss_fn._projection(gt_pooled, SCALE, DIRECTION))[0].numpy()
    pred_norm_proj = loss_fn._normalize_projection(loss_fn._projection(pred_pooled, SCALE, DIRECTION))[0].numpy()
    gt_cdf_full = np.cumsum(gt_norm_proj)
    pred_cdf_full = np.cumsum(pred_norm_proj)
    gt_cdf = gt_cdf_full[:-1]
    pred_cdf = pred_cdf_full[:-1]
    diff = pred_cdf - gt_cdf
    per_point_loss = smooth_l1(diff, DELTA)
    loss_e = per_point_loss.mean()

    fig = plt.figure(figsize=(16, 18))
    gs_gt = fig.add_gridspec(1, 6, left=0.08, right=0.92, top=0.955, bottom=0.79, wspace=0.5)
    gs_pred = fig.add_gridspec(1, 10, left=0.05, right=0.97, top=0.735, bottom=0.565, wspace=0.55)
    gs_cmp = fig.add_gridspec(1, 8, left=0.06, right=0.96, top=0.505, bottom=0.335, wspace=0.6)
    gs_formula = fig.add_gridspec(1, 1, left=0.06, right=0.96, top=0.30, bottom=0.02)

    def draw_pooled(ax, img, col, color):
        ax.imshow(img, origin="upper", cmap="inferno", vmin=0, vmax=img.max(), interpolation="nearest")
        h = img.shape[0]
        ax.plot([col, col], [0, h - 1], color=color, lw=3.2)
        ax.set_xlim(-0.5, img.shape[1] - 0.5); ax.set_ylim(h - 0.5, -0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("black")

    # --- GT branch ---
    ax_gt_img = fig.add_subplot(gs_gt[0, 0:3])
    draw_pooled(ax_gt_img, gt_img, LINE_COL, COLOR_GT)
    ax_gt_img.set_title(f"GT, pooled 16x16, line 1 (col {LINE_COL})", fontsize=12.5, color=COLOR_GT, fontweight="bold")
    ax_gt_img.text(
        0.5, -0.09, "this is 1 of 16 lines in the 'e' direction",
        transform=ax_gt_img.transAxes, ha="center", va="top", fontsize=10.5, color="#333333",
    )

    ax_gt_cdf = fig.add_subplot(gs_gt[0, 3:6])
    x16 = np.arange(SCALE)
    ax_gt_cdf.plot(x16, gt_cdf_full, color=COLOR_GT, lw=2.2)
    ax_gt_cdf.fill_between(x16, gt_cdf_full, 0, color=COLOR_GT, alpha=0.2, lw=0)
    ax_gt_cdf.scatter([LINE_COL], [gt_cdf_full[LINE_COL]], color=COLOR_GT, s=120, edgecolor="black", zorder=3)
    ax_gt_cdf.set_title("GT CDF ('e' direction)", fontsize=12.5, color=COLOR_GT, fontweight="bold")
    ax_gt_cdf.set_xticks(x16); ax_gt_cdf.tick_params(labelsize=8)
    ax_gt_cdf.set_ylim(0, 1.05)

    # --- Predicted branch ---
    ax_pred_raw = fig.add_subplot(gs_pred[0, 0:3])
    vmax = max(gt_flux.max(), pred_flux.max())
    ax_pred_raw.imshow(pred_flux, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
    ax_pred_raw.set_title("predicted flux (raw, full res)\npre-Stage-2, illustrative", fontsize=12, color=COLOR_PRED, fontweight="bold")
    ax_pred_raw.set_xticks([]); ax_pred_raw.set_yticks([]); ax_pred_raw.set_facecolor("black")

    ax_arrow = fig.add_subplot(gs_pred[0, 3])
    ax_arrow.axis("off")
    ax_arrow.text(0.5, 0.5, "pool\n→", fontsize=18, ha="center", va="center", fontweight="bold")

    ax_pred_img = fig.add_subplot(gs_pred[0, 4:7])
    draw_pooled(ax_pred_img, pred_img, LINE_COL, COLOR_PRED)
    ax_pred_img.set_title(f"predicted, pooled 16x16\nline 1, same column ({LINE_COL})", fontsize=12, color=COLOR_PRED, fontweight="bold")

    ax_pred_cdf = fig.add_subplot(gs_pred[0, 7:10])
    ax_pred_cdf.plot(x16, pred_cdf_full, color=COLOR_PRED, lw=2.2)
    ax_pred_cdf.fill_between(x16, pred_cdf_full, 0, color=COLOR_PRED, alpha=0.2, lw=0)
    ax_pred_cdf.scatter([LINE_COL], [pred_cdf_full[LINE_COL]], color=COLOR_PRED, s=120, edgecolor="black", zorder=3)
    ax_pred_cdf.set_title("predicted CDF ('e' direction)", fontsize=12.5, color=COLOR_PRED, fontweight="bold")
    ax_pred_cdf.set_xticks(x16); ax_pred_cdf.tick_params(labelsize=8)
    ax_pred_cdf.set_ylim(0, 1.05)

    # --- Comparison ---
    ax_overlay = fig.add_subplot(gs_cmp[0, 0:4])
    ax_overlay.plot(x16, gt_cdf_full, color=COLOR_GT, lw=2.2, label="GT CDF")
    ax_overlay.plot(x16, pred_cdf_full, color=COLOR_PRED, lw=2.2, label="predicted CDF")
    ax_overlay.fill_between(x16, gt_cdf_full, pred_cdf_full, color="#888888", alpha=0.4, lw=0)
    ax_overlay.set_title("compare point by point: predicted CDF - GT CDF", fontsize=12.5, fontweight="bold")
    ax_overlay.legend(fontsize=9, loc="upper left", framealpha=0.9)
    ax_overlay.set_xticks(x16); ax_overlay.tick_params(labelsize=8)
    ax_overlay.set_ylim(0, 1.05)

    ax_diff = fig.add_subplot(gs_cmp[0, 4:8])
    xi = np.arange(len(diff))
    bar_colors = ["#c0392b" if abs(d) >= DELTA else "#e67e22" for d in diff]
    ax_diff.bar(xi, diff, color=bar_colors, edgecolor="black", linewidth=0.4)
    ax_diff.axhline(0, color="black", lw=0.8)
    ax_diff.axhline(DELTA, color="gray", ls="--", lw=0.8)
    ax_diff.axhline(-DELTA, color="gray", ls="--", lw=0.8)
    ax_diff.text(len(diff) - 0.5, DELTA, f" δ={DELTA}", fontsize=8, va="bottom", ha="right", color="gray")
    ax_diff.set_title(f"the 15 differences fed to smooth-L1\nmean = {loss_e:.4f} = this direction's loss", fontsize=11.5, fontweight="bold")
    ax_diff.set_xticks(xi); ax_diff.tick_params(labelsize=8)

    # --- Formula ---
    ax_f = fig.add_subplot(gs_formula[0, 0])
    ax_f.axis("off")
    formula_lines = [
        r"$d_i \;=\; \mathrm{CDF}^{pred}_i \;-\; \mathrm{CDF}^{gt}_i$   for each of the 15 comparison points (16 CDF values, trailing 1.0 dropped)",
        "",
        r"if  $|d_i| < \delta$ :   $\ell(d_i) = d_i^{2} \,/\, 2\delta$"
        "        "
        r"if  $|d_i| \geq \delta$ :   $\ell(d_i) = |d_i| - \delta/2$",
        "",
        r"$\mathcal{L}_e \;=\; \dfrac{1}{15}\sum_i \ell(d_i)$"
        f"   =  {loss_e:.4f}   (this direction's contribution to the loss)",
        "",
        f"δ = {DELTA}  (projection_delta): the switch point between the two regimes",
        "small gaps (|d_i| < δ): penalized quadratically, like an L2 loss  →  smooth, well-behaved gradients near zero",
        "large gaps (|d_i| ≥ δ): penalized linearly, like an L1 loss  →  a few big outlier gaps can't dominate the loss",
        r"$\mathcal{L}_e$ is one of 4 direction losses (e, u, diag+, diag-), averaged together, at one of 3 pyramid scales (16, 32, 64)",
    ]
    ax_f.text(
        0.5, 0.95, "\n".join(formula_lines), transform=ax_f.transAxes, ha="center", va="top",
        fontsize=13, linespacing=2.0,
        bbox=dict(facecolor="#f4f4f4", edgecolor="#999999", boxstyle="round,pad=1.0"),
    )

    fig.text(
        0.5, 0.978,
        "How the projection-loss number is actually computed (BA72, 'e' direction, scale=16x16)",
        ha="center", fontsize=15.5, fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_loss_computation.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")
    print(f"loss_e = {loss_e:.6f}")


if __name__ == "__main__":
    main()
