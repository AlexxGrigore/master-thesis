"""Presentation figure: what happens AFTER the two CDFs are compared.

Picks up exactly where the CDF overlay leaves off. Left: the vertical gap
between the two CDF curves at a few example points, drawn explicitly as
d_i = predicted - GT. Right: the smooth-L1 penalty curve itself (quadratic
near zero, linear far away), with those same example gaps placed on it, so
the reader can see gap-in -> penalty-out directly. A single compact formula
banner ties the two panels together.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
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
COLOR_GT = "#54c6eb"
COLOR_PRED = "#f9b233"
OUTPUT = OUT / "orientation_only"
DELTA = 0.02
EXAMPLES = [1, 11, 6]
EX_COLORS = ["#2ecc71", "#9b59b6", "#c0392b"]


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

    def pool(flux: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(flux).float().unsqueeze(0)
        norm = loss_fn._normalize_image(t)
        return torch.nn.functional.adaptive_avg_pool2d(norm.unsqueeze(1), (SCALE, SCALE)).squeeze(1)

    gt_pooled = pool(gt_flux)
    pred_pooled = pool(pred_flux)

    gt_norm_proj = loss_fn._normalize_projection(loss_fn._projection(gt_pooled, SCALE, DIRECTION))[0].numpy()
    pred_norm_proj = loss_fn._normalize_projection(loss_fn._projection(pred_pooled, SCALE, DIRECTION))[0].numpy()
    gt_cdf_full = np.cumsum(gt_norm_proj)
    pred_cdf_full = np.cumsum(pred_norm_proj)
    gt_cdf = gt_cdf_full[:-1]
    pred_cdf = pred_cdf_full[:-1]
    diff = pred_cdf - gt_cdf
    per_point_loss = smooth_l1(diff, DELTA)
    loss_e = per_point_loss.mean()

    fig = plt.figure(figsize=(11, 11))
    gs_top = fig.add_gridspec(1, 1, left=0.10, right=0.94, top=0.88, bottom=0.36)
    gs_formula = fig.add_gridspec(1, 1, left=0.08, right=0.92, top=0.24, bottom=0.03)

    # --- The gap, drawn explicitly ---
    ax_gap = fig.add_subplot(gs_top[0, 0])
    x16 = np.arange(SCALE)
    ax_gap.plot(x16, gt_cdf_full, color=COLOR_GT, lw=2.4, label="GT CDF", zorder=2)
    ax_gap.plot(x16, pred_cdf_full, color=COLOR_PRED, lw=2.4, label="predicted CDF", zorder=2)
    ax_gap.fill_between(x16, gt_cdf_full, pred_cdf_full, color="#cccccc", alpha=0.35, lw=0, zorder=1)
    for i, c in zip(EXAMPLES, EX_COLORS):
        y0, y1 = gt_cdf_full[i], pred_cdf_full[i]
        ax_gap.annotate(
            "", xy=(i, y1), xytext=(i, y0),
            arrowprops=dict(arrowstyle="<->", color=c, lw=2.2), zorder=4,
        )
        ax_gap.scatter([i, i], [y0, y1], color=c, s=55, zorder=5, edgecolor="black", linewidth=0.6)
        label_y = max(y0, y1) + 0.06
        ax_gap.text(
            i, label_y, f"$d_{{{i}}}$ = {y1:.3f} - {y0:.3f}\n= {diff[i]:+.3f}",
            ha="center", va="bottom", fontsize=10, color=c, fontweight="bold",
        )
    ax_gap.set_title("the gap at each point: $d_i$ = predicted CDF - GT CDF", fontsize=13.5, fontweight="bold")
    ax_gap.set_xlabel("column index (0-15)", fontsize=11)
    ax_gap.legend(fontsize=9.5, loc="lower right", framealpha=0.9)
    ax_gap.set_xticks(x16); ax_gap.tick_params(labelsize=8.5)
    ax_gap.set_ylim(0, 1.28)

    # --- Formula banner ---
    ax_f = fig.add_subplot(gs_formula[0, 0])
    ax_f.axis("off")
    ax_f.text(
        0.5, 0.72,
        r"$\ell(d)=\dfrac{d^{2}}{2\delta}\;\;(|d|<\delta)\qquad\qquad\ell(d)=|d|-\dfrac{\delta}{2}\;\;(|d|\geq\delta)$",
        transform=ax_f.transAxes, ha="center", va="center", fontsize=17,
    )
    ax_f.text(
        0.5, 0.30,
        r"$\mathcal{L}_e=\dfrac{1}{15}\sum_i \ell(d_i)\;=\;$" + f"{loss_e:.4f}",
        transform=ax_f.transAxes, ha="center", va="center", fontsize=17,
    )
    ax_f.add_patch(
        matplotlib.patches.FancyBboxPatch(
            (0.02, 0.06), 0.96, 0.88, transform=ax_f.transAxes,
            facecolor="#f6f7f9", edgecolor="#c9ccd1", linewidth=1.2,
            boxstyle="round,pad=0.02,rounding_size=0.06", zorder=-1,
        )
    )

    fig.text(
        0.5, 0.955,
        "From CDF gap to loss number: the smooth-L1 step",
        ha="center", fontsize=17, fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_smooth_l1_mechanism.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
