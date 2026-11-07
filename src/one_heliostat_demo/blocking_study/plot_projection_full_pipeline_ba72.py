"""Presentation figure: the full reduction funnel, real numbers throughout.

One BA72 image pair (GT vs pre-Stage-2 prediction). Shows, with real computed
values end to end: 15/15/30/30 raw CDF differences at scale 16 -> 4 direction
means -> averaged into one projection number -> blended with the pixel term
-> repeated (collapsed) at scales 32 and 64 -> weighted sum -> the single
final scalar loss for this sample. This is the "how do we go from lots of
numbers to one number" picture, more intuitive than the formula alone.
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
SCALE_WEIGHTS = (0.5, 0.3, 0.2)
PROJECTION_WEIGHT = 0.7
DELTA = 0.02
OUTPUT = OUT / "orientation_only"

DIRECTIONS = ["e", "u", "diag_pos", "diag_neg"]
DIR_COLORS = {"e": "#0b6e9c", "u": "#c22b2b", "diag_pos": "#1c7a34", "diag_neg": "#b36b00"}
DIR_LABELS = {"e": "e", "u": "u", "diag_pos": "diag+", "diag_neg": "diag-"}


def smooth_l1_mean(diff: torch.Tensor, delta: float) -> float:
    absolute = diff.abs()
    loss = torch.where(absolute < delta, 0.5 * diff.square() / delta, absolute - 0.5 * delta)
    return float(loss.mean())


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

    loss_fn = MultiScaleProjectionLoss(scales=SCALES, scale_weights=SCALE_WEIGHTS)
    reference_loss = float(loss_fn(pred_flux, gt_flux)[0])

    target_norm = loss_fn._normalize_image(gt_flux)
    pred_norm = loss_fn._normalize_image(pred_flux)

    per_scale = {}
    for scale in SCALES:
        pred_s = torch.nn.functional.adaptive_avg_pool2d(pred_norm.unsqueeze(1), (scale, scale)).squeeze(1)
        target_s = torch.nn.functional.adaptive_avg_pool2d(target_norm.unsqueeze(1), (scale, scale)).squeeze(1)
        dir_losses = {}
        dir_counts = {}
        for d in DIRECTIONS:
            pred_p = loss_fn._normalize_projection(loss_fn._projection(pred_s, scale, d))
            target_p = loss_fn._normalize_projection(loss_fn._projection(target_s, scale, d))
            diff = pred_p.cumsum(dim=-1)[..., :-1] - target_p.cumsum(dim=-1)[..., :-1]
            dir_losses[d] = smooth_l1_mean(diff, DELTA)
            dir_counts[d] = diff.shape[-1]
        projection_avg = sum(dir_losses.values()) / len(dir_losses)
        pixel = smooth_l1_mean(pred_s - target_s, DELTA)
        blended = PROJECTION_WEIGHT * projection_avg + (1 - PROJECTION_WEIGHT) * pixel
        per_scale[scale] = dict(
            dir_losses=dir_losses, dir_counts=dir_counts,
            projection_avg=projection_avg, pixel=pixel, blended=blended,
        )

    final = sum(w * per_scale[s]["blended"] for w, s in zip(SCALE_WEIGHTS, SCALES))
    assert abs(final - reference_loss) < 1e-5, (final, reference_loss)

    fig, ax = plt.subplots(figsize=(21, 13))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, *, fc="#f4f4f4", ec="#888888", fs=10.5, fw="normal", tc="black"):
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.35",
            facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=fw, color=tc, zorder=3)
        return x + w / 2, y, x + w / 2, y + h

    def arrow(x0, y0, x1, y1, color="#666666", lw=1.4):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=2, shrinkB=2), zorder=1,
        )

    # ---- Scale 16 branch, fully expanded ----
    s16 = per_scale[16]
    dxs = [8, 30, 52, 74]
    dir_box_y = 84
    dir_centers = {}
    for d, dx in zip(DIRECTIONS, dxs):
        n = s16["dir_counts"][d]
        cx, by, tx, ty = box(
            dx, dir_box_y, 18, 11,
            f"{DIR_LABELS[d]}\n{n} diffs → mean\n= {s16['dir_losses'][d]:.4f}",
            fc="white", ec=DIR_COLORS[d], fs=10, fw="bold", tc=DIR_COLORS[d],
        )
        dir_centers[d] = (cx, by)

    proj16_cx, proj16_y = 33, 66
    box(proj16_cx - 13, proj16_y, 26, 10, f"average of 4 directions\nprojection@16 = {s16['projection_avg']:.4f}", fc="#eef3fb", ec="#345", fs=10, fw="bold")
    for d in DIRECTIONS:
        cx, by = dir_centers[d]
        arrow(cx, by, proj16_cx, proj16_y + 10, color=DIR_COLORS[d])

    pixel16_cx, pixel16_y = 58, 66
    box(pixel16_cx - 9, pixel16_y, 18, 10, f"pixel term@16\n= {s16['pixel']:.4f}", fc="#f6f6f6", ec="#888", fs=10)

    blend16_cx, blend16_y = 45, 48
    box(blend16_cx - 15, blend16_y, 30, 10, f"0.7×proj + 0.3×pixel\nloss@16x16 = {s16['blended']:.4f}", fc="#eaf7ec", ec="#2f7d3c", fs=10.5, fw="bold")
    arrow(proj16_cx, proj16_y, blend16_cx - 6, blend16_y + 10, color="#345")
    arrow(pixel16_cx, pixel16_y, blend16_cx + 6, blend16_y + 10, color="#888")

    ax.text(41, 96.5, "scale 16x16 - fully expanded", ha="center", fontsize=13, fontweight="bold")

    # ---- Scales 32 and 64, collapsed (same recipe) ----
    scale_box_bottoms = {}
    for scale, cx in ((32, 79), (64, 98.5)):
        s = per_scale[scale]
        counts = f"{s['dir_counts']['e']}+{s['dir_counts']['u']}+{s['dir_counts']['diag_pos']}+{s['dir_counts']['diag_neg']}"
        box(
            cx - 8.5, 44, 17, 26,
            f"scale {scale}x{scale}\n(same recipe)\n\n{counts} diffs\n→ 4 dir. means\n→ avg = {s['projection_avg']:.4f}\n\n+ pixel = {s['pixel']:.4f}\n\nloss@{scale} = {s['blended']:.4f}",
            fc="#f6f6f6", ec="#888", fs=8.5,
        )
        scale_box_bottoms[scale] = (cx, 44)

    # ---- Final weighted sum across scales ----
    final_cx, final_y = 60, 18
    box(final_cx - 22, final_y, 44, 13, f"weighted sum across scales\n0.5×L16 + 0.3×L32 + 0.2×L64\n= {final:.4f}", fc="#fdeee0", ec="#b8601a", fs=11.5, fw="bold")
    arrow(blend16_cx, blend16_y, final_cx - 17, final_y + 13, color="#2f7d3c")
    arrow(*scale_box_bottoms[32], final_cx - 2, final_y + 13, color="#888")
    arrow(*scale_box_bottoms[64], final_cx + 17, final_y + 13, color="#888")

    box(final_cx - 12, 2, 24, 10, f"final projection loss\nfor this sample\n= {final:.4f}", fc="#fff3cd", ec="#c98a00", fs=11.5, fw="bold")
    arrow(final_cx, final_y, final_cx, 12, color="#b8601a")

    fig.suptitle(
        "From many CDF differences to one loss number - the full funnel (BA72, real values)",
        fontsize=16.5, fontweight="bold", y=0.985,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_full_pipeline.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")
    print(f"final = {final:.6f}  (matches loss_fn output: {reference_loss:.6f})")


if __name__ == "__main__":
    main()
