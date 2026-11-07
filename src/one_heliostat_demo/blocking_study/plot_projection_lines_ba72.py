"""Presentation figure: what the projection loss actually sums over.

One BA72 ground-truth flux image, walked through the full projection-loss
pipeline step by step:
  1. the flux image, with the actual integration lines for each of the four
     directions (e, u, diag_pos, diag_neg) drawn on top,
  2. the resulting intensity marginal (one number per line),
  3. its cumulative distribution (CDF) - the quantity smooth-L1 compares
     against the same curve from a predicted image.

Uses MultiScaleProjectionLoss's own methods for the marginals/CDFs so the
numbers match the real loss exactly; the overlay lines are illustrative
(drawn at full image resolution) even though the loss itself works on a
32x32 pooled version.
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

from artist_extensions.projection_loss import MultiScaleProjectionLoss

SAMPLE_INDEX = 5
SCALE = 32
N_LINES = {"e": SCALE, "u": SCALE, "diag_pos": 2 * SCALE - 1, "diag_neg": 2 * SCALE - 1}
OUTPUT = OUT / "orientation_only"

DIRECTIONS = ["e", "u", "diag_pos", "diag_neg"]
TITLES = {
    "e": f"e: sum down each of\n{N_LINES['e']} vertical lines",
    "u": f"u: sum across each of\n{N_LINES['u']} horizontal lines",
    "diag_pos": f"diag+: sum along each of\n{N_LINES['diag_pos']} ↗ lines",
    "diag_neg": f"diag-: sum along each of\n{N_LINES['diag_neg']} ↘ lines",
}
LINE_STYLE = {
    "e": dict(lw=0.6, alpha=0.45),
    "u": dict(lw=0.6, alpha=0.45),
    "diag_pos": dict(lw=0.45, alpha=0.3),
    "diag_neg": dict(lw=0.45, alpha=0.3),
}
COLORS = {
    "e": "#54c6eb",
    "u": "#f96d6d",
    "diag_pos": "#8ce99a",
    "diag_neg": "#f9b233",
}
TITLE_COLORS = {
    "e": "#0b6e9c",
    "u": "#c22b2b",
    "diag_pos": "#1c7a34",
    "diag_neg": "#b36b00",
}


def restore(kin, checkpoint: dict) -> None:
    kin.translation_deviation_parameters.data.copy_(checkpoint["translation"])
    kin.rotation_deviation_parameters.data.copy_(checkpoint["rotation"])
    kin.actuators.optimizable_parameters.data.copy_(checkpoint["act_angle"])
    kin.actuators.non_optimizable_parameters.data.copy_(checkpoint["act_offset"])
    kin._base_position_deviation = checkpoint["base_pos"].clone()


def line_segments(direction: str, height: int, width: int, n_lines: int) -> list[tuple[float, float, float, float]]:
    """Return [(x0, y0, x1, y1), ...] illustrative integration lines in pixel coords."""
    segments = []
    if direction == "e":
        for x in np.linspace(0, width - 1, n_lines):
            segments.append((x, 0, x, height - 1))
    elif direction == "u":
        for y in np.linspace(0, height - 1, n_lines):
            segments.append((0, y, width - 1, y))
    elif direction == "diag_pos":
        for k in np.linspace(0, height + width - 2, n_lines + 2)[1:-1]:
            x0 = max(0.0, k - (height - 1))
            x1 = min(width - 1.0, k)
            y0 = k - x0
            y1 = k - x1
            segments.append((x0, y0, x1, y1))
    elif direction == "diag_neg":
        for k in np.linspace(-(width - 1), height - 1, n_lines + 2)[1:-1]:
            x0 = max(0.0, -k)
            x1 = min(width - 1.0, height - 1 - k)
            y0 = k + x0
            y1 = k + x1
            segments.append((x0, y0, x1, y1))
    return segments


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
    height, width = gt_flux.shape

    loss_fn = MultiScaleProjectionLoss()
    gt_t = torch.from_numpy(gt_flux).float().unsqueeze(0)
    gt_norm = loss_fn._normalize_image(gt_t)
    gt_scale = torch.nn.functional.adaptive_avg_pool2d(
        gt_norm.unsqueeze(1), (SCALE, SCALE)
    ).squeeze(1)

    proj = {}
    cdf = {}
    for d in DIRECTIONS:
        p = loss_fn._normalize_projection(loss_fn._projection(gt_scale, SCALE, d))[0].numpy()
        proj[d] = p
        cdf[d] = np.cumsum(p)

    fig = plt.figure(figsize=(16, 12), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.3, 1.0, 1.0])

    vmax = gt_flux.max()
    for i, d in enumerate(DIRECTIONS):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(gt_flux, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
        for x0, y0, x1, y1 in line_segments(d, height, width, N_LINES[d]):
            ax.plot([x0, x1], [y0, y1], color=COLORS[d], **LINE_STYLE[d])
        ax.set_title(TITLES[d], fontsize=13, color=TITLE_COLORS[d], fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0, width - 1); ax.set_ylim(height - 1, 0)
        ax.set_facecolor("black")

    for i, d in enumerate(DIRECTIONS):
        ax = fig.add_subplot(gs[1, i])
        p = proj[d]
        x = np.arange(len(p))
        ax.plot(x, p, color=COLORS[d], lw=1.8)
        ax.fill_between(x, p, 0, color=COLORS[d], alpha=0.25, lw=0)
        ax.set_title("intensity marginal\n(one number per line)", fontsize=10, color="white")
        ax.set_facecolor("black")
        ax.tick_params(labelsize=7)
        ax.set_ylim(bottom=0)

    for i, d in enumerate(DIRECTIONS):
        ax = fig.add_subplot(gs[2, i])
        c = cdf[d]
        x = np.arange(len(c))
        ax.plot(x, c, color=COLORS[d], lw=1.8)
        ax.fill_between(x, c, 0, color=COLORS[d], alpha=0.15, lw=0)
        ax.set_title("cumulative distribution (CDF)\ncompared to predicted CDF via smooth-L1", fontsize=9.5, color="white")
        ax.set_facecolor("black")
        ax.tick_params(labelsize=7)
        ax.set_ylim(0, 1.05)

    fig.suptitle(
        "How the projection loss reads one flux image (BA72, ground truth, scale=32x32 of 3)\n"
        "32 + 32 + 63 + 63 = 190 projection values per image, each normalized to unit mass\n"
        "→ cumulative sum (CDF, trailing 1.0 dropped) → compared to the predicted CDF via smooth-L1",
        fontsize=12.5, fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_lines_mechanism.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
