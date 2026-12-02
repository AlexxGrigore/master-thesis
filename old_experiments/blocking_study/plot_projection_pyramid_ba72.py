"""Presentation figure: the full 3-scale projection pyramid, one flux image.

One BA72 ground-truth flux image (same sample as the other mechanism figures)
pooled down to the three pyramid resolutions the loss actually uses (16x16,
32x32, 64x64). The 16x16 branch is broken out into all four directions with
the true integration lines drawn on top, so the mechanism is fully legible at
the coarsest, most interpretable scale. The 32x32 and 64x64 branches are only
annotated with their projection counts - same mechanism, just denser.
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
from plot_projection_lines_ba72 import COLORS, TITLE_COLORS, line_segments, restore

from artist_extensions.projection_loss import MultiScaleProjectionLoss

SAMPLE_INDEX = 5
SCALES = (16, 32, 64)
DETAIL_SCALE = 16
OUTPUT = OUT / "orientation_only"

DIRECTIONS = ["e", "u", "diag_pos", "diag_neg"]
DIR_TITLES = {
    "e": "e (horizontal marginal)",
    "u": "u (vertical marginal)",
    "diag_pos": "diag+ (↗)",
    "diag_neg": "diag- (↘)",
}


def counts(scale: int) -> tuple[int, int, int, int]:
    row_col = scale
    diag = 2 * scale - 1
    return row_col, row_col, diag, diag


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
    pooled = {
        s: torch.nn.functional.adaptive_avg_pool2d(gt_norm.unsqueeze(1), (s, s))
        .squeeze(1)[0]
        .numpy()
        for s in SCALES
    }

    fig = plt.figure(figsize=(16, 13))
    gs_top = fig.add_gridspec(1, 12, left=0.05, right=0.95, top=0.90, bottom=0.60, wspace=0.15)
    gs_mid = fig.add_gridspec(1, 12, left=0.05, right=0.95, top=0.53, bottom=0.32, wspace=0.15)
    gs_bot = fig.add_gridspec(1, 12, left=0.05, right=0.95, top=0.185, bottom=0.02, wspace=0.15)

    ax_full = fig.add_subplot(gs_top[0, 3:9])
    vmax = gt_flux.max()
    ax_full.imshow(gt_flux, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
    ax_full.set_title(
        f"Ground-truth flux, full resolution ({gt_flux.shape[0]}x{gt_flux.shape[1]})",
        fontsize=13,
    )
    ax_full.set_xticks([]); ax_full.set_yticks([])
    ax_full.set_facecolor("black")

    spans = [(0, 4), (4, 8), (8, 12)]
    for (c0, c1), s in zip(spans, SCALES):
        ax = fig.add_subplot(gs_mid[0, c0:c1])
        ax.imshow(pooled[s], origin="upper", cmap="inferno", vmin=0, vmax=pooled[s].max(), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("black")
        rc, _, diag, _ = counts(s)
        total = 2 * rc + 2 * diag
        ax.set_title(f"pooled to {s}x{s}", fontsize=12.5)
        if s == DETAIL_SCALE:
            caption = f"{rc} + {rc} + {diag} + {diag} = {total} projections\n(broken out below)"
        else:
            caption = f"{rc} + {rc} + {diag} + {diag} = {total} projections"
        ax.text(
            0.5, -0.08, caption, transform=ax.transAxes, ha="center", va="top",
            fontsize=10.5, color="black",
        )

    detail = pooled[DETAIL_SCALE]
    h, w = detail.shape
    for i, d in enumerate(DIRECTIONS):
        ax = fig.add_subplot(gs_bot[0, 3 * i : 3 * i + 3])
        ax.imshow(detail, origin="upper", cmap="inferno", vmin=0, vmax=detail.max(), interpolation="nearest")
        n_lines = h if d in ("e", "u") else 2 * h - 1
        for x0, y0, x1, y1 in line_segments(d, h, w, n_lines):
            ax.plot([x0, x1], [y0, y1], color=COLORS[d], lw=1.1, alpha=0.75)
        ax.set_title(f"{DIR_TITLES[d]}\n{n_lines} lines", fontsize=13, color=TITLE_COLORS[d], fontweight="bold")
        ax.set_xlim(-0.5, w - 0.5); ax.set_ylim(h - 0.5, -0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("black")

    fig.text(
        0.5, 0.245,
        f"the {DETAIL_SCALE}x{DETAIL_SCALE} branch, one panel per direction",
        ha="center", fontsize=12.5, fontweight="bold",
    )
    fig.text(
        0.5, 0.965,
        "The projection-loss pyramid: one flux image, three resolutions (BA72, ground truth)\n"
        "each scale sums intensity along lines in 4 directions - coarser scales have fewer, longer lines",
        ha="center", fontsize=14, fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_pyramid_mechanism.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
