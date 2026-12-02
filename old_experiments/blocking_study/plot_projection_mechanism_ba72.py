"""Presentation figure: how the projection loss works (mechanism, not a result).

One BA72 test sample, unblocked ground truth vs. the Stage-1 (pre-Stage-2)
prediction: flux images -> four directional intensity projections (e, u, two
diagonals) -> cumulative distributions -> smooth-L1 gap between the two CDFs,
which is literally what MultiScaleProjectionLoss optimizes. Uses the loss
module's own internal methods directly, so the illustration can't drift from
the real implementation.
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
from paired_centroid_study import DATA, OUT, SCENARIO, experiment

from artist_extensions.projection_loss import MultiScaleProjectionLoss

SAMPLE_INDEX = 5
SCALE = 32
OUTPUT = OUT / "orientation_only"


def restore(kin, checkpoint: dict) -> None:
    kin.translation_deviation_parameters.data.copy_(checkpoint["translation"])
    kin.rotation_deviation_parameters.data.copy_(checkpoint["rotation"])
    kin.actuators.optimizable_parameters.data.copy_(checkpoint["act_angle"])
    kin.actuators.non_optimizable_parameters.data.copy_(checkpoint["act_offset"])
    kin._base_position_deviation = checkpoint["base_pos"].clone()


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
    gt_t = torch.from_numpy(gt_flux).float().unsqueeze(0)
    pred_t = torch.from_numpy(pred_flux).float().unsqueeze(0)

    gt_norm = loss_fn._normalize_image(gt_t)
    pred_norm = loss_fn._normalize_image(pred_t)
    gt_scale = torch.nn.functional.adaptive_avg_pool2d(gt_norm.unsqueeze(1), (SCALE, SCALE)).squeeze(1)
    pred_scale = torch.nn.functional.adaptive_avg_pool2d(pred_norm.unsqueeze(1), (SCALE, SCALE)).squeeze(1)

    directions = ["e", "u", "diag_pos", "diag_neg"]
    direction_titles = {
        "e": "horizontal (e)",
        "u": "vertical (u)",
        "diag_pos": "diagonal +",
        "diag_neg": "diagonal -",
    }

    proj = {}
    cdf = {}
    gap = {}
    for d in directions:
        gt_p = loss_fn._normalize_projection(loss_fn._projection(gt_scale, SCALE, d))[0].numpy()
        pr_p = loss_fn._normalize_projection(loss_fn._projection(pred_scale, SCALE, d))[0].numpy()
        proj[d] = (gt_p, pr_p)
        gt_c = np.cumsum(gt_p)
        pr_c = np.cumsum(pr_p)
        cdf[d] = (gt_c, pr_c)
        gap[d] = float(np.abs(gt_c[:-1] - pr_c[:-1]).mean())

    fig = plt.figure(figsize=(16, 12), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.3, 1.0, 1.0])

    ax_gt = fig.add_subplot(gs[0, :2])
    ax_pred = fig.add_subplot(gs[0, 2:])
    vmax = max(gt_flux.max(), pred_flux.max())
    ax_gt.imshow(gt_flux, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
    ax_gt.set_title("Ground-truth flux", fontsize=12.5)
    ax_pred.imshow(pred_flux, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
    ax_pred.set_title("Predicted flux\n(pre-Stage-2, illustrative)", fontsize=12.5)
    for ax in (ax_gt, ax_pred):
        ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")

    colors = {"gt": "white", "pred": "#f9b233"}
    for i, d in enumerate(directions):
        ax = fig.add_subplot(gs[1, i])
        gt_p, pr_p = proj[d]
        x = np.arange(len(gt_p))
        ax.plot(x, gt_p, color=colors["gt"], lw=1.8, label="ground truth")
        ax.plot(x, pr_p, color=colors["pred"], lw=1.8, label="predicted")
        ax.fill_between(x, gt_p, pr_p, color="#888888", alpha=0.3, lw=0)
        ax.set_title(f"{direction_titles[d]}\nintensity marginal", fontsize=10.5)
        ax.set_facecolor("black")
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.75)

    for i, d in enumerate(directions):
        ax = fig.add_subplot(gs[2, i])
        gt_c, pr_c = cdf[d]
        x = np.arange(len(gt_c))
        ax.plot(x, gt_c, color=colors["gt"], lw=1.8, label="ground truth CDF")
        ax.plot(x, pr_c, color=colors["pred"], lw=1.8, label="predicted CDF")
        ax.fill_between(x, gt_c, pr_c, color="#f9b233", alpha=0.35, lw=0)
        ax.set_title(f"cumulative ({direction_titles[d]})\nmean gap: {gap[d]:.4f}", fontsize=10.5)
        ax.set_facecolor("black")
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7, loc="upper left", framealpha=0.75)

    fig.suptitle(
        "How the projection loss works (BA72, one test sun position, scale=32x32 of 3)\n"
        "flux image -> 4 directional marginals -> cumulative distributions -> smooth-L1 gap (shaded) = the loss",
        fontsize=13.5, fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "projection_loss_mechanism.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"Saved {path}")
    print("per-direction mean |CDF gap|:", {d: round(gap[d], 4) for d in directions})


if __name__ == "__main__":
    main()
