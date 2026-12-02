"""Presentation figure: how the upper-contour loss works (mechanism, not a result).

Three panels on one clean unblocked BE25 test sample:
  1. Centroid loss: collapse the whole flux image to one point.
  2. Contour loss: keep the shape of the upper (unblocked-side) rim instead.
  3. What the loss actually measures: nearest-point distance between the
     predicted and true upper contours.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SRC)]

from artist.flux import get_center_of_mass
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from blocking_utils import one_hot_mask
from brute_blocking import exact_blocking
from heliostat_context import load_neighbourhood_scenario
from paired_centroid_study_be25 import DATA, OUT, experiment

from artist_extensions.contour_loss import ContourExtractor

SAMPLE_INDEX = 5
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
    # Nominal-orientation checkpoint: Stage-1 values for everything (translation,
    # actuator offset, base position -- already converged, not part of Stage 2),
    # but rotation/actuator-angle (the 6 orientation-only params Stage 2 actually
    # trains) zeroed out to their pre-calibration nominal state. The Stage-1 or
    # Stage-2 converged prediction is now so close to truth that the two contours
    # and the matched nearest-point lines below are illegible; this represents
    # "before any orientation fitting" instead, for a legible illustration.
    contour_checkpoint = torch.load(
        OUT / "stage1/stage1_checkpoint.pt", weights_only=False
    )
    contour_checkpoint = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in contour_checkpoint.items()
    }
    # Only scale "rotation" -- a genuine small mount-tilt deviation (~mrad).
    # act_angle is NOT a small deviation: it packs the actuator's actual
    # installation geometry (~1.5 rad constants) together with the small
    # trainable initial-angle offset, so scaling the whole block wrecks the
    # geometry and sends the beam off-target entirely (empty contour). Leave
    # it at its Stage-1 (near-truth) value.
    contour_checkpoint["rotation"][row] *= 0.0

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
    pred_flux = render(contour_checkpoint)

    extractor = ContourExtractor(
        tau=0.58, eta=70.0, smoothing_rounds=2, gaussian_sigma=5.0,
        gaussian_kernel_size=21, edge_threshold=0.4,
    )
    with torch.no_grad():
        gt_contour = extractor(torch.from_numpy(gt_flux).float().unsqueeze(0))[0].numpy()
        pred_contour = extractor(torch.from_numpy(pred_flux).float().unsqueeze(0))[0].numpy()

    def contour_pixels(c: np.ndarray) -> np.ndarray:
        rows, cols = np.where(c > 0.4)
        return np.column_stack((cols, rows)).astype(np.float32)

    gt_px = contour_pixels(gt_contour)
    pred_px = contour_pixels(pred_contour)
    gt_centroid_px = get_center_of_mass(torch.from_numpy(gt_flux).unsqueeze(0))[0].numpy()

    # Simplified illustration: the midpoint ALONG each contour curve ("contour
    # center") standing in for the whole curve, with an arrow showing the loss
    # pulling the predicted one toward the true one. The plain mean of an arc's
    # pixels lands inside its concavity, off the curve itself -- using the
    # actual contour point nearest the horizontal median keeps the marker on
    # the curve, at its visual center (near the apex for a roughly symmetric
    # arc).
    def contour_center(px: np.ndarray) -> np.ndarray:
        median_x = np.median(px[:, 0])
        return px[np.argmin(np.abs(px[:, 0] - median_x))]

    gt_contour_center = contour_center(gt_px)
    pred_contour_center = contour_center(pred_px)

    vmax = max(gt_flux.max(), pred_flux.max())
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), constrained_layout=True)

    # ARTIST bitmap row 0 = physical TOP; origin="upper" + reversed ylim keeps
    # that correct on screen (matches plot_contour_blocking_showcase.py).
    # Using origin="lower" here would silently flip the "upper" contour to
    # the bottom of the displayed spot.
    axes[0].imshow(gt_flux, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
    axes[0].plot(*gt_centroid_px, "o", mfc="none", mec="white", ms=13, mew=2.2)
    axes[0].set_title("Centroid loss\ncollapse the whole spot to one point", fontsize=11.5)

    axes[1].imshow(gt_flux, origin="upper", cmap="inferno", vmin=0, vmax=vmax)
    axes[1].plot(gt_px[:, 0], gt_px[:, 1], ".", color="white", ms=3.2)
    axes[1].set_title(
        "Contour loss\nkeep the upper rim instead\n(blocking removes flux from below, not above)",
        fontsize=11.5,
    )

    axes[2].imshow(np.zeros_like(gt_flux), origin="upper", cmap="gray", vmin=0, vmax=1)
    # Full contours shown lightly, for context, so it still reads as "shapes"
    # not just two floating points.
    axes[2].plot(gt_px[:, 0], gt_px[:, 1], ".", color="white", ms=2.2, alpha=0.35)
    axes[2].plot(pred_px[:, 0], pred_px[:, 1], ".", color="cyan", ms=2.2, alpha=0.35)
    axes[2].annotate(
        "", xy=gt_contour_center, xytext=pred_contour_center,
        arrowprops=dict(arrowstyle="-|>", color="#f9b233", lw=2.8, mutation_scale=22),
        zorder=4,
    )
    axes[2].plot(*gt_contour_center, "o", mfc="none", mec="white", ms=16, mew=2.6, zorder=5, label="True contour center")
    axes[2].plot(*pred_contour_center, "o", mfc="none", mec="cyan", ms=16, mew=2.6, zorder=5, label="Predicted contour center\n(before contour-loss training)")
    all_px = np.concatenate([gt_px, pred_px])
    margin = 8
    zx0, zx1 = all_px[:, 0].min() - margin, all_px[:, 0].max() + margin
    zy0, zy1 = all_px[:, 1].min() - margin, all_px[:, 1].max() + margin
    axes[2].set_title(
        "The loss itself\ntraining pulls the contour center\ntoward the true contour center",
        fontsize=11.5,
    )
    axes[2].legend(
        handles=[
            Line2D([], [], marker="o", mfc="none", mec="white", ls="", label="True contour center"),
            Line2D([], [], marker="o", mfc="none", mec="cyan", ls="", label="Predicted contour center\n(before contour-loss training)"),
        ],
        loc="lower left", fontsize=8, framealpha=0.75,
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")
    height, width = gt_flux.shape
    for ax in axes[:2]:
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
    axes[2].set_xlim(zx0, zx1)
    axes[2].set_ylim(zy1, zy0)

    fig.suptitle(
        "How the contour loss works (BE25, clean unblocked example)",
        fontsize=14.5, fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "contour_loss_mechanism.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
