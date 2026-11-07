"""Explain projection loss using one BA72 ground-truth/prediction pair."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SRC)]

from artist.flux import get_center_of_mass
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from blocking_utils import one_hot_mask
from brute_blocking import exact_blocking
from heliostat_context import load_neighbourhood_scenario
from paired_centroid_study import DATA, OUT, experiment

from artist_extensions.projection_loss import MultiScaleProjectionLoss

SAMPLE_INDEX = 14
RUN = OUT / "blocked_projection_orientation"
OUTPUT = OUT / "projection_loss_explainer"

BLUE = "#2f6f9f"
ORANGE = "#e07a2d"
PURPLE = "#8e5ea2"
RED = "#c84b31"
INK = "#17202a"
GRAY = "#7b8794"


def restore(kinematic, checkpoint: dict) -> None:
    """Restore one complete kinematic checkpoint."""
    kinematic.translation_deviation_parameters.data.copy_(checkpoint["translation"])
    kinematic.rotation_deviation_parameters.data.copy_(checkpoint["rotation"])
    kinematic.actuators.optimizable_parameters.data.copy_(checkpoint["act_angle"])
    kinematic.actuators.non_optimizable_parameters.data.copy_(
        checkpoint["act_offset"]
    )
    kinematic._base_position_deviation = checkpoint["base_pos"].clone()


def render_prediction() -> tuple[np.ndarray, np.ndarray]:
    """Load one blocked GT image and render its matching fitted prediction."""
    torch.set_num_threads(1)
    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        experiment.HELIOSTAT,
        "real",
        device,
        surface_points_per_facet=experiment.SURFACE_POINTS,
    )
    scenario.set_number_of_rays(experiment.RAYS)
    group = scenario.heliostat_field.heliostat_groups[0]
    row = group.names.index(experiment.HELIOSTAT)
    mask = one_hot_mask(row, 1, group.number_of_heliostats, device)
    checkpoint = torch.load(RUN / "stage2_checkpoint.pt", weights_only=False)
    restore(group.kinematics, checkpoint)

    sample_path = sorted((DATA / "paired/test").glob("*.npz"))[SAMPLE_INDEX]
    sample = np.load(sample_path)
    ground_truth = sample["blocked"].astype(np.float32)
    sun = torch.from_numpy(sample["sun"]).unsqueeze(0)
    motor = torch.from_numpy(sample["motor"]).unsqueeze(0)
    target = torch.tensor([int(sample["target"])])

    group.activate_heliostats(active_heliostats_mask=mask, device=device)
    kinematic = group.kinematics
    kinematic.active_heliostat_positions = (
        kinematic.active_heliostat_positions
        + torch.cat(
            (
                kinematic._base_position_deviation[row : row + 1],
                torch.zeros(1, 1),
            ),
            dim=1,
        )
    )
    group.align_surfaces_with_motor_positions(motor, mask, device)
    tracer = HeliostatRayTracer(
        scenario=scenario,
        heliostat_group=group,
        blocking_active=False,
        world_size=1,
        rank=0,
        batch_size=1,
        random_seed=experiment.RAY_SEED,
    )
    with exact_blocking():
        predicted, _, _, _ = tracer.trace_rays(
            incident_ray_directions=sun,
            active_heliostats_mask=mask,
            target_area_indices=target,
            device=device,
        )
    return ground_truth, predicted[0].detach().cpu().numpy()


def normalized_images(
    ground_truth: np.ndarray, prediction: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return background-subtracted, peak-normalized image batches."""
    loss = MultiScaleProjectionLoss()
    ground_truth_tensor = torch.from_numpy(ground_truth).unsqueeze(0).float()
    prediction_tensor = torch.from_numpy(prediction).unsqueeze(0).float()
    return (
        loss._normalize_image(ground_truth_tensor),
        loss._normalize_image(prediction_tensor),
    )


def projection_data(
    ground_truth: torch.Tensor, prediction: torch.Tensor, scale: int = 32
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute normalized marginals and CDFs in all four directions."""
    loss = MultiScaleProjectionLoss(scales=(scale,), scale_weights=(1.0,))
    gt_scale = F.adaptive_avg_pool2d(ground_truth.unsqueeze(1), (scale, scale)).squeeze(1)
    pred_scale = F.adaptive_avg_pool2d(prediction.unsqueeze(1), (scale, scale)).squeeze(1)
    values = {}
    for direction in loss.directions:
        gt_projection = loss._normalize_projection(
            loss._projection(gt_scale, scale, direction)
        )[0]
        pred_projection = loss._normalize_projection(
            loss._projection(pred_scale, scale, direction)
        )[0]
        values[direction] = (
            gt_projection.numpy(),
            pred_projection.numpy(),
            gt_projection.cumsum(0).numpy(),
            pred_projection.cumsum(0).numpy(),
        )
    return values


def plot_pipeline(ground_truth: np.ndarray, prediction: np.ndarray) -> None:
    """Create one slide-ready overview of the complete loss pipeline."""
    gt, pred = normalized_images(ground_truth, prediction)
    data = projection_data(gt, pred)
    labels = {
        "e": "horizontal e",
        "u": "vertical u",
        "diag_pos": "diagonal e + u",
        "diag_neg": "diagonal e − u",
    }
    figure = plt.figure(figsize=(16, 8.6), constrained_layout=True)
    grid = figure.add_gridspec(3, 6, height_ratios=(1.25, 0.8, 0.8))

    vmax = max(float(gt.max()), float(pred.max()))
    for column, (image, title) in enumerate(
        ((gt[0], "Ground-truth flux"), (pred[0], "Ray-traced prediction"))
    ):
        axis = figure.add_subplot(grid[0, column * 2 : column * 2 + 2])
        axis.imshow(image, cmap="inferno", origin="upper", vmin=0, vmax=vmax)
        axis.set_title(title, fontweight="bold", fontsize=13)
        axis.set_xticks([])
        axis.set_yticks([])

    explanation = figure.add_subplot(grid[0, 4:6])
    explanation.axis("off")
    explanation.text(0.02, 0.90, "1. Normalize each image", fontsize=13, weight="bold")
    explanation.text(0.02, 0.72, "2. Downsample to 16², 32² and 64²", fontsize=13, weight="bold")
    explanation.text(0.02, 0.54, "3. Sum flux along four directions", fontsize=13, weight="bold")
    explanation.text(0.02, 0.36, "4. Convert each projection to a CDF", fontsize=13, weight="bold")
    explanation.text(0.02, 0.18, "5. Penalize the CDF differences", fontsize=13, weight="bold")
    explanation.text(0.02, 0.01, "CDFs preserve a correction signal even when spots overlap weakly.", fontsize=11, color=PURPLE)

    for column, direction in enumerate(("e", "u", "diag_pos", "diag_neg")):
        gt_projection, pred_projection, gt_cdf, pred_cdf = data[direction]
        bins = np.arange(len(gt_projection))
        axis = figure.add_subplot(grid[1, column])
        axis.plot(bins, gt_projection, color=BLUE, lw=2, label="GT")
        axis.plot(bins, pred_projection, color=ORANGE, lw=2, label="Prediction")
        axis.set_title(labels[direction], fontsize=11, weight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(alpha=0.2)
        cdf_axis = figure.add_subplot(grid[2, column])
        cdf_axis.plot(bins, gt_cdf, color=BLUE, lw=2)
        cdf_axis.plot(bins, pred_cdf, color=ORANGE, lw=2)
        cdf_axis.fill_between(bins, gt_cdf, pred_cdf, color=RED, alpha=0.22)
        cdf_axis.set_ylim(-0.02, 1.02)
        cdf_axis.set_xticks([])
        cdf_axis.set_yticks([0, 1])
        cdf_axis.grid(alpha=0.2)
        if column == 0:
            axis.set_ylabel("projection")
            cdf_axis.set_ylabel("CDF")
            axis.legend(frameon=False, fontsize=9)

    formula = figure.add_subplot(grid[1:, 4:6])
    formula.axis("off")
    formula.text(0.02, 0.85, "Per scale", fontsize=13, weight="bold")
    formula.text(0.02, 0.70, r"$L_s = 0.7\,L_{CDF} + 0.3\,L_{pixel}$", fontsize=16)
    formula.text(0.02, 0.50, "Across scales", fontsize=13, weight="bold")
    formula.text(0.02, 0.35, r"$L_{image}=0.5L_{16}+0.3L_{32}+0.2L_{64}$", fontsize=15)
    formula.text(0.02, 0.12, r"$L_{S2}=0.9L_{image}+0.1L_{forward\ aim}$", fontsize=15, color=PURPLE, weight="bold")

    figure.suptitle(
        f"How projection loss compares one real flux pair — BA72, test sample {SAMPLE_INDEX}",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    figure.savefig(OUTPUT / "projection_loss_real_pipeline.png", dpi=200, bbox_inches="tight")
    figure.savefig(OUTPUT / "projection_loss_real_pipeline.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_direction_details(ground_truth: np.ndarray, prediction: np.ndarray) -> None:
    """Create a detailed four-direction projection and CDF comparison."""
    gt, pred = normalized_images(ground_truth, prediction)
    data = projection_data(gt, pred)
    labels = {
        "e": "Horizontal (e)",
        "u": "Vertical (u)",
        "diag_pos": "Diagonal (e + u)",
        "diag_neg": "Diagonal (e − u)",
    }
    figure, axes = plt.subplots(2, 4, figsize=(15, 6.7), constrained_layout=True)
    for column, direction in enumerate(("e", "u", "diag_pos", "diag_neg")):
        gt_projection, pred_projection, gt_cdf, pred_cdf = data[direction]
        bins = np.arange(len(gt_projection))
        axes[0, column].plot(bins, gt_projection, color=BLUE, lw=2.3, label="GT")
        axes[0, column].plot(bins, pred_projection, color=ORANGE, lw=2.3, label="Prediction")
        axes[0, column].fill_between(bins, gt_projection, pred_projection, color=GRAY, alpha=0.15)
        axes[0, column].set_title(labels[direction], weight="bold")
        axes[0, column].set_xlabel("projection bin")
        axes[0, column].grid(alpha=0.2)
        axes[1, column].plot(bins, gt_cdf, color=BLUE, lw=2.3)
        axes[1, column].plot(bins, pred_cdf, color=ORANGE, lw=2.3)
        axes[1, column].fill_between(bins, gt_cdf, pred_cdf, color=RED, alpha=0.25)
        axes[1, column].set_ylim(-0.02, 1.02)
        axes[1, column].set_xlabel("projection bin")
        axes[1, column].grid(alpha=0.2)
        if column == 0:
            axes[0, column].set_ylabel("normalized flux mass")
            axes[1, column].set_ylabel("cumulative flux mass")
            axes[0, column].legend(frameon=False)
    figure.suptitle(
        "Four directional projections → cumulative distributions\n"
        "The shaded CDF differences form the projection component of the loss",
        fontsize=16,
        weight="bold",
    )
    figure.savefig(OUTPUT / "projection_loss_real_four_directions.png", dpi=200, bbox_inches="tight")
    figure.savefig(OUTPUT / "projection_loss_real_four_directions.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_results() -> None:
    """Compare the final BA72 centroid, contour, and projection runs."""
    runs = {
        "Centroid loss": OUT / "blocked_orientation/results.json",
        "Contour loss": OUT / "blocked_contour_orientation/results.json",
        "Projection loss": OUT / "blocked_projection_orientation/results.json",
    }
    colors = ["#2f6f9f", "#e07a2d", "#8e5ea2"]
    metrics = [
        ("direction_mrad", "Direction error [mrad]\n(excl. ray-traced flux)"),
        ("centroid_mrad", "Centroid error [mrad]\n(incl. ray-traced flux)"),
    ]
    values = {}
    for label, path in runs.items():
        result = json.load(open(path))
        values[label] = result["per_sample_test"]

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.5), constrained_layout=True)
    rng = np.random.default_rng(7)
    for axis, (metric, ylabel) in zip(axes, metrics):
        key = f"s2_{metric}"
        for index, (label, color) in enumerate(zip(runs, colors)):
            samples = np.asarray(values[label][key])
            jitter = rng.uniform(-0.08, 0.08, len(samples))
            axis.scatter(index + jitter, samples, color=color, alpha=0.48, s=22, zorder=3)
            median = float(np.median(samples))
            axis.bar(index, median, width=0.58, color=color, alpha=0.82)
            axis.text(index, median + 0.035, f"{median:.3f}", ha="center", weight="bold")
        axis.set_xticks(range(len(runs)), list(runs), rotation=12)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(
        "Latest BA72 results — blocked simulated dataset; blocking not used during training\n"
        "Bars show medians; dots show 20 held-out test positions",
        fontsize=15,
        weight="bold",
    )
    figure.savefig(OUTPUT / "projection_loss_latest_results.png", dpi=200, bbox_inches="tight")
    figure.savefig(OUTPUT / "projection_loss_latest_results.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Generate the projection-loss explanation and result figures."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ground_truth, prediction = render_prediction()
    plot_pipeline(ground_truth, prediction)
    plot_direction_details(ground_truth, prediction)
    plot_results()
    gt_centroid = get_center_of_mass(torch.from_numpy(ground_truth).unsqueeze(0))[0]
    pred_centroid = get_center_of_mass(torch.from_numpy(prediction).unsqueeze(0))[0]
    print(OUTPUT)
    print(f"sample={SAMPLE_INDEX}, centroid displacement={torch.norm(gt_centroid - pred_centroid):.3f} px")


if __name__ == "__main__":
    main()
