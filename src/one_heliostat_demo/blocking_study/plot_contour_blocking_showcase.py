"""Presentation figure for paired contour-loss evaluation on BA72."""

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
from artist.geometry import bitmap_coordinates_to_target_coordinates
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from blocking_utils import one_hot_mask
from brute_blocking import exact_blocking
from heliostat_context import load_neighbourhood_scenario
from paired_centroid_study import DATA, OUT, experiment

from artist_extensions.contour_loss import ContourExtractor

OUTPUT = OUT / "orientation_only"


def contour_points_enu(
    contour: np.ndarray, target: int, scenario, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return thresholded contour pixels and their receiver-plane ENU points."""
    rows, cols = np.where(contour > 0.4)
    pixels = np.column_stack((cols, rows)).astype(np.float32)
    points = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=torch.from_numpy(pixels),
        bitmap_resolution=contour.shape,
        solar_tower=scenario.solar_tower,
        target_area_indices=torch.full((len(pixels),), target, dtype=torch.long),
        device=device,
    )
    return pixels, points.numpy()


def symmetric_chamfer(
    prediction: np.ndarray, truth: np.ndarray, origin: np.ndarray
) -> tuple[float, float]:
    """Return symmetric mean-nearest contour distance in metres and mrad."""
    distances_m = np.linalg.norm(
        prediction[:, None, :3] - truth[None, :, :3], axis=2
    )
    pred_ray = prediction[:, :3] - origin
    truth_ray = truth[:, :3] - origin
    cross = np.linalg.norm(
        np.cross(pred_ray[:, None, :], truth_ray[None, :, :]), axis=2
    )
    dot = np.sum(pred_ray[:, None, :] * truth_ray[None, :, :], axis=2)
    distances_mrad = 1000 * np.arctan2(cross, dot)
    chamfer_m = 0.5 * (distances_m.min(1).mean() + distances_m.min(0).mean())
    chamfer_mrad = 0.5 * (
        distances_mrad.min(1).mean() + distances_mrad.min(0).mean()
    )
    return float(chamfer_m), float(chamfer_mrad)


def centroid_error(
    prediction_flux: np.ndarray,
    truth_flux: np.ndarray,
    target: int,
    scenario,
    origin: np.ndarray,
    device: torch.device,
) -> tuple[float, float]:
    """Return physical centroid displacement in metres and mrad."""
    pixels = get_center_of_mass(
        torch.from_numpy(np.stack((prediction_flux, truth_flux))).float()
    )
    points = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=pixels,
        bitmap_resolution=prediction_flux.shape,
        solar_tower=scenario.solar_tower,
        target_area_indices=torch.full((2,), target, dtype=torch.long),
        device=device,
    ).numpy()
    distance_m = float(np.linalg.norm(points[0, :3] - points[1, :3]))
    a = points[0, :3] - origin
    b = points[1, :3] - origin
    distance_mrad = float(
        1000 * np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))
    )
    return distance_m, distance_mrad


def main() -> None:
    """Create bar summary and matched contour overlays for one frozen fit."""
    torch.set_num_threads(1)
    device = torch.device("cpu")
    scenario = load_neighbourhood_scenario(
        experiment.HELIOSTAT,
        "real",
        device,
        surface_points_per_facet=experiment.SURFACE_POINTS,
    )
    scenario.set_number_of_rays(experiment.RAYS)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    row = hg.names.index(experiment.HELIOSTAT)
    checkpoint = torch.load(
        OUT / "blocked_contour_orientation/stage2_checkpoint.pt", weights_only=False
    )
    kin.translation_deviation_parameters.data.copy_(checkpoint["translation"])
    kin.rotation_deviation_parameters.data.copy_(checkpoint["rotation"])
    kin.actuators.optimizable_parameters.data.copy_(checkpoint["act_angle"])
    kin.actuators.non_optimizable_parameters.data.copy_(checkpoint["act_offset"])
    kin._base_position_deviation = checkpoint["base_pos"].clone()

    files = sorted((DATA / "paired/test").glob("*.npz"))
    samples = [np.load(path) for path in files]
    gt_flux = {
        condition: np.stack([sample[condition] for sample in samples])
        for condition in ("blocked", "unblocked")
    }
    predicted_flux = []
    mask = one_hot_mask(row, 1, hg.number_of_heliostats, device)
    for sample in samples:
        sun = torch.from_numpy(sample["sun"]).unsqueeze(0)
        motor = torch.from_numpy(sample["motor"]).unsqueeze(0)
        target = torch.tensor([int(sample["target"])])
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
        predicted_flux.append(flux[0].detach().numpy())
    predicted_flux = np.stack(predicted_flux)

    extractor = ContourExtractor(
        tau=0.58,
        eta=70.0,
        smoothing_rounds=2,
        gaussian_sigma=5.0,
        gaussian_kernel_size=21,
        edge_threshold=0.4,
    )
    with torch.no_grad():
        pred_contours = extractor(torch.from_numpy(predicted_flux).float()).numpy()
        gt_contours = {
            key: extractor(torch.from_numpy(value).float()).numpy()
            for key, value in gt_flux.items()
        }
    truth = torch.load(DATA / "truth_checkpoint.pt", weights_only=False)
    origin = (hg.positions[row, :3] + truth["base_pos"][row]).numpy()
    errors_m = {"blocked": [], "unblocked": []}
    errors_mrad = {"blocked": [], "unblocked": []}
    centroid_errors_m = {"blocked": [], "unblocked": []}
    centroid_errors_mrad = {"blocked": [], "unblocked": []}
    pixel_points = {"prediction": [], "blocked": [], "unblocked": []}
    for i, sample in enumerate(samples):
        target = int(sample["target"])
        pred_px, pred_enu = contour_points_enu(
            pred_contours[i], target, scenario, device
        )
        pixel_points["prediction"].append(pred_px)
        for condition in ("blocked", "unblocked"):
            gt_px, gt_enu = contour_points_enu(
                gt_contours[condition][i], target, scenario, device
            )
            pixel_points[condition].append(gt_px)
            distance_m, distance_mrad = symmetric_chamfer(pred_enu, gt_enu, origin)
            errors_m[condition].append(distance_m)
            errors_mrad[condition].append(distance_mrad)
            centroid_m, centroid_mrad = centroid_error(
                predicted_flux[i],
                gt_flux[condition][i],
                target,
                scenario,
                origin,
                device,
            )
            centroid_errors_m[condition].append(centroid_m)
            centroid_errors_mrad[condition].append(centroid_mrad)
    errors_m = {key: np.asarray(value) for key, value in errors_m.items()}
    errors_mrad = {key: np.asarray(value) for key, value in errors_mrad.items()}
    centroid_errors_m = {
        key: np.asarray(value) for key, value in centroid_errors_m.items()
    }
    centroid_errors_mrad = {
        key: np.asarray(value) for key, value in centroid_errors_mrad.items()
    }
    increase = errors_mrad["unblocked"] - errors_mrad["blocked"]
    candidates = np.where(increase > 0)[0]
    representative = int(
        candidates[
            np.argmin(np.abs(increase[candidates] - np.median(increase[candidates])))
        ]
    )
    highres = np.load(OUTPUT / "showcase_flux_100.npz")
    representative = int(highres["contour_index"])
    with torch.no_grad():
        display_pred_contour = extractor(
            torch.from_numpy(highres["contour_prediction"]).float().unsqueeze(0)
        )[0].numpy()
        display_gt_contours = {
            condition: extractor(
                torch.from_numpy(highres[f"contour_gt_{condition}"])
                .float()
                .unsqueeze(0)
            )[0].numpy()
            for condition in ("blocked", "unblocked")
        }
    display_pred_px, display_pred_enu = contour_points_enu(
        display_pred_contour, int(samples[representative]["target"]), scenario, device
    )
    display_gt_px = {}
    display_errors = {}
    display_centroid_errors = {}
    for condition in ("blocked", "unblocked"):
        px, enu = contour_points_enu(
            display_gt_contours[condition],
            int(samples[representative]["target"]),
            scenario,
            device,
        )
        display_gt_px[condition] = px
        display_errors[condition] = symmetric_chamfer(
            display_pred_enu, enu, origin
        )
        display_centroid_errors[condition] = centroid_error(
            highres["contour_prediction"],
            highres[f"contour_gt_{condition}"],
            int(samples[representative]["target"]),
            scenario,
            origin,
            device,
        )

    colors = {"blocked": "#d66b2c", "unblocked": "#2878a0"}
    fig = plt.figure(figsize=(15.5, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=(0.88, 1, 1))
    bar_ax = fig.add_subplot(grid[:, 0])
    axes = {
        ("expected", "blocked"): fig.add_subplot(grid[0, 1]),
        ("expected", "unblocked"): fig.add_subplot(grid[0, 2]),
        ("comparison", "blocked"): fig.add_subplot(grid[1, 1]),
        ("comparison", "unblocked"): fig.add_subplot(grid[1, 2]),
    }
    rng = np.random.default_rng(4)
    metric_values = {
        "Chamfer": (errors_mrad, errors_m, -0.18, 0.78, None),
        "Centroid": (
            centroid_errors_mrad,
            centroid_errors_m,
            0.18,
            0.38,
            "///",
        ),
    }
    for x, condition in enumerate(("blocked", "unblocked")):
        for _, (angular, physical, offset, alpha, hatch) in metric_values.items():
            values = angular[condition]
            xpos = x + offset
            jitter = rng.uniform(-0.045, 0.045, len(values))
            bar_ax.scatter(
                xpos + jitter,
                values,
                s=18,
                alpha=0.45,
                color=colors[condition],
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
            mean = values.mean()
            ci = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
            bar_ax.bar(
                xpos,
                mean,
                width=0.31,
                color=colors[condition],
                alpha=alpha,
                hatch=hatch,
                edgecolor=colors[condition],
            )
            bar_ax.errorbar(xpos, mean, yerr=ci, color="black", capsize=4, lw=1.1)
            bar_ax.text(
                xpos,
                mean + ci + 0.015,
                f"{mean:.3f}\n{physical[condition].mean():.3f} m",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    means = {key: value.mean() for key, value in errors_mrad.items()}
    bar_ax.set(
        xticks=(0, 1),
        xticklabels=("Blocking ON", "Blocking OFF"),
        ylabel="Physical image error [mrad]",
        title="Contour-trained model\n20 paired test positions",
    )
    bar_ax.grid(axis="y", alpha=0.2)
    bar_ax.text(
        0.5,
        -0.12,
        "Solid: Chamfer   •   Hatched: centroid error\n"
        "Labels: mean mrad / mean metres   •   Whiskers: 95% CI",
        transform=bar_ax.transAxes,
        ha="center",
        fontsize=9,
    )

    display_max = max(
        highres[key].max()
        for key in ("contour_prediction", "contour_gt_blocked", "contour_gt_unblocked")
    )
    for (kind, condition), ax in axes.items():
        background = highres[
            f"contour_gt_{condition}" if kind == "expected" else "contour_prediction"
        ]
        ax.imshow(
            background, origin="upper", cmap="inferno", vmin=0, vmax=display_max
        )
        gt_px = display_gt_px[condition]
        pred_px = display_pred_px
        if kind == "expected":
            ax.plot(gt_px[:, 0], gt_px[:, 1], ".", color="white", ms=2.8)
            title = (f"Expected contour — blocking {'ON' if condition == 'blocked' else 'OFF'}"
                     f"\nSample {representative:02d}: smallest gap among connected-contour examples")
        else:
            ax.plot(
                gt_px[:, 0],
                gt_px[:, 1],
                ".",
                color="white",
                ms=2.5,
                label="Expected contour",
            )
            ax.plot(
                pred_px[:, 0],
                pred_px[:, 1],
                ".",
                color="cyan",
                ms=2.5,
                label="Predicted contour",
            )
            title = (
                "Same predicted contour — blocking OFF\n"
                f"CHAMFER ERROR: {display_errors[condition][1]:.3f} mrad"
                f"  |  {display_errors[condition][0]:.3f} m\n"
                f"CENTROID ERROR: {display_centroid_errors[condition][1]:.3f} mrad"
                f"  |  {display_centroid_errors[condition][0]:.3f} m"
            )
        ax.set_facecolor("black")
        # ARTIST bitmap rows increase downwards: row zero has greatest height.
        height, width = background.shape
        ax.set(
            xlim=(-0.5, width - 0.5),
            ylim=(height - 0.5, -0.5),
            aspect="equal",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.5)
    axes[("comparison", "blocked")].legend(
        handles=[
            Line2D([], [], marker=".", color="white", ls="", label="Expected contour"),
            Line2D([], [], marker=".", color="cyan", ls="", label="Predicted contour"),
        ],
        loc="lower left",
        fontsize=8,
        framealpha=0.75,
    )
    fig.suptitle(
        "BA72: Comparison of contour loss behaviour when blocking is involved",
        fontsize=15,
        fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "contour_blocked_training_paired_test_showcase.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(
        f"Saved {path}\nrepresentative={representative}\n"
        f"blocked={means['blocked']:.6f} mrad, {errors_m['blocked'].mean():.6f} m\n"
        f"unblocked={means['unblocked']:.6f} mrad, "
        f"{errors_m['unblocked'].mean():.6f} m"
    )


if __name__ == "__main__":
    main()
