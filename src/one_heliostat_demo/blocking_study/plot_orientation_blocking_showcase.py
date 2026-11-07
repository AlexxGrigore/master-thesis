"""Plot paired blocked/unblocked evaluation of one frozen BA72 calibration."""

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
from blocking_utils import (
    aimed_neighbour_surfaces,
    blocker_rotation_facing_direction,
    manually_rotated_surfaces,
    one_hot_mask,
)
from brute_blocking import exact_blocking
from heliostat_context import load_neighbourhood_scenario
from paired_centroid_study import DATA, OUT, experiment

OUTPUT = OUT / "orientation_only"


def main() -> None:
    """Render matching-condition test errors and one fully annotated example."""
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
        OUT / "blocked_orientation/stage2_checkpoint.pt", weights_only=False
    )
    kin.translation_deviation_parameters.data.copy_(checkpoint["translation"])
    kin.rotation_deviation_parameters.data.copy_(checkpoint["rotation"])
    kin.actuators.optimizable_parameters.data.copy_(checkpoint["act_angle"])
    kin.actuators.non_optimizable_parameters.data.copy_(checkpoint["act_offset"])
    kin._base_position_deviation = checkpoint["base_pos"].clone()

    files = sorted((DATA / "paired/test").glob("*.npz"))
    samples = [np.load(path) for path in files]
    sun = torch.from_numpy(np.stack([sample["sun"] for sample in samples]))
    motor = torch.from_numpy(np.stack([sample["motor"] for sample in samples]))
    target = torch.tensor([int(sample["target"]) for sample in samples])
    gt = {
        condition: np.stack([sample[condition] for sample in samples])
        for condition in ("blocked", "unblocked")
    }
    gt_centroid = {
        condition: np.stack(
            [sample[f"{condition}_centroid"] for sample in samples]
        )
        for condition in ("blocked", "unblocked")
    }

    predicted_flux = {"blocked": [], "unblocked": []}
    predicted_centroid = {"blocked": [], "unblocked": []}
    receiver = scenario.solar_tower.target_name_to_index[experiment.BLOCKER_TARGET]
    mask = one_hot_mask(row, 1, hg.number_of_heliostats, device)
    for i in range(len(samples)):
        aim = scenario.solar_tower.get_centers_of_target_areas(
            target[i : i + 1], device=device
        )
        surfaces = aimed_neighbour_surfaces(
            hg,
            scenario,
            sun[i],
            int(target[i]),
            device,
            target_index_override=receiver,
        )
        horizontal = blocker_rotation_facing_direction(
            aim[0, :3] - hg.positions[row, :3], 1.0
        )
        for neighbour_row, name in enumerate(hg.names):
            if neighbour_row != row and name not in experiment.BLOCKERS:
                surfaces[neighbour_row] = manually_rotated_surfaces(
                    hg, neighbour_row, horizontal
                )
        for condition in ("unblocked", "blocked"):
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                (kin._base_position_deviation[row : row + 1], torch.zeros(1, 1)),
                dim=1,
            )
            hg.align_surfaces_with_motor_positions(
                motor_positions=motor[i : i + 1],
                active_heliostats_mask=mask,
                device=device,
            )
            tracer = HeliostatRayTracer(
                scenario=scenario,
                heliostat_group=hg,
                blocking_active=False,
                world_size=1,
                rank=0,
                batch_size=1,
                random_seed=experiment.RAY_SEED,
            )
            if condition == "blocked":
                tracer.blocking_active = True
                tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux, _, _, _ = tracer.trace_rays(
                    incident_ray_directions=sun[i : i + 1],
                    active_heliostats_mask=mask,
                    target_area_indices=target[i : i + 1],
                    device=device,
                )
            bitmap = flux[0].detach()
            centroid = bitmap_coordinates_to_target_coordinates(
                bitmap_coordinates=get_center_of_mass(bitmap.unsqueeze(0)),
                bitmap_resolution=tracer.bitmap_resolution,
                solar_tower=scenario.solar_tower,
                target_area_indices=target[i : i + 1],
                device=device,
            )[0]
            predicted_flux[condition].append(bitmap.numpy())
            predicted_centroid[condition].append(centroid.numpy())
    predicted_flux = {key: np.stack(value) for key, value in predicted_flux.items()}
    predicted_centroid = {
        key: np.stack(value) for key, value in predicted_centroid.items()
    }

    truth = torch.load(DATA / "truth_checkpoint.pt", weights_only=False)
    origin = (hg.positions[row, :3] + truth["base_pos"][row]).numpy()
    errors_m = {}
    errors_mrad = {}
    for condition in ("blocked", "unblocked"):
        # Main evaluation follows the calibration model used during fitting:
        # prediction always omits blocking; only the paired test GT changes.
        delta = predicted_centroid["unblocked"][:, :3] - gt_centroid[condition][:, :3]
        errors_m[condition] = np.linalg.norm(delta, axis=1)
        a = predicted_centroid["unblocked"][:, :3] - origin
        b = gt_centroid[condition][:, :3] - origin
        errors_mrad[condition] = 1000 * np.arctan2(
            np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)
        )

    increase = errors_mrad["unblocked"] - errors_mrad["blocked"]
    candidates = np.where(increase > 0)[0]
    representative = candidates[
        np.argmin(np.abs(increase[candidates] - np.median(increase[candidates])))
    ]
    highres = np.load(OUTPUT / "showcase_flux_100.npz")
    representative = int(highres["centroid_index"])
    gt = {key: value.copy() for key, value in gt.items()}
    predicted_flux = {key: value.copy() for key, value in predicted_flux.items()}
    gt["blocked"][representative] = highres["centroid_gt_blocked"]
    gt["unblocked"][representative] = highres["centroid_gt_unblocked"]
    predicted_flux["unblocked"][representative] = highres["centroid_prediction"]
    display_errors_m = {}
    display_errors_mrad = {}
    display_pred_pixel = get_center_of_mass(
        torch.from_numpy(predicted_flux["unblocked"][representative : representative + 1])
    )[0]
    display_pred_enu = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=display_pred_pixel.unsqueeze(0),
        bitmap_resolution=predicted_flux["unblocked"][representative].shape,
        solar_tower=scenario.solar_tower,
        target_area_indices=target[representative : representative + 1],
        device=device,
    )[0].numpy()
    for condition in ("blocked", "unblocked"):
        display_gt_pixel = get_center_of_mass(
            torch.from_numpy(gt[condition][representative : representative + 1])
        )[0]
        display_gt_enu = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=display_gt_pixel.unsqueeze(0),
            bitmap_resolution=gt[condition][representative].shape,
            solar_tower=scenario.solar_tower,
            target_area_indices=target[representative : representative + 1],
            device=device,
        )[0].numpy()
        display_errors_m[condition] = float(
            np.linalg.norm(display_pred_enu[:3] - display_gt_enu[:3])
        )
        a = display_pred_enu[:3] - origin
        b = display_gt_enu[:3] - origin
        display_errors_mrad[condition] = float(
            1000 * np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))
        )

    colors = {"blocked": "#d66b2c", "unblocked": "#2878a0"}
    fig = plt.figure(figsize=(15.5, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=(0.88, 1, 1))
    bar_ax = fig.add_subplot(grid[:, 0])
    image_axes = {
        ("ground truth", "blocked"): fig.add_subplot(grid[0, 1]),
        ("ground truth", "unblocked"): fig.add_subplot(grid[0, 2]),
        ("prediction", "blocked"): fig.add_subplot(grid[1, 1]),
        ("prediction", "unblocked"): fig.add_subplot(grid[1, 2]),
    }

    rng = np.random.default_rng(4)
    conditions = ("blocked", "unblocked")
    for x, condition in enumerate(conditions):
        jitter = rng.uniform(-0.09, 0.09, len(samples))
        bar_ax.scatter(
            x + jitter,
            errors_mrad[condition],
            s=24,
            alpha=0.5,
            color=colors[condition],
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        mean = errors_mrad[condition].mean()
        sem95 = 1.96 * errors_mrad[condition].std(ddof=1) / np.sqrt(len(samples))
        bar_ax.bar(x, mean, width=0.58, color=colors[condition], alpha=0.78)
        bar_ax.errorbar(x, mean, yerr=sem95, color="black", capsize=5, lw=1.3)
        bar_ax.text(
            x,
            mean + sem95 + 0.025,
            f"{mean:.3f} mrad\n{errors_m[condition].mean():.3f} m",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    blocked_mean = errors_mrad["blocked"].mean()
    unblocked_mean = errors_mrad["unblocked"].mean()
    bar_ax.annotate(
        f"Δ = {unblocked_mean - blocked_mean:+.3f} mrad",
        xy=(1, unblocked_mean),
        xytext=(0, unblocked_mean + 0.18),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.4),
    )
    bar_ax.set(
        xticks=(0, 1),
        xticklabels=("Blocking ON", "Blocking OFF"),
        ylabel="Centroid aiming error [mrad]",
        title="Calibration-model accuracy\n20 paired test positions",
    )
    bar_ax.grid(axis="y", alpha=0.2)
    bar_ax.text(
        0.5,
        -0.12,
        "Prediction omits blocking in both bars\n"
        "Bars: mean   •   Whiskers: 95% CI   •   Dots: test samples",
        transform=bar_ax.transAxes,
        ha="center",
        fontsize=9,
    )

    vmax = max(
        gt["blocked"][representative].max(),
        gt["unblocked"][representative].max(),
        predicted_flux["blocked"][representative].max(),
        predicted_flux["unblocked"][representative].max(),
    )
    for (kind, condition), ax in image_axes.items():
        image = (
            gt[condition][representative]
            if kind == "ground truth"
            else predicted_flux["unblocked"][representative]
        )
        ax.imshow(image, origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        gt_pixel = get_center_of_mass(
            torch.from_numpy(gt[condition][representative : representative + 1])
        )[0].numpy()
        pred_pixel = get_center_of_mass(
            torch.from_numpy(
                predicted_flux["unblocked"][representative : representative + 1]
            )
        )[0].numpy()
        ax.plot(*gt_pixel, "o", mfc="none", mec="white", ms=10, mew=1.8)
        if kind == "prediction":
            ax.plot(*pred_pixel, "+", color="cyan", ms=13, mew=2.2)
            subtitle = (
                f"CENTROID ERROR: {display_errors_mrad[condition]:.3f} mrad"
                f"  |  {display_errors_m[condition]:.3f} m"
            )
        else:
            subtitle = "white circle = expected centroid"
        if kind == "ground truth":
            panel_heading = "Expected flux"
        else:
            panel_heading = "Same calibration prediction"
        ax.set_title(
            f"{panel_heading} — "
            f"{'blocking ' + ('ON' if condition == 'blocked' else 'OFF') if kind == 'ground truth' else 'blocking OFF'}"
            f"\n{subtitle}",
            fontsize=10.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    image_axes[("prediction", "blocked")].legend(
        handles=[
            Line2D([], [], marker="o", mfc="none", mec="white", ls="", label="Expected centroid"),
            Line2D([], [], marker="+", color="cyan", ls="", markersize=10, label="Predicted centroid"),
        ],
        loc="lower left",
        fontsize=8,
        framealpha=0.75,
    )
    fig.suptitle(
        "BA72: Comparison of centroid loss behaviour when blocking is involved",
        fontsize=15,
        fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "blocked_training_paired_test_showcase.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(
        f"Saved {path}\nrepresentative={representative}\n"
        f"blocked={blocked_mean:.6f} mrad, {errors_m['blocked'].mean():.6f} m\n"
        f"unblocked={unblocked_mean:.6f} mrad, {errors_m['unblocked'].mean():.6f} m"
    )


if __name__ == "__main__":
    main()
