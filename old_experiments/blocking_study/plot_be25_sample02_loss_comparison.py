"""Presentation figure: BE25 test sample #2, centroid loss vs contour loss.

Both arms are trained on the same BE25 blocked observations with blocking
omitted from the prediction model; this renders their frozen Stage-2
checkpoints against the true unblocked ground truth for one held-out test
sun position where the two loss functions disagree most informatively.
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
from paired_centroid_study_be25 import DATA, OUT, experiment

SAMPLE_INDEX = 2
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
    receiver = scenario.solar_tower.target_name_to_index[experiment.BLOCKER_TARGET]

    truth = torch.load(DATA / "truth_checkpoint.pt", weights_only=False)
    checkpoints = {
        "centroid": torch.load(
            OUT / "blocked_orientation/stage2_checkpoint.pt", weights_only=False
        ),
        "contour": torch.load(
            OUT / "blocked_contour_orientation/stage2_checkpoint.pt",
            weights_only=False,
        ),
    }

    sample = sorted((DATA / "paired/test").glob("*.npz"))[SAMPLE_INDEX]
    data = np.load(sample)
    sun = torch.from_numpy(data["sun"]).unsqueeze(0)
    motor = torch.from_numpy(data["motor"]).unsqueeze(0)
    target = torch.tensor([int(data["target"])])
    aim = scenario.solar_tower.get_centers_of_target_areas(target, device=device)

    surfaces = aimed_neighbour_surfaces(
        hg, scenario, sun[0], int(target.item()), device, target_index_override=receiver
    )
    horizontal = blocker_rotation_facing_direction(
        aim[0, :3] - hg.positions[row, :3], 1.0
    )
    for neighbour_row, name in enumerate(hg.names):
        if neighbour_row != row and name not in experiment.BLOCKERS:
            surfaces[neighbour_row] = manually_rotated_surfaces(hg, neighbour_row, horizontal)

    def render(checkpoint: dict, blocking: bool) -> np.ndarray:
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
        if blocking:
            tracer.blocking_active = True
            tracer.blocking_heliostat_surfaces_active = surfaces
        with exact_blocking():
            flux, _, _, _ = tracer.trace_rays(
                incident_ray_directions=sun,
                active_heliostats_mask=mask,
                target_area_indices=target,
                device=device,
            )
        return flux[0].detach().numpy()

    gt_unblocked = render(truth, blocking=False)
    pred = {name: render(ck, blocking=False) for name, ck in checkpoints.items()}

    origin = (hg.positions[row, :3] + truth["base_pos"][row]).numpy()

    def centroid_enu(flux: np.ndarray) -> np.ndarray:
        px = get_center_of_mass(torch.from_numpy(flux).unsqueeze(0))
        return bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=px,
            bitmap_resolution=flux.shape,
            solar_tower=scenario.solar_tower,
            target_area_indices=target,
            device=device,
        )[0].numpy()

    gt_enu = centroid_enu(gt_unblocked)
    pred_enu = {name: centroid_enu(flux) for name, flux in pred.items()}

    def angular_error_mrad(a_enu: np.ndarray, b_enu: np.ndarray) -> float:
        a = a_enu[:3] - origin
        b = b_enu[:3] - origin
        return float(1000 * np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))

    errors_mrad = {
        name: angular_error_mrad(pred_enu[name], gt_enu) for name in pred
    }
    errors_m = {
        name: float(np.linalg.norm(pred_enu[name][:3] - gt_enu[:3])) for name in pred
    }

    vmax = max(gt_unblocked.max(), pred["centroid"].max(), pred["contour"].max())
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 10.2), constrained_layout=True)

    def pixel(flux: np.ndarray, enu: np.ndarray) -> np.ndarray:
        # Recover the pixel location matching an ENU point via its own centroid
        # (each panel's marker uses that panel's own flux centroid-of-mass).
        return get_center_of_mass(torch.from_numpy(flux).unsqueeze(0))[0].numpy()

    gt_px = pixel(gt_unblocked, gt_enu)
    axes[0, 0].imshow(gt_unblocked, origin="lower", cmap="inferno", vmin=0, vmax=vmax)
    axes[0, 0].plot(*gt_px, "o", mfc="none", mec="white", ms=11, mew=1.9)
    axes[0, 0].set_title("True unblocked flux\n(white circle = true centroid)", fontsize=11)

    pred_px = {}
    for ax, name, label in zip(axes[0, 1:], ("centroid", "contour"), ("Centroid loss", "Contour loss")):
        flux = pred[name]
        pred_px[name] = pixel(flux, pred_enu[name])
        ax.imshow(flux, origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        ax.plot(*gt_px, "o", mfc="none", mec="white", ms=11, mew=1.9, label="True centroid")
        ax.plot(*pred_px[name], "+", color="cyan", ms=15, mew=2.4, label="Predicted centroid")
        ax.set_title(
            f"{label} model — prediction\n"
            f"ERROR: {errors_mrad[name]:.3f} mrad  |  {errors_m[name]:.3f} m",
            fontsize=11,
        )

    for ax in axes[0]:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")

    axes[0, 2].legend(
        handles=[
            Line2D([], [], marker="o", mfc="none", mec="white", ls="", label="True centroid"),
            Line2D([], [], marker="+", color="cyan", ls="", markersize=10, label="Predicted centroid"),
        ],
        loc="lower left",
        fontsize=8.5,
        framealpha=0.75,
    )

    # Zoomed row: the full-frame spot is ~250 px across for a sub-mrad offset,
    # so the true-vs-predicted gap is invisible at full scale. Crop tightly
    # around the true centroid (same window for all three panels) to make it
    # legible.
    half = 22
    cx, cy = gt_px
    x0, x1 = int(cx - half), int(cx + half)
    y0, y1 = int(cy - half), int(cy + half)
    axes[1, 0].imshow(gt_unblocked, origin="lower", cmap="inferno", vmin=0, vmax=vmax)
    axes[1, 0].plot(*gt_px, "o", mfc="none", mec="white", ms=16, mew=2.2)
    axes[1, 0].set_title("Zoom: true centroid", fontsize=10.5)
    for ax, name, label in zip(axes[1, 1:], ("centroid", "contour"), ("Centroid loss", "Contour loss")):
        ax.imshow(pred[name], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        ax.plot(*gt_px, "o", mfc="none", mec="white", ms=16, mew=2.2)
        ax.plot(*pred_px[name], "+", color="cyan", ms=20, mew=2.8)
        offset_px = float(np.linalg.norm(np.array(pred_px[name]) - np.array(gt_px)))
        ax.set_title(f"Zoom: {label} ({offset_px:.1f} px offset)", fontsize=10.5)
    for ax in axes[1]:
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")
        for spine in ax.spines.values():
            spine.set_color("#888888")
    fig.suptitle(
        f"BE25, test sample #{SAMPLE_INDEX}: both models trained with blocking present "
        "but unmodeled, evaluated against true unblocked flux",
        fontsize=13.5,
        fontweight="bold",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"be25_sample{SAMPLE_INDEX:02d}_loss_comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Saved {path}")
    for name in pred:
        print(f"{name}: {errors_mrad[name]:.4f} mrad, {errors_m[name]:.4f} m")


if __name__ == "__main__":
    main()
