"""Visualize representative contour registrations for vertical blocking.

The script selects the lowest-Chamfer, median-Chamfer, and highest-Chamfer
samples from the AY37 synthetic test split. It then estimates a 2D rigid
transform (rotation plus translation) that minimizes symmetric Chamfer distance
between the predicted and ground-truth upper contours and applies the same
transform to the predicted focal image.
"""

from __future__ import annotations

import json
import logging
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.ndimage import affine_transform  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from artist.util import get_device, set_logger_config  # noqa: E402

from evaluate_ay37_five_metrics import (  # noqa: E402
    CANDIDATES,
    OUT_DIR,
    contour_metrics,
    render_candidate,
)
import config as cfg  # noqa: E402
from artist_extensions.contour_loss import ContourExtractor  # noqa: E402

LOG = logging.getLogger(__name__)
REGISTRATION_OUT_DIR = OUT_DIR / "vertical_contour_registration"


def normalize(image: np.ndarray) -> np.ndarray:
    """Normalize an image to [0, 1]."""
    image = image.astype(np.float64, copy=False)
    minimum = np.nanmin(image)
    maximum = np.nanmax(image)
    return (image - minimum) / max(maximum - minimum, 1e-12)


def contour_points(contour: np.ndarray, threshold: float) -> np.ndarray:
    """Return a contour's active pixels as (x, y) points."""
    rows, columns = np.nonzero(contour > threshold)
    return np.column_stack([columns, rows]).astype(np.float64)


def symmetric_chamfer(first: np.ndarray, second: np.ndarray) -> float:
    """Compute symmetric mean nearest-neighbour distance in pixels."""
    first_to_second = cKDTree(second).query(first)[0].mean()
    second_to_first = cKDTree(first).query(second)[0].mean()
    return float(0.5 * (first_to_second + second_to_first))


def fit_rigid_transform(
    source: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the least-squares rigid transform from source to target points."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    left, _, right = np.linalg.svd(covariance)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0:
        right[-1] *= -1
        rotation = right.T @ left.T
    translation = target_center - rotation @ source_center
    return rotation, translation


def rigid_icp(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    iterations: int = 60,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Register two contours with multi-start symmetric point-to-point ICP."""
    best_rotation = np.eye(2)
    best_translation = np.zeros(2)
    best_distance = symmetric_chamfer(predicted, ground_truth)

    for angle_degrees in np.linspace(-45.0, 45.0, 19):
        angle = np.deg2rad(angle_degrees)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        translation = ground_truth.mean(axis=0) - rotation @ predicted.mean(axis=0)

        for _ in range(iterations):
            transformed = predicted @ rotation.T + translation
            predicted_match = cKDTree(ground_truth).query(transformed)[1]
            ground_truth_match = cKDTree(transformed).query(ground_truth)[1]
            source_pairs = np.vstack([predicted, predicted[ground_truth_match]])
            target_pairs = np.vstack(
                [ground_truth[predicted_match], ground_truth]
            )
            new_rotation, new_translation = fit_rigid_transform(
                source_pairs, target_pairs
            )
            change = np.linalg.norm(new_rotation - rotation) + np.linalg.norm(
                new_translation - translation
            )
            rotation, translation = new_rotation, new_translation
            if change < 1e-7:
                break

        transformed = predicted @ rotation.T + translation
        distance = symmetric_chamfer(transformed, ground_truth)
        if distance < best_distance:
            best_rotation = rotation
            best_translation = translation
            best_distance = distance

    return best_rotation, best_translation, best_distance


def transform_image(
    image: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply an (x, y) rigid transform to an image using inverse sampling."""
    swap_xy = np.array([[0.0, 1.0], [1.0, 0.0]])
    inverse_xy = rotation.T
    offset_xy = -inverse_xy @ translation
    inverse_yx = swap_xy @ inverse_xy @ swap_xy
    offset_yx = swap_xy @ offset_xy
    return affine_transform(
        image,
        inverse_yx,
        offset=offset_yx,
        output_shape=image.shape,
        order=1,
        mode="constant",
        cval=0.0,
    )


def make_overlay(ground_truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Encode GT as magenta and registered prediction as cyan."""
    gt = normalize(ground_truth)
    pred = normalize(prediction)
    return np.stack(
        [gt, pred, np.clip(gt + pred, 0.0, 1.0)],
        axis=-1,
    )


def style_image_axis(axis: plt.Axes, image_shape: tuple[int, int]) -> None:
    """Apply consistent image-coordinate limits and labels."""
    height, width = image_shape
    axis.set_xlim(-0.5, width - 0.5)
    axis.set_ylim(height - 0.5, -0.5)
    axis.set_xlabel("e pixel")
    axis.set_ylabel("u pixel")


def plot_sample(
    quality: str,
    sample_index: int,
    raw_chamfer_mrad: float,
    aligned_mrad: float,
    ground_truth_flux: np.ndarray,
    predicted_flux: np.ndarray,
    ground_truth_points: np.ndarray,
    predicted_points: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    aligned_prediction: np.ndarray,
) -> pathlib.Path:
    """Create the requested two-level diagnostic figure for one sample."""
    transformed_points = predicted_points @ rotation.T + translation
    angle_degrees = float(np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0])))
    figure = plt.figure(figsize=(16, 9), constrained_layout=True)
    grid = figure.add_gridspec(2, 6)
    gt_axis = figure.add_subplot(grid[0, :3])
    pred_axis = figure.add_subplot(grid[0, 3:])
    raw_axis = figure.add_subplot(grid[1, :2])
    aligned_axis = figure.add_subplot(grid[1, 2:4])
    overlay_axis = figure.add_subplot(grid[1, 4:])

    gt_image = gt_axis.imshow(
        normalize(ground_truth_flux), cmap="inferno", vmin=0.0, vmax=1.0
    )
    pred_axis.imshow(normalize(predicted_flux), cmap="inferno", vmin=0.0, vmax=1.0)
    gt_axis.set_title("Ground-truth focal image (normalized)")
    pred_axis.set_title("Predicted focal image (normalized)")
    figure.colorbar(
        gt_image,
        ax=[gt_axis, pred_axis],
        location="right",
        shrink=0.82,
        label="Normalized intensity",
    )

    raw_axis.scatter(
        ground_truth_points[:, 0],
        ground_truth_points[:, 1],
        s=10,
        color="#0072b2",
        label="GT contour",
    )
    raw_axis.scatter(
        predicted_points[:, 0],
        predicted_points[:, 1],
        s=10,
        color="#e69f00",
        label="Predicted contour",
    )
    raw_axis.set_title(
        f"Contours before alignment\nChamfer = {raw_chamfer_mrad:.3f} mrad"
    )
    raw_axis.legend(loc="upper right", fontsize=8)

    aligned_axis.scatter(
        ground_truth_points[:, 0],
        ground_truth_points[:, 1],
        s=10,
        color="#0072b2",
        label="GT contour",
    )
    aligned_axis.scatter(
        transformed_points[:, 0],
        transformed_points[:, 1],
        s=10,
        color="#d55e00",
        label="Registered prediction",
    )
    aligned_axis.set_title(
        "Contours after rigid alignment\n"
        f"Chamfer = {aligned_mrad:.3f} mrad; rotation = {angle_degrees:+.2f}°; "
        f"shift = ({translation[0]:+.2f}, {translation[1]:+.2f}) px"
    )
    aligned_axis.legend(loc="upper right", fontsize=8)

    overlay_axis.imshow(make_overlay(ground_truth_flux, aligned_prediction))
    overlay_axis.set_title("Flux overlay after contour alignment")
    overlay_axis.legend(
        handles=[
            Line2D([0], [0], color="magenta", lw=5, label="GT flux"),
            Line2D([0], [0], color="cyan", lw=5, label="Registered prediction"),
            Line2D([0], [0], color="white", lw=5, label="Overlap"),
        ],
        loc="upper right",
        fontsize=8,
        framealpha=0.8,
    )

    for axis in (gt_axis, pred_axis, raw_axis, aligned_axis, overlay_axis):
        style_image_axis(axis, ground_truth_flux.shape)

    figure.suptitle(
        "AY37 synthetic test set — blocking on vertical — "
        f"{quality.upper()} sample "
        f"(test index {sample_index})",
        fontsize=16,
        fontweight="bold",
    )
    output_path = REGISTRATION_OUT_DIR / f"{quality}_sample_{sample_index:02d}.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def main() -> None:
    """Render, select, register, and plot three representative samples."""
    cfg.DATA_MODE = "synthetic"
    cfg.USE_FIXED_SPLIT = True
    cfg.SWAP_VAL_TEST = True
    cfg.SURFACE_POINTS_PER_FACET = 25
    cfg.DISPLAY_RAYS = 50
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    device = get_device()
    REGISTRATION_OUT_DIR.mkdir(parents=True, exist_ok=True)

    candidate = CANDIDATES[-1]
    checkpoint = candidate[2]
    (
        scenario,
        _,
        heliostat_distance_m,
        _,
        measured_flux,
        _,
        predicted_flux,
        _,
        target_mask,
        _,
    ) = render_candidate(checkpoint, "vertical", device)
    if measured_flux.shape[-2:] != predicted_flux.shape[-2:]:
        measured_flux = F.interpolate(
            measured_flux.unsqueeze(1),
            size=predicted_flux.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    extractor = ContourExtractor(
        tau=cfg.CONTOUR_TAU,
        eta=cfg.CONTOUR_ETA,
        smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
        gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA,
        gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
        band_sigma=cfg.CONTOUR_BAND_SIGMA,
    ).to(device)
    with torch.no_grad():
        predicted_contours = extractor(predicted_flux.float()).cpu().numpy()
        gt_contours = extractor(measured_flux.float()).cpu().numpy()

    chamfer_values, _, _ = contour_metrics(
        predicted_flux,
        measured_flux,
        target_mask,
        scenario,
        heliostat_distance_m,
        device,
    )
    finite_indices = np.flatnonzero(np.isfinite(chamfer_values))
    sorted_indices = finite_indices[np.argsort(chamfer_values[finite_indices])]
    median_value = float(np.nanmedian(chamfer_values))
    selections = {
        "good": int(sorted_indices[0]),
        "medium": int(
            finite_indices[
                np.argmin(np.abs(chamfer_values[finite_indices] - median_value))
            ]
        ),
        "bad": int(sorted_indices[-1]),
    }

    records = {}
    threshold = float(cfg.CONTOUR_TAU)
    measured_np = measured_flux.cpu().numpy()
    predicted_np = predicted_flux.cpu().numpy()
    for quality, sample_index in selections.items():
        gt_points = contour_points(gt_contours[sample_index], threshold)
        pred_points = contour_points(predicted_contours[sample_index], threshold)
        rotation, translation, aligned_chamfer_px = rigid_icp(
            pred_points, gt_points
        )
        transformed_points = pred_points @ rotation.T + translation
        # Use the actual render dimensions for pixel-to-target conversion.
        bitmap_resolution = torch.tensor(
            [predicted_np.shape[-1], predicted_np.shape[-2]],
            dtype=torch.long,
            device=device,
        )
        from evaluate_ay37_five_metrics import map_pixels_to_target

        transformed_enu = map_pixels_to_target(
            torch.as_tensor(transformed_points, dtype=torch.float32, device=device),
            bitmap_resolution,
            scenario,
            target_mask[sample_index : sample_index + 1],
            device,
        )
        gt_enu = map_pixels_to_target(
            torch.as_tensor(gt_points, dtype=torch.float32, device=device),
            bitmap_resolution,
            scenario,
            target_mask[sample_index : sample_index + 1],
            device,
        )
        distances = torch.cdist(transformed_enu.double(), gt_enu.double())
        aligned_mrad = float(
            0.5
            * (
                distances.min(dim=1).values.mean()
                + distances.min(dim=0).values.mean()
            ).item()
            / heliostat_distance_m
            * 1000.0
        )
        aligned_prediction = transform_image(
            predicted_np[sample_index], rotation, translation
        )
        output_path = plot_sample(
            quality,
            sample_index,
            float(chamfer_values[sample_index]),
            aligned_mrad,
            measured_np[sample_index],
            predicted_np[sample_index],
            gt_points,
            pred_points,
            rotation,
            translation,
            aligned_prediction,
        )
        angle_degrees = float(
            np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
        )
        records[quality] = {
            "sample_index": sample_index,
            "raw_chamfer_mrad": float(chamfer_values[sample_index]),
            "aligned_chamfer_mrad": aligned_mrad,
            "aligned_chamfer_pixels": aligned_chamfer_px,
            "rotation_degrees": angle_degrees,
            "translation_pixels_xy": translation.tolist(),
            "plot": str(output_path),
        }
        LOG.info("%s: %s", quality, records[quality])

    (REGISTRATION_OUT_DIR / "registration_results.json").write_text(
        json.dumps(records, indent=2)
    )


if __name__ == "__main__":
    main()
