"""Plot representative AY37 real-data receiver-blocking flux registrations.

Samples are selected by the original upper-contour Chamfer distribution. Each
figure shows the measured and predicted focal images with both centroids, the
two upper contours on a flux background, and a color overlay after fitting a
2D rigid transform to the predicted contour.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from artist.flux import get_center_of_mass  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from evaluate_ay37_real_deflectometry_metrics import (  # noqa: E402
    BLOCKERS_PATH,
    CANDIDATES,
    OUT_DIR,
    SUNSHAPE_STD_MRAD,
    configure,
    render_candidate,
)
import config as cfg  # noqa: E402
from artist_extensions.contour_loss import ContourExtractor  # noqa: E402
from evaluate_ay37_five_metrics import contour_metrics  # noqa: E402
from plot_vertical_contour_registration import (  # noqa: E402
    contour_points,
    make_overlay,
    normalize,
    rigid_icp,
    transform_image,
)
from one_heliostat_demo.single_heliostat.train import (  # noqa: E402
    _concentrator_normal_from_motors,
    _intersect_directions_with_target,
)

LOG = logging.getLogger(__name__)
PRESENTATION_MODE = os.environ.get("PRESENTATION_MODE") == "1"
REGISTRATION_OUT_DIR = OUT_DIR / (
    "receiver_flux_registration_presentation"
    if PRESENTATION_MODE
    else "receiver_flux_registration"
)


def add_centroids(
    axis: plt.Axes,
    gt_centroid: np.ndarray,
    predicted_centroid: np.ndarray,
    predicted_hit: tuple[float, float] | None,
) -> None:
    """Draw both image centroids and the normal-implied target hit."""
    axis.scatter(
        gt_centroid[0],
        gt_centroid[1],
        marker="o",
        s=90,
        facecolors="none",
        edgecolors="#00e5ff",
        linewidths=2.0,
        label="GT centroid",
        zorder=5,
    )
    if predicted_hit is not None:
        axis.scatter(
            predicted_hit[0],
            predicted_hit[1],
            marker="*",
            s=150,
            color="#ff1744",
            edgecolors="white",
            linewidths=0.8,
            label="Predicted reflected-ray hit",
            zorder=6,
        )
    axis.scatter(
        predicted_centroid[0],
        predicted_centroid[1],
        marker="x",
        s=85,
        color="#76ff03",
        linewidths=2.2,
        label="Predicted centroid",
        zorder=5,
    )


def style_axis(axis: plt.Axes, shape: tuple[int, int]) -> None:
    """Use consistent bitmap coordinates on every panel."""
    height, width = shape
    axis.set_xlim(-0.5, width - 0.5)
    axis.set_ylim(height - 0.5, -0.5)
    axis.set_xlabel("e pixel")
    axis.set_ylabel("u pixel")


def plot_sample(
    quality: str,
    sample_index: int,
    raw_chamfer_mrad: float,
    gt_flux: np.ndarray,
    predicted_flux: np.ndarray,
    gt_centroid: np.ndarray,
    predicted_centroid: np.ndarray,
    centroid_separation_mrad: float,
    vector_mrad: float,
    heliostat_distance_m: float,
    predicted_hit: tuple[float, float] | None,
    gt_points: np.ndarray,
    predicted_points: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    aligned_prediction: np.ndarray,
) -> pathlib.Path:
    """Create the requested four-panel diagnostic for one real sample."""
    transformed_points = predicted_points @ rotation.T + translation
    angle_degrees = float(
        np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
    )
    chamfer_m = raw_chamfer_mrad * heliostat_distance_m / 1000.0
    centroid_separation_m = (
        centroid_separation_mrad * heliostat_distance_m / 1000.0
    )
    vector_m = vector_mrad * heliostat_distance_m / 1000.0

    figure, axes = plt.subplots(1, 4, figsize=(18, 5.8))
    gt_axis, predicted_axis, contour_axis, overlay_axis = axes

    gt_axis.imshow(normalize(gt_flux), cmap="inferno", vmin=0.0, vmax=1.0)
    predicted_axis.imshow(
        normalize(predicted_flux), cmap="inferno", vmin=0.0, vmax=1.0
    )
    if PRESENTATION_MODE:
        gt_axis.set_title("GT focal image")
        predicted_axis.set_title("Predicted focal image")
    else:
        add_centroids(gt_axis, gt_centroid, predicted_centroid, predicted_hit)
        add_centroids(predicted_axis, gt_centroid, predicted_centroid, predicted_hit)
        gt_axis.set_title("GT focal image + centroids")
        predicted_axis.set_title("Predicted focal image + centroids")
        gt_axis.legend(loc="upper right", fontsize=8, framealpha=0.82)

    flux_background = np.maximum(normalize(gt_flux), normalize(predicted_flux))
    contour_axis.imshow(flux_background, cmap="gray", vmin=0.0, vmax=1.0)
    contour_axis.scatter(
        gt_points[:, 0],
        gt_points[:, 1],
        s=8,
        color="#00b0f0",
        label="GT upper contour",
        zorder=4,
    )
    contour_axis.scatter(
        predicted_points[:, 0],
        predicted_points[:, 1],
        s=8,
        color="#ff9800",
        label="Predicted upper contour",
        zorder=4,
    )
    contour_axis.set_title(
        "Flux with extracted upper contours"
        if PRESENTATION_MODE
        else (
            "Flux with extracted upper contours\n"
            f"Chamfer = {raw_chamfer_mrad:.3f} mrad"
        )
    )
    contour_axis.legend(loc="upper right", fontsize=8, framealpha=0.82)

    overlay_axis.imshow(make_overlay(gt_flux, aligned_prediction))
    overlay_axis.scatter(
        transformed_points[:, 0],
        transformed_points[:, 1],
        s=3,
        color="white",
        alpha=0.25,
    )
    overlay_axis.set_title(
        "Flux overlay after contour registration\n"
        f"rotation = {angle_degrees:+.2f}°; "
        f"shift = ({translation[0]:+.2f}, {translation[1]:+.2f}) px"
    )
    overlay_axis.legend(
        handles=[
            Line2D([0], [0], color="magenta", lw=5, label="GT flux"),
            Line2D(
                [0],
                [0],
                color="cyan",
                lw=5,
                label="Registered prediction",
            ),
            Line2D([0], [0], color="white", lw=5, label="Overlap"),
        ],
        loc="upper right",
        fontsize=8,
        framealpha=0.82,
    )

    for axis in axes:
        style_axis(axis, gt_flux.shape)
    if PRESENTATION_MODE:
        figure.suptitle("Contour-based loss", fontsize=16, fontweight="bold")
        figure.subplots_adjust(
            left=0.045, right=0.99, bottom=0.08, top=0.82, wspace=0.26
        )
    else:
        figure.suptitle(
            "AY37 real test set — deflectometry — blocking on receiver — "
            f"{quality.upper()} sample {sample_index}\n"
            f"bbox-calibrated sun σ = {SUNSHAPE_STD_MRAD:.3f} mrad",
            fontsize=15,
            fontweight="bold",
        )
        figure.text(
            0.5,
            0.025,
            f"Chamfer loss: {raw_chamfer_mrad:.3f} mrad / {chamfer_m:.3f} m   |   "
            "Centroid separation loss: "
            f"{centroid_separation_mrad:.3f} mrad / {centroid_separation_m:.3f} m   |   "
            f"Vector loss: {vector_mrad:.3f} mrad / {vector_m:.3f} m",
            ha="center",
            fontsize=11.5,
            fontweight="bold",
        )
        figure.subplots_adjust(
            left=0.045, right=0.99, bottom=0.15, top=0.78, wspace=0.26
        )
    output_path = REGISTRATION_OUT_DIR / f"{quality}_sample_{sample_index:02d}.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def main() -> None:
    """Render the receiver arm and plot representative Chamfer samples."""
    configure()
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    REGISTRATION_OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    blocker_names = json.loads(BLOCKERS_PATH.read_text())["blockers"]
    receiver_candidate = next(
        candidate for candidate in CANDIDATES if candidate[0] == "blocking_on_receiver"
    )
    (
        scenario,
        heliostat_group,
        heliostat_distance_m,
        test_data,
        measured_flux,
        gt_centroids_enu,
        predicted_flux,
        predicted_centroids_enu,
        target_mask,
        base_position,
    ) = render_candidate(
        receiver_candidate[2],
        receiver_candidate[3],
        blocker_names,
        device,
    )
    if measured_flux.shape[-2:] != predicted_flux.shape[-2:]:
        measured_flux = F.interpolate(
            measured_flux.unsqueeze(1),
            size=predicted_flux.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    with torch.no_grad():
        gt_centroids_px = get_center_of_mass(measured_flux, device=device).cpu().numpy()
        predicted_centroids_px = get_center_of_mass(
            predicted_flux, device=device
        ).cpu().numpy()
    centroid_separations_mrad = (
        torch.linalg.norm(
            predicted_centroids_enu[:, :3] - gt_centroids_enu[:, :3],
            dim=-1,
        )
        / heliostat_distance_m
        * 1000.0
    ).cpu().numpy()
    _, _, incident_rays, motors, active_mask, _ = test_data
    kinematics = heliostat_group.kinematics
    with torch.no_grad():
        heliostat_group.activate_heliostats(
            active_heliostats_mask=active_mask,
            device=device,
        )
        repeated_base_position = base_position.repeat_interleave(active_mask, dim=0)
        position_padding = torch.zeros(
            repeated_base_position.shape[0], 1, device=device
        )
        kinematics.active_heliostat_positions = (
            kinematics.active_heliostat_positions
            + torch.cat([repeated_base_position, position_padding], dim=1)
        )
        ray_origins = kinematics.active_heliostat_positions[:, :3]
        predicted_normals = _concentrator_normal_from_motors(
            kinematics, motors, device
        )
        incoming_directions = F.normalize(incident_rays[:, :3].to(device), dim=-1)
        reflected_directions = F.normalize(
            incoming_directions
            - 2
            * (incoming_directions * predicted_normals).sum(-1, keepdim=True)
            * predicted_normals,
            dim=-1,
        )
        measured_directions = F.normalize(
            gt_centroids_enu[:, :3].to(device) - ray_origins,
            dim=-1,
        )
        reflected_64 = reflected_directions.double()
        measured_64 = measured_directions.double()
        vector_errors_mrad = (
            torch.atan2(
                torch.linalg.cross(reflected_64, measured_64, dim=-1).norm(dim=-1),
                (reflected_64 * measured_64).sum(dim=-1),
            )
            * 1000.0
        ).cpu().numpy()
        predicted_hits = _intersect_directions_with_target(
            ray_origins,
            reflected_directions,
            scenario,
            target_mask,
            predicted_flux.shape[-2],
            predicted_flux.shape[-1],
            device,
        )
    extractor = ContourExtractor(
        tau=cfg.CONTOUR_TAU,
        eta=cfg.CONTOUR_ETA,
        smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
        gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA,
        gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
        band_sigma=cfg.CONTOUR_BAND_SIGMA,
    ).to(device)
    with torch.no_grad():
        gt_contours = extractor(measured_flux.float()).cpu().numpy()
        predicted_contours = extractor(predicted_flux.float()).cpu().numpy()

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

    measured_np = measured_flux.cpu().numpy()
    predicted_np = predicted_flux.cpu().numpy()
    threshold = float(cfg.CONTOUR_TAU)
    records = {}
    for quality, sample_index in selections.items():
        gt_points = contour_points(gt_contours[sample_index], threshold)
        predicted_points = contour_points(
            predicted_contours[sample_index], threshold
        )
        rotation, translation, aligned_chamfer_pixels = rigid_icp(
            predicted_points,
            gt_points,
        )
        aligned_prediction = transform_image(
            predicted_np[sample_index],
            rotation,
            translation,
        )
        output_path = plot_sample(
            quality,
            sample_index,
            float(chamfer_values[sample_index]),
            measured_np[sample_index],
            predicted_np[sample_index],
            gt_centroids_px[sample_index],
            predicted_centroids_px[sample_index],
            float(centroid_separations_mrad[sample_index]),
            float(vector_errors_mrad[sample_index]),
            heliostat_distance_m,
            predicted_hits[sample_index],
            gt_points,
            predicted_points,
            rotation,
            translation,
            aligned_prediction,
        )
        records[quality] = {
            "sample_index": sample_index,
            "raw_chamfer_mrad": float(chamfer_values[sample_index]),
            "aligned_chamfer_pixels": aligned_chamfer_pixels,
            "centroid_separation_mrad": float(
                centroid_separations_mrad[sample_index]
            ),
            "centroid_separation_m": float(
                centroid_separations_mrad[sample_index]
                * heliostat_distance_m
                / 1000.0
            ),
            "vector_mrad": float(vector_errors_mrad[sample_index]),
            "vector_m": float(
                vector_errors_mrad[sample_index] * heliostat_distance_m / 1000.0
            ),
            "raw_chamfer_m": float(
                chamfer_values[sample_index] * heliostat_distance_m / 1000.0
            ),
            "predicted_reflected_ray_hit_pixels_xy": (
                list(predicted_hits[sample_index])
                if predicted_hits[sample_index] is not None
                else None
            ),
            "rotation_degrees": float(
                np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
            ),
            "translation_pixels_xy": translation.tolist(),
            "plot": str(output_path),
        }
        LOG.info("%s: %s", quality, records[quality])

    (REGISTRATION_OUT_DIR / "registration_results.json").write_text(
        json.dumps(records, indent=2)
    )


if __name__ == "__main__":
    main()
