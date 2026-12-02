"""Visual comparison of how four image losses respond to blocked flux.

The input fluxes are cached physical ray-tracing sweeps for BA72's real
deflectometry surface.  For each blocked observation, the script compares the
observation with the unblocked reference at the correct pose, then searches for
the integer translation of that reference preferred by each loss.  Restricting
the prediction to translations makes the loss-induced pull visible without
mixing in kinematic parameter coupling.

This is a diagnostic, not a Stage-2 training run.
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections.abc import Callable

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
_ROOT = _HERE.parents[2]
for _path in (str(_SRC), str(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from artist.scenario.scenario import Scenario  # noqa: E402
from artist_extensions.contour_loss import (  # noqa: E402
    ContourExtractor,
    WortbergContourLoss,
    build_contour_ground_truth,
)
from artist_extensions.projection_loss import MultiScaleProjectionLoss  # noqa: E402

HELIOSTAT_ID = "BA72"
POSES = ("sunrise", "noon")
CACHE_DIR = _ROOT / "new_outputs" / HELIOSTAT_ID / "loss_blocking_sensitivity"
OUT_DIR = _ROOT / "new_outputs" / HELIOSTAT_ID / "visual_loss_blocking_response"
SCENARIO_PATH = _ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID / "scenario.h5"

LOSS_NAMES = ("centroid", "pixel", "contour", "projection")
LOSS_LABELS = {
    "centroid": "Centroid",
    "pixel": "Pixel",
    "contour": "Contour",
    "projection": "Projection",
}


def _normalize_for_display(image: torch.Tensor) -> np.ndarray:
    """Return a peak-normalized NumPy image."""
    array = image.detach().cpu().numpy().astype(np.float64)
    return array / max(float(array.max()), 1e-12)


def _centroid_px(images: torch.Tensor) -> torch.Tensor:
    """Return intensity centroids as ``[batch, e, u]`` bitmap coordinates."""
    if images.ndim == 2:
        images = images.unsqueeze(0)
    images = images.clamp_min(0.0)
    height, width = images.shape[-2:]
    e = torch.arange(width, device=images.device, dtype=images.dtype)
    u = torch.arange(height, device=images.device, dtype=images.dtype)
    mass = images.sum(dim=(-2, -1)).clamp_min(1e-12)
    centroid_e = (images.sum(dim=-2) * e).sum(dim=-1) / mass
    centroid_u = (images.sum(dim=-1) * u).sum(dim=-1) / mass
    return torch.stack((centroid_e, centroid_u), dim=-1)


def _shift_image(image: torch.Tensor, de: int, du: int) -> torch.Tensor:
    """Translate a 2D image without wraparound; positive axes move right/down."""
    height, width = image.shape
    result = torch.zeros_like(image)
    source_e0 = max(0, -de)
    source_e1 = min(width, width - de)
    source_u0 = max(0, -du)
    source_u1 = min(height, height - du)
    if source_e1 <= source_e0 or source_u1 <= source_u0:
        return result
    dest_e0 = source_e0 + de
    dest_e1 = source_e1 + de
    dest_u0 = source_u0 + du
    dest_u1 = source_u1 + du
    result[dest_u0:dest_u1, dest_e0:dest_e1] = image[
        source_u0:source_u1, source_e0:source_e1
    ]
    return result


def _shift_batch(image: torch.Tensor, shifts: list[tuple[int, int]]) -> torch.Tensor:
    """Create a batch of integer-translated copies."""
    return torch.stack([_shift_image(image, de, du) for de, du in shifts])


class LossEvaluator:
    """Evaluate the four losses with their current Stage-2 definitions."""

    def __init__(self, scenario: Scenario, target_index: int) -> None:
        self.scenario = scenario
        self.target_index = target_index
        self.bitmap_resolution = torch.tensor([256, 256])
        self.extractor = ContourExtractor(
            tau=0.58,
            eta=70.0,
            smoothing_rounds=2,
            gaussian_sigma=5.0,
            gaussian_kernel_size=21,
            edge_threshold=0.4,
        )
        self.contour = WortbergContourLoss(
            self.extractor,
            weight_coarse=1e-4,
            weight_gravity=0.3,
            dice_mode="squared",
        )
        self.projection = MultiScaleProjectionLoss(
            scales=(16, 32, 64),
            scale_weights=(0.5, 0.3, 0.2),
            projection_weight=0.7,
            projection_delta=0.02,
            pixel_delta=0.02,
        )

    def prepare(self, target: torch.Tensor) -> dict[str, torch.Tensor | object]:
        """Precompute target quantities shared by all translated predictions."""
        contour_gt = build_contour_ground_truth(
            target.unsqueeze(0),
            self.extractor,
            self.bitmap_resolution,
            self.scenario.solar_tower,
            torch.tensor([self.target_index]),
            torch.device("cpu"),
        )
        return {
            "image": target,
            "centroid": _centroid_px(target)[0],
            "contour": contour_gt,
        }

    def evaluate(
        self,
        name: str,
        predictions: torch.Tensor,
        prepared: dict[str, torch.Tensor | object],
    ) -> torch.Tensor:
        """Return one loss value per prediction."""
        target = prepared["image"]
        if not isinstance(target, torch.Tensor):
            raise TypeError("Prepared target image must be a tensor")
        batch = predictions.shape[0]
        if name == "centroid":
            target_centroid = prepared["centroid"]
            if not isinstance(target_centroid, torch.Tensor):
                raise TypeError("Prepared centroid must be a tensor")
            return ((_centroid_px(predictions) - target_centroid) ** 2).sum(dim=-1)
        if name == "pixel":
            pred_shape = predictions / predictions.sum(
                dim=(-2, -1), keepdim=True
            ).clamp_min(1e-12)
            target_shape = target / target.sum().clamp_min(1e-12)
            return ((pred_shape - target_shape) ** 2).sum(dim=(-2, -1))
        if name == "projection":
            return self.projection(predictions, target.unsqueeze(0).expand_as(predictions))
        if name == "contour":
            contour_gt = prepared["contour"]
            target_indices = torch.full((batch,), self.target_index, dtype=torch.long)
            losses, _ = self.contour(
                predictions,
                contour_gt.contours.expand(batch, -1, -1),
                contour_gt.distance_maps.expand(batch, -1, -1),
                contour_gt.com_enu.expand(batch, -1),
                target_indices,
                self.bitmap_resolution,
                self.scenario.solar_tower,
                torch.device("cpu"),
            )
            return losses
        raise ValueError(f"Unknown loss: {name}")


def _search_translation(
    reference: torch.Tensor,
    evaluate: Callable[[torch.Tensor], torch.Tensor],
    search_radius: int = 24,
    chunk_size: int = 48,
) -> tuple[int, int, float, torch.Tensor]:
    """Find the best integer translation with a coarse-to-fine exhaustive search."""

    def best_of(shifts: list[tuple[int, int]]) -> tuple[tuple[int, int], float]:
        best_shift = shifts[0]
        best_loss = float("inf")
        for start in range(0, len(shifts), chunk_size):
            part = shifts[start : start + chunk_size]
            predictions = _shift_batch(reference, part)
            with torch.no_grad():
                values = evaluate(predictions)
            index = int(values.argmin())
            value = float(values[index])
            if value < best_loss:
                best_loss = value
                best_shift = part[index]
        return best_shift, best_loss

    coarse = [
        (de, du)
        for du in range(-search_radius, search_radius + 1, 3)
        for de in range(-search_radius, search_radius + 1, 3)
    ]
    (coarse_e, coarse_u), _ = best_of(coarse)
    fine = [
        (de, du)
        for du in range(coarse_u - 3, coarse_u + 4)
        for de in range(coarse_e - 3, coarse_e + 4)
        if abs(de) <= search_radius and abs(du) <= search_radius
    ]
    (best_e, best_u), best_loss = best_of(fine)
    return best_e, best_u, best_loss, _shift_image(reference, best_e, best_u)


def _load_scenario() -> tuple[Scenario, int]:
    """Load BA72's real-surface neighbourhood scenario."""
    with h5py.File(SCENARIO_PATH) as handle:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=handle,
            device=torch.device("cpu"),
            number_of_surface_points_per_facet=torch.tensor([20, 20]),
        )
    target_index = scenario.solar_tower.target_name_to_index[
        "solar_tower_juelich_lower"
    ]
    return scenario, target_index


def _load_pose(pose: str) -> tuple[list[torch.Tensor], np.ndarray]:
    """Load ten severity levels, including the fully unblocked reference."""
    data = np.load(CACHE_DIR / f"ba72_{pose}_flux_cache.npz")
    # Cache index 1 is a second nearly-unblocked render.  Keep index 0 as the
    # exact reference and indices 2..10 as nine increasingly blocked levels.
    indices = [0, *range(2, 11)]
    fluxes = [torch.from_numpy(data["flux"][index]).float() for index in indices]
    blocked = np.asarray(data["blocked_fraction"][indices], dtype=float) * 100.0
    return fluxes, blocked


def _crop_bounds(images: list[torch.Tensor], padding: int = 12) -> tuple[int, int, int, int]:
    """Return one crop containing the visible spot in every supplied image."""
    aggregate = np.maximum.reduce([_normalize_for_display(image) for image in images])
    rows, cols = np.where(aggregate > 0.015)
    if not len(rows):
        return 0, aggregate.shape[1], 0, aggregate.shape[0]
    e0 = max(0, int(cols.min()) - padding)
    e1 = min(aggregate.shape[1], int(cols.max()) + padding + 1)
    u0 = max(0, int(rows.min()) - padding)
    u1 = min(aggregate.shape[0], int(rows.max()) + padding + 1)
    return e0, e1, u0, u1


def _plot_blocking_sequences(pose_data: dict[str, dict]) -> None:
    """Plot the two ten-level blocked-observation sequences."""
    figure, axes = plt.subplots(2, 10, figsize=(20, 5.2), dpi=150)
    for row, pose in enumerate(POSES):
        fluxes = pose_data[pose]["fluxes"]
        blocked = pose_data[pose]["blocked"]
        bounds = _crop_bounds(fluxes)
        e0, e1, u0, u1 = bounds
        reference_centroid = _centroid_px(fluxes[0])[0].numpy()
        for col, (flux, fraction) in enumerate(zip(fluxes, blocked, strict=True)):
            axis = axes[row, col]
            image = _normalize_for_display(flux)
            axis.imshow(image, cmap="inferno", origin="upper", vmin=0.0, vmax=1.0)
            centroid = _centroid_px(flux)[0].numpy()
            axis.plot(reference_centroid[0], reference_centroid[1], "o", ms=3.4,
                      mfc="none", mec="cyan", mew=0.8)
            axis.plot(centroid[0], centroid[1], "+", ms=6, mew=1.0, color="white")
            if col:
                axis.annotate(
                    "",
                    xy=centroid,
                    xytext=reference_centroid,
                    arrowprops={"arrowstyle": "->", "color": "cyan", "lw": 0.8},
                )
            axis.set_xlim(e0, e1)
            axis.set_ylim(u1, u0)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(f"{fraction:.0f}% blocked", fontsize=8)
            if col == 0:
                final_centroid = _centroid_px(fluxes[-1])[0].numpy()
                vertical_delta = final_centroid[1] - reference_centroid[1]
                direction = "centroid moves down" if vertical_delta > 0 else "centroid moves up"
                axis.set_ylabel(f"{pose}\n{direction}", fontsize=9)
    figure.suptitle(
        "Same correct kinematics, progressively blocked observations\n"
        "○ unblocked centroid   + blocked centroid   arrow = blocking-induced movement",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91), w_pad=0.15)
    figure.savefig(OUT_DIR / "blocking_flux_sequences.png", bbox_inches="tight")
    plt.close(figure)


def _plot_preferred_predictions(pose: str, data: dict) -> None:
    """Plot observed flux and the translated prediction preferred by each loss."""
    selected = (0, 3, 6, 9)
    reference = data["fluxes"][0]
    reference_centroid = _centroid_px(reference)[0].numpy()
    final_centroid = _centroid_px(data["fluxes"][-1])[0].numpy()
    vertical_direction = "down" if final_centroid[1] > reference_centroid[1] else "up"
    images = [data["fluxes"][index] for index in selected]
    for name in LOSS_NAMES:
        images.extend(data["fits"][name][index]["prediction"] for index in selected)
    e0, e1, u0, u1 = _crop_bounds(images)
    figure, axes = plt.subplots(5, 4, figsize=(13.5, 14.0), dpi=150)
    row_names = ("Observed blocked flux", *[LOSS_LABELS[name] for name in LOSS_NAMES])
    for col, index in enumerate(selected):
        target = data["fluxes"][index]
        target_image = _normalize_for_display(target)
        target_centroid = _centroid_px(target)[0].numpy()
        axis = axes[0, col]
        axis.imshow(target_image, cmap="inferno", origin="upper", vmin=0.0, vmax=1.0)
        axis.plot(reference_centroid[0], reference_centroid[1], "o", ms=5,
                  mfc="none", mec="cyan", mew=1.0)
        axis.plot(target_centroid[0], target_centroid[1], "+", ms=8, mew=1.3,
                  color="white")
        axis.set_title(f"{data['blocked'][index]:.0f}% blocked", fontsize=10)

        contour_level = 0.16
        for row, name in enumerate(LOSS_NAMES, start=1):
            fit = data["fits"][name][index]
            prediction = fit["prediction"]
            prediction_image = _normalize_for_display(prediction)
            prediction_centroid = _centroid_px(prediction)[0].numpy()
            axis = axes[row, col]
            axis.imshow(prediction_image, cmap="inferno", origin="upper", vmin=0.0, vmax=1.0)
            if target_image.max() > contour_level:
                axis.contour(target_image, levels=[contour_level], colors=["cyan"], linewidths=0.8)
            axis.plot(target_centroid[0], target_centroid[1], "+", ms=7, mew=1.1,
                      color="white")
            axis.plot(prediction_centroid[0], prediction_centroid[1], "x", ms=5,
                      mew=1.0, color="lime")
            axis.set_title(
                f"Δe={fit['de']:+d}, Δu={fit['du']:+d} px\nL={fit['best_loss']:.3g}",
                fontsize=8,
            )

        for row in range(5):
            axis = axes[row, col]
            axis.set_xlim(e0, e1)
            axis.set_ylim(u1, u0)
            axis.set_xticks([])
            axis.set_yticks([])
            if col == 0:
                axis.set_ylabel(row_names[row], fontsize=10)

    figure.suptitle(
        f"{pose.capitalize()} (observed centroid moves {vertical_direction}): "
        "prediction preferred by each loss\n"
        "Rows 2–5 show a translated copy of the unblocked prediction; cyan = blocked-observation outline, "
        "white + = observed centroid, green × = predicted centroid",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.9, w_pad=0.4)
    figure.savefig(OUT_DIR / f"{pose}_loss_preferred_predictions.png", bbox_inches="tight")
    plt.close(figure)


def _plot_loss_curves(pose_data: dict[str, dict]) -> None:
    """Plot loss at the true prediction and after loss-preferred translation."""
    figure, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150)
    for row, pose in enumerate(POSES):
        data = pose_data[pose]
        for col, name in enumerate(LOSS_NAMES):
            axis = axes[row, col]
            static = np.asarray([item["static_loss"] for item in data["fits"][name]])
            best = np.asarray([item["best_loss"] for item in data["fits"][name]])
            axis.plot(data["blocked"], static, "-o", ms=4, label="correct prediction")
            axis.plot(data["blocked"], best, "--s", ms=3.5, label="best translated prediction")
            axis.set_title(LOSS_LABELS[name])
            axis.set_xlabel("blocked rays [%]")
            if col == 0:
                axis.set_ylabel(f"{pose}\nraw loss")
            axis.grid(alpha=0.2)
            if row == 0 and col == 0:
                axis.legend(fontsize=8)
    figure.suptitle(
        "Raw loss caused by blocking at zero true pointing error\n"
        "Each panel has native units; magnitudes must not be compared between columns",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(OUT_DIR / "loss_values_vs_blocking.png", bbox_inches="tight")
    plt.close(figure)


def _plot_shift_curves(pose_data: dict[str, dict]) -> None:
    """Plot the horizontal and vertical translation preferred by each loss."""
    figure, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150, sharex="row")
    for row, pose in enumerate(POSES):
        data = pose_data[pose]
        for col, name in enumerate(LOSS_NAMES):
            axis = axes[row, col]
            de = np.asarray([item["de"] for item in data["fits"][name]])
            du = np.asarray([item["du"] for item in data["fits"][name]])
            axis.axhline(0.0, color="0.35", lw=0.8)
            axis.plot(data["blocked"], de, "-o", ms=4, label="horizontal Δe")
            axis.plot(data["blocked"], du, "--s", ms=3.5, label="vertical Δu")
            axis.set_title(LOSS_LABELS[name])
            axis.set_xlabel("blocked rays [%]")
            if col == 0:
                axis.set_ylabel(f"{pose}\npreferred shift [px]")
            axis.grid(alpha=0.2)
            if row == 0 and col == 0:
                axis.legend(fontsize=8)
    figure.suptitle(
        "Where blocking makes each loss move an otherwise correct prediction\n"
        "Zero is ideal; positive Δu moves downward in bitmap coordinates",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(OUT_DIR / "preferred_translation_vs_blocking.png", bbox_inches="tight")
    plt.close(figure)


def _plot_contour_loss_overlay(
    pose_data: dict[str, dict], extractor: ContourExtractor
) -> None:
    """Overlay the actual target and predicted contours used by contour loss."""
    selected = (0, 3, 6, 9)
    figure, axes = plt.subplots(2, 4, figsize=(14.5, 7.6), dpi=160)
    threshold = extractor.edge_threshold
    for row, pose in enumerate(POSES):
        data = pose_data[pose]
        reference = data["fluxes"][0]
        relevant = [data["fluxes"][index] for index in selected]
        relevant.extend(
            data["fits"]["contour"][index]["prediction"] for index in selected
        )
        e0, e1, u0, u1 = _crop_bounds(relevant)
        with torch.no_grad():
            reference_contour = extractor(reference.unsqueeze(0))[0].numpy()

        for col, index in enumerate(selected):
            target = data["fluxes"][index]
            fit = data["fits"]["contour"][index]
            prediction = fit["prediction"]
            with torch.no_grad():
                target_contour = extractor(target.unsqueeze(0))[0].numpy()
                prediction_contour = extractor(prediction.unsqueeze(0))[0].numpy()

            axis = axes[row, col]
            axis.imshow(
                _normalize_for_display(target),
                cmap="inferno",
                origin="upper",
                vmin=0.0,
                vmax=1.0,
            )
            axis.contour(
                reference_contour,
                levels=[threshold],
                colors=["magenta"],
                linewidths=1.0,
                linestyles="dotted",
            )
            axis.contour(
                target_contour,
                levels=[threshold],
                colors=["white"],
                linewidths=1.4,
                linestyles="dashed",
            )
            axis.contour(
                prediction_contour,
                levels=[threshold],
                colors=["cyan"],
                linewidths=1.5,
            )
            axis.set_xlim(e0, e1)
            axis.set_ylim(u1, u0)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(
                f"{data['blocked'][index]:.0f}% blocked\n"
                f"preferred Δe={fit['de']:+d}, Δu={fit['du']:+d} px; "
                f"L={fit['best_loss']:.3g}",
                fontsize=8,
            )
            if col == 0:
                axis.set_ylabel(pose, fontsize=10)

    handles = [
        plt.Line2D([0], [0], color="magenta", ls=":", lw=1.5,
                   label="unblocked-reference contour"),
        plt.Line2D([0], [0], color="black", ls="--", lw=1.5,
                   label="blocked target contour"),
        plt.Line2D([0], [0], color="cyan", ls="-", lw=1.5,
                   label="contour-loss-preferred prediction"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=3, fontsize=9)
    figure.suptitle(
        "Contour loss: extracted upper-contour registration\n"
        "Background is the blocked observation; curves are the actual soft-contour "
        f"level sets (threshold {threshold})",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.91), w_pad=0.4)
    figure.savefig(OUT_DIR / "contour_loss_overlay.png", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Run the cached-flux visual diagnostic."""
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenario, target_index = _load_scenario()
    evaluator = LossEvaluator(scenario, target_index)
    pose_data: dict[str, dict] = {}
    serializable: dict[str, dict] = {}

    for pose in POSES:
        fluxes, blocked = _load_pose(pose)
        reference = fluxes[0]
        fits: dict[str, list[dict]] = {name: [] for name in LOSS_NAMES}
        print(f"\n{pose}: {len(fluxes)} blocking levels")
        for level, target in enumerate(fluxes):
            prepared = evaluator.prepare(target)
            for name in LOSS_NAMES:
                evaluate = lambda batch, name=name: evaluator.evaluate(name, batch, prepared)
                with torch.no_grad():
                    static_loss = float(evaluate(reference.unsqueeze(0))[0])
                de, du, best_loss, prediction = _search_translation(reference, evaluate)
                fits[name].append(
                    {
                        "de": de,
                        "du": du,
                        "static_loss": static_loss,
                        "best_loss": best_loss,
                        "prediction": prediction,
                    }
                )
                print(
                    f"  level={level:02d} blocked={blocked[level]:5.1f}% "
                    f"{name:10s} shift=({de:+3d},{du:+3d}) "
                    f"L0={static_loss:.5g} L*={best_loss:.5g}"
                )
        pose_data[pose] = {"fluxes": fluxes, "blocked": blocked, "fits": fits}
        serializable[pose] = {
            "blocked_fraction_percent": blocked.tolist(),
            "fits": {
                name: [
                    {key: value for key, value in item.items() if key != "prediction"}
                    for item in items
                ]
                for name, items in fits.items()
            },
        }

    with open(OUT_DIR / "visual_loss_blocking_response.json", "w") as handle:
        json.dump(serializable, handle, indent=2)
    _plot_blocking_sequences(pose_data)
    for pose in POSES:
        _plot_preferred_predictions(pose, pose_data[pose])
    _plot_loss_curves(pose_data)
    _plot_shift_curves(pose_data)
    _plot_contour_loss_overlay(pose_data, evaluator.extractor)
    print(f"\nWrote visual diagnostic to {OUT_DIR}")


if __name__ == "__main__":
    main()
