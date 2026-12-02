"""Compare five AY37 accuracy metrics against known synthetic kinematics.

The four candidates are the shared Stage-1 checkpoint and the final Stage-2
checkpoints trained with blocking off, controlled blockers horizontal, and
controlled blockers vertical. All are evaluated on the same fixed synthetic
test split. The known perturbations used for dataset generation provide the
true kinematic normal for the golden-standard metric.
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
_SINGLE = _SRC / "one_heliostat_demo" / "single_heliostat"
for _path in (str(_SRC), str(_HERE), str(_SINGLE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from artist.geometry.coordinates import (  # noqa: E402
    bitmap_coordinates_to_target_coordinates,
)
from artist.util import get_device, set_logger_config  # noqa: E402

from artist_extensions.contour_loss import (  # noqa: E402
    ContourExtractor,
    contour_center_of_mass,
)
from blocking_utils import apply_stage1_checkpoint, forward_pass_blocking  # noqa: E402
import config as cfg  # noqa: E402
from train import (  # noqa: E402
    _concentrator_normal_from_motors,
    _direction_error_mrad,
    _load_fixed_split_synthetic,
    _load_scenario,
)
from utils.synth_data import _forward_pass, apply_perturbations  # noqa: E402

LOG = logging.getLogger(__name__)
ROOT = _SRC.parent
HELIOSTAT_ID = "AY37"
DATASET_DIR = (
    ROOT / "datasets" / "synthetic" / "ay37_occlusion_ideal"
    / "tilt_000" / "dataset"
)
SCENARIO_PATH = (
    ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID / "scenario_ideal.h5"
)
RUN_ROOT = ROOT / "outputs" / "new_mapping_function" / "ay37_occlusion_ideal"
OUT_DIR = RUN_ROOT / "five_metric_evaluation"
BY_RUN_OUT_DIR = OUT_DIR / "by_run"
BLOCKER_NAMES = ["AW37", "AX36", "AX37"]

CANDIDATES = (
    (
        "stage1_only",
        "Stage 1 only",
        RUN_ROOT / "stage1_only" / "stage1_checkpoint.pt",
        "off",
    ),
    (
        "blocking_off",
        "Blocking off",
        RUN_ROOT / "stage2_arms" / "blocking_off" / "stage2_checkpoint.pt",
        "off",
    ),
    (
        "blocking_on_horizontal",
        "Blocking on\nhorizontal",
        RUN_ROOT / "stage2_arms" / "blocking_on_horizontal" / "stage2_checkpoint.pt",
        "horizontal",
    ),
    (
        "blocking_on_vertical",
        "Blocking on\nvertical",
        RUN_ROOT / "stage2_arms" / "blocking_on_vertical" / "stage2_checkpoint.pt",
        "vertical",
    ),
)

PLOT_SPECS = (
    ("golden_normal_mrad", "Golden\nstandard", "#4c78a8"),
    ("vector_mrad", "Vector\nloss", "#f58518"),
    ("centroid_mrad", "Centroid\nloss", "#54a24b"),
    ("chamfer_mrad", "Upper-contour\nChamfer", "#e45756"),
    ("contour_center_mrad", "Contour-center\ndistance", "#b279a2"),
)


def configure() -> None:
    """Use the fixed split and evaluation resolution of the saved arm study."""
    cfg.DATA_MODE = "synthetic"
    cfg.USE_FIXED_SPLIT = True
    cfg.SWAP_VAL_TEST = True
    cfg.SURFACE_POINTS_PER_FACET = 25
    cfg.DISPLAY_RAYS = 50


def load_scenario_and_test(device: torch.device):
    """Load a fresh ideal scenario and the fixed held-out split."""
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(
        HELIOSTAT_ID, cfg, device, scenario_path=SCENARIO_PATH
    )
    _, _, test_data, _ = _load_fixed_split_synthetic(
        HELIOSTAT_ID,
        DATASET_DIR,
        cfg,
        hg,
        scenario,
        device,
        hel_idx=hel_idx,
        n_hel=hg.number_of_heliostats,
    )
    if test_data is None:
        raise RuntimeError("AY37 synthetic test split is missing")
    return scenario, hg, hel_dist_m, hel_idx, test_data


def apply_true_perturbations(hg, hel_idx: int, device: torch.device) -> None:
    """Apply the dataset's known AY37 perturbations to its row only."""
    raw = json.loads((DATASET_DIR / "perturbations.json").read_text())[HELIOSTAT_ID]
    n_hel = hg.number_of_heliostats
    mapping = {
        "rotation": "rotation_rad",
        "actuator_angle": "actuator_angle_rad",
        "actuator_stroke": "actuator_stroke_m",
        "actuator_offset": "actuator_offset_m",
        "translation": "translation_m",
        "base_position": "base_position_m",
    }
    perturbations = {}
    for tensor_name, json_name in mapping.items():
        values = torch.tensor(raw[json_name], dtype=torch.float32, device=device)
        tensor = torch.zeros((n_hel, values.numel()), dtype=torch.float32, device=device)
        tensor[hel_idx] = values
        perturbations[tensor_name] = tensor
    apply_perturbations(hg.kinematics, perturbations, device)


def normals_for_checkpoint(
    checkpoint: pathlib.Path,
    motor_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate one checkpoint's rigid-body normals at the test motors."""
    _, hg, _, hel_idx, test_data = load_scenario_and_test(device)
    apply_stage1_checkpoint(hg.kinematics, checkpoint, HELIOSTAT_ID, device)
    active_mask = test_data[4]
    hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
    return _concentrator_normal_from_motors(
        hg.kinematics, motor_positions, device
    ).detach()


def true_normals(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return true-perturbed normals and test motor positions."""
    _, hg, _, hel_idx, test_data = load_scenario_and_test(device)
    apply_true_perturbations(hg, hel_idx, device)
    motor_positions = test_data[3]
    hg.activate_heliostats(active_heliostats_mask=test_data[4], device=device)
    normals = _concentrator_normal_from_motors(
        hg.kinematics, motor_positions, device
    ).detach()
    return normals, motor_positions


def angular_error_mrad(first: torch.Tensor, second: torch.Tensor) -> np.ndarray:
    """Stable per-row angular distance in mrad."""
    first64 = F.normalize(first.double(), dim=-1)
    second64 = F.normalize(second.double(), dim=-1)
    cross_norm = torch.linalg.cross(first64, second64, dim=-1).norm(dim=-1)
    dot = (first64 * second64).sum(dim=-1)
    return (torch.atan2(cross_norm, dot) * 1000.0).cpu().numpy()


def render_candidate(
    checkpoint: pathlib.Path,
    render_mode: str,
    device: torch.device,
):
    """Render a checkpoint on the fixed test set with its arm's blocker pose."""
    scenario, hg, hel_dist_m, hel_idx, test_data = load_scenario_and_test(device)
    apply_stage1_checkpoint(hg.kinematics, checkpoint, HELIOSTAT_ID, device)
    measured_flux, gt_centroids, rays, motors, active_mask, target_mask = test_data
    base_pos = getattr(
        hg.kinematics,
        "_base_position_deviation",
        torch.zeros(hg.number_of_heliostats, 3, device=device),
    )
    old_rays = scenario.light_sources.light_source_list[0].number_of_rays
    scenario.set_number_of_rays(cfg.DISPLAY_RAYS)
    with torch.no_grad():
        if render_mode == "off":
            pred_centroids, pred_flux = _forward_pass(
                scenario,
                hg,
                rays,
                active_mask,
                target_mask,
                base_pos,
                device,
                motor_positions=motors,
            )
        else:
            blocker_rows = [hg.names.index(name) for name in BLOCKER_NAMES]
            tilt = 1.0 if render_mode == "horizontal" else 0.0
            pred_centroids, pred_flux, _ = forward_pass_blocking(
                scenario,
                hg,
                hel_idx,
                rays,
                target_mask,
                device,
                motor_positions=motors,
                base_pos_delta=base_pos,
                fixed_tilt_rows=blocker_rows,
                fixed_tilt=tilt,
            )
    scenario.set_number_of_rays(old_rays)
    return (
        scenario,
        hg,
        hel_dist_m,
        test_data,
        measured_flux,
        gt_centroids,
        pred_flux,
        pred_centroids,
        target_mask,
        base_pos,
    )


def map_pixels_to_target(
    pixels_eu: torch.Tensor,
    bitmap_resolution: torch.Tensor,
    scenario,
    target_index: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Map bitmap (e, u) contour pixels to physical ENU coordinates."""
    repeated_target = target_index.repeat(pixels_eu.shape[0])
    return bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=pixels_eu,
        bitmap_resolution=bitmap_resolution,
        solar_tower=scenario.solar_tower,
        target_area_indices=repeated_target,
        device=device,
    )[:, :3]


def contour_metrics(
    prediction: torch.Tensor,
    measured: torch.Tensor,
    target_mask: torch.Tensor,
    scenario,
    hel_dist_m: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Compute symmetric Chamfer and soft-contour-center distances in mrad."""
    if measured.shape[-2:] != prediction.shape[-2:]:
        measured = F.interpolate(
            measured.unsqueeze(1),
            size=prediction.shape[-2:],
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
        pred_contours = extractor(prediction.to(device).float())
        gt_contours = extractor(measured.to(device).float())

    bitmap_resolution = torch.tensor(
        [prediction.shape[-1], prediction.shape[-2]],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        pred_center_enu = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=contour_center_of_mass(pred_contours),
            bitmap_resolution=bitmap_resolution,
            solar_tower=scenario.solar_tower,
            target_area_indices=target_mask,
            device=device,
        )
        gt_center_enu = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=contour_center_of_mass(gt_contours),
            bitmap_resolution=bitmap_resolution,
            solar_tower=scenario.solar_tower,
            target_area_indices=target_mask,
            device=device,
        )
        center_mrad = (
            torch.linalg.norm(pred_center_enu[:, :3] - gt_center_enu[:, :3], dim=-1)
            / hel_dist_m
            * 1000.0
        ).cpu().numpy()

    chamfer = []
    diagnostics = []
    threshold = float(cfg.CONTOUR_TAU)
    for index in range(pred_contours.shape[0]):
        pred_rows, pred_cols = torch.nonzero(
            pred_contours[index] > threshold, as_tuple=True
        )
        gt_rows, gt_cols = torch.nonzero(
            gt_contours[index] > threshold, as_tuple=True
        )
        if pred_rows.numel() == 0 or gt_rows.numel() == 0:
            chamfer.append(float("nan"))
            diagnostics.append(
                {
                    "sample": index,
                    "pred_pixels": int(pred_rows.numel()),
                    "gt_pixels": int(gt_rows.numel()),
                    "valid": False,
                }
            )
            continue
        pred_px = torch.stack([pred_cols.float(), pred_rows.float()], dim=-1).to(device)
        gt_px = torch.stack([gt_cols.float(), gt_rows.float()], dim=-1).to(device)
        pred_enu = map_pixels_to_target(
            pred_px, bitmap_resolution, scenario, target_mask[index : index + 1], device
        )
        gt_enu = map_pixels_to_target(
            gt_px, bitmap_resolution, scenario, target_mask[index : index + 1], device
        )
        distances = torch.cdist(pred_enu.double(), gt_enu.double())
        distance_m = 0.5 * (
            distances.min(dim=1).values.mean() + distances.min(dim=0).values.mean()
        )
        chamfer.append(float(distance_m.item() / hel_dist_m * 1000.0))
        diagnostics.append(
            {
                "sample": index,
                "pred_pixels": int(pred_rows.numel()),
                "gt_pixels": int(gt_rows.numel()),
                "valid": True,
            }
        )
    return np.asarray(chamfer), center_mrad, diagnostics


def summarize(values: np.ndarray) -> dict:
    """Summarize per-sample metric values while retaining them for inspection."""
    valid = np.isfinite(values)
    return {
        "mean": float(np.nanmean(values)),
        "median": float(np.nanmedian(values)),
        "std": float(np.nanstd(values)),
        "p90": float(np.nanpercentile(values, 90)),
        "n_valid": int(valid.sum()),
        "n_total": int(values.size),
        "per_sample": values.tolist(),
    }


def plot_candidate(
    results: dict, candidate: tuple[str, str, pathlib.Path, str]
) -> None:
    """Plot all five accuracy metrics for one training run."""
    candidate_id, label, _, _ = candidate
    labels = [plot_spec[1] for plot_spec in PLOT_SPECS]
    values = [
        np.asarray(results[candidate_id][plot_spec[0]]["per_sample"])
        for plot_spec in PLOT_SPECS
    ]
    means = np.asarray([np.nanmean(value) for value in values])
    medians = np.asarray([np.nanmedian(value) for value in values])
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10.5, 6.4), constrained_layout=True)
    bars = ax.bar(
        x,
        means,
        width=0.66,
        color=[plot_spec[2] for plot_spec in PLOT_SPECS],
    )
    for index, sample_values in enumerate(values):
        rng = np.random.default_rng(2026 + index)
        jitter = rng.uniform(-0.12, 0.12, size=sample_values.size)
        ax.scatter(
            np.full(sample_values.size, index) + jitter,
            sample_values,
            s=20,
            color="black",
            alpha=0.45,
            zorder=3,
        )
    for bar, mean, median in zip(bars, means, medians):
        ax.annotate(
            f"mean {mean:.3f}\nmedian {median:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="semibold",
        )
    ax.set_title(
        f"AY37 synthetic test set — {label.replace(chr(10), ' ')}\n"
        "Comparison of evaluation metrics",
        weight="bold",
    )
    ax.set_ylabel("Error [mrad; lower is better]")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(bottom=0.0)
    filename = f"{CANDIDATES.index(candidate) + 1:02d}_{candidate_id}.png"
    fig.savefig(BY_RUN_OUT_DIR / filename, dpi=180)
    plt.close(fig)


def main() -> None:
    """Evaluate the four checkpoints and create one comparison plot per run."""
    configure()
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BY_RUN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    true_normal, test_motors = true_normals(device)

    results = {}
    for candidate_id, label, checkpoint, render_mode in CANDIDATES:
        LOG.info("Evaluating %s", label.replace("\n", " "))
        learned_normal = normals_for_checkpoint(checkpoint, test_motors, device)
        golden = angular_error_mrad(learned_normal, true_normal)

        (
            scenario,
            hg,
            hel_dist_m,
            test_data,
            measured_flux,
            gt_centroids,
            pred_flux,
            pred_centroids,
            target_mask,
            base_pos,
        ) = render_candidate(checkpoint, render_mode, device)
        _, _, rays, motors, active_mask, _ = test_data
        centroid = (
            torch.linalg.norm(pred_centroids[:, :3] - gt_centroids[:, :3], dim=-1)
            / hel_dist_m
            * 1000.0
        ).cpu().numpy()
        vector = _direction_error_mrad(
            hg.kinematics,
            hg,
            motors,
            rays,
            gt_centroids,
            active_mask,
            base_pos,
            device,
        )
        chamfer, contour_center, contour_diagnostics = contour_metrics(
            pred_flux,
            measured_flux,
            target_mask,
            scenario,
            hel_dist_m,
            device,
        )
        results[candidate_id] = {
            "label": label.replace("\n", " "),
            "checkpoint": str(checkpoint),
            "render_mode": render_mode,
            "golden_normal_mrad": summarize(golden),
            "vector_mrad": summarize(vector),
            "centroid_mrad": summarize(centroid),
            "chamfer_mrad": summarize(chamfer),
            "contour_center_mrad": summarize(contour_center),
            "contour_diagnostics": contour_diagnostics,
        }
        LOG.info(
            "%s means — gold %.3f | vector %.3f | centroid %.3f | "
            "Chamfer %.3f | contour center %.3f mrad",
            label.replace("\n", " "),
            np.nanmean(golden),
            np.nanmean(vector),
            np.nanmean(centroid),
            np.nanmean(chamfer),
            np.nanmean(contour_center),
        )

    for candidate in CANDIDATES:
        plot_candidate(results, candidate)

    gold_means = np.asarray(
        [results[candidate[0]]["golden_normal_mrad"]["mean"] for candidate in CANDIDATES]
    )
    correlations = {}
    for key, _, _ in PLOT_SPECS[1:]:
        metric_means = np.asarray(
            [results[candidate[0]][key]["mean"] for candidate in CANDIDATES]
        )
        gold_per_sample = np.concatenate(
            [
                np.asarray(results[candidate[0]]["golden_normal_mrad"]["per_sample"])
                for candidate in CANDIDATES
            ]
        )
        metric_per_sample = np.concatenate(
            [
                np.asarray(results[candidate[0]][key]["per_sample"])
                for candidate in CANDIDATES
            ]
        )
        valid = np.isfinite(gold_per_sample) & np.isfinite(metric_per_sample)
        correlations[key] = {
            "pearson_across_arm_means": float(pearsonr(gold_means, metric_means).statistic),
            "spearman_across_arm_means": float(spearmanr(gold_means, metric_means).statistic),
            "pearson_across_all_arm_samples": float(
                pearsonr(gold_per_sample[valid], metric_per_sample[valid]).statistic
            ),
            "spearman_across_all_arm_samples": float(
                spearmanr(gold_per_sample[valid], metric_per_sample[valid]).statistic
            ),
            "gold_ranking": np.argsort(gold_means).tolist(),
            "metric_ranking": np.argsort(metric_means).tolist(),
        }

    payload = {
        "heliostat_id": HELIOSTAT_ID,
        "dataset": str(DATASET_DIR),
        "scenario": str(SCENARIO_PATH),
        "blocker_names": BLOCKER_NAMES,
        "contour_configuration": {
            "tau": cfg.CONTOUR_TAU,
            "eta": cfg.CONTOUR_ETA,
            "smoothing_rounds": cfg.CONTOUR_SMOOTHING_ROUNDS,
            "gaussian_sigma": cfg.CONTOUR_GAUSS_SIGMA,
            "gaussian_kernel_size": cfg.CONTOUR_GAUSS_KSIZE,
            "binary_threshold": cfg.CONTOUR_TAU,
        },
        "results": results,
        "correlations": correlations,
    }
    (OUT_DIR / "five_metric_results.json").write_text(json.dumps(payload, indent=2))
    LOG.info("Wrote four by-run plots and results to %s", BY_RUN_OUT_DIR)


if __name__ == "__main__":
    main()
