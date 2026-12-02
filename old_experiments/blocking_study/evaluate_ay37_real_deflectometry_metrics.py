"""Evaluate AY37 real-data focal-spot runs using four observable metrics.

Only checkpoints trained with AY37's deflectometry-fitted surface are included.
Real data has no known perturbed kinematic normal, so the synthetic-only golden
standard is deliberately omitted. The reported metrics are vector error,
focal-image centroid error, upper-contour Chamfer distance, and upper-contour
center distance.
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

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
_SINGLE = _SRC / "one_heliostat_demo" / "single_heliostat"
for _path in (str(_SRC), str(_HERE), str(_SINGLE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from artist.util import get_device, set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
from blocking_utils import apply_stage1_checkpoint, forward_pass_blocking  # noqa: E402
from evaluate_ay37_five_metrics import contour_metrics, summarize  # noqa: E402
from train import (  # noqa: E402
    _direction_error_mrad,
    _load_fixed_split_real,
    _load_scenario,
)
from utils.synth_data import _forward_pass  # noqa: E402

LOG = logging.getLogger(__name__)
ROOT = _SRC.parent
HELIOSTAT_ID = "AY37"
BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
SCENARIO_PATH = (
    ROOT / "scenarios" / "neighbourhoods" / HELIOSTAT_ID / "scenario.h5"
)
BLOCKERS_PATH = SCENARIO_PATH.parent / "blockers.json"
RUN_ROOT = ROOT / "outputs" / "new_mapping_function" / "ay37_real_data"
SUNSHAPE_STD_MRAD = 4.3707933144912
SUNSHAPE_COVARIANCE_RAD2 = (SUNSHAPE_STD_MRAD / 1000.0) ** 2
SUNSHAPE_CALIBRATION_METHOD = (
    "median crossing_std_bbox_mrad across AY37 training samples"
)
OUT_DIR = (
    RUN_ROOT
    / "four_metric_deflectometry_evaluation_bbox_calibrated_sunshape"
)
BY_RUN_OUT_DIR = OUT_DIR / "by_run"
BY_METRIC_OUT_DIR = OUT_DIR / "by_metric"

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
        "Blocking on horizontal",
        RUN_ROOT
        / "stage2_arms"
        / "blocking_on_horizontal"
        / "stage2_checkpoint.pt",
        "horizontal",
    ),
    (
        "blocking_on_random_mix",
        "Blocking on random mix",
        RUN_ROOT
        / "stage2_arms"
        / "blocking_on_random_mix"
        / "stage2_checkpoint.pt",
        "random_mix",
    ),
    (
        "blocking_on_receiver",
        "Blocking on receiver",
        RUN_ROOT
        / "stage2_arms"
        / "blocking_on_receiver"
        / "stage2_checkpoint.pt",
        "receiver",
    ),
)

METRIC_SPECS = (
    ("vector_mrad", "Vector\nloss", "#f58518"),
    ("centroid_mrad", "Centroid\nloss", "#54a24b"),
    ("chamfer_mrad", "Upper-contour\nChamfer", "#e45756"),
    ("contour_center_mrad", "Contour-center\ndistance", "#b279a2"),
)

RUN_COLORS = ("#4c78a8", "#59a14f", "#f28e2b", "#b279a2", "#e15759")


def configure() -> None:
    """Configure the exact fixed real-data split used during training."""
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.SWAP_VAL_TEST = True
    cfg.BENCHMARK_NAME = BENCHMARK_NAME
    cfg.BENCHMARK_CSV = (
        ROOT / "datasets" / "paint" / "splits" / f"{BENCHMARK_NAME}.csv"
    )
    cfg.CALIBRATION_DIR = (
        ROOT
        / "datasets"
        / "paint"
        / BENCHMARK_NAME
        / "calibration_properties"
    )
    cfg.REAL_FLUX_DIR = (
        ROOT / "datasets" / "paint" / BENCHMARK_NAME / "flux_image"
    )
    cfg.SURFACE_POINTS_PER_FACET = 25
    cfg.DISPLAY_RAYS = 50


def load_scenario_and_test(device: torch.device):
    """Load a fresh deflectometry scenario and its fixed held-out real split."""
    from artist.scene.sun import Sun

    scenario, heliostat_group, distance_m, heliostat_index = _load_scenario(
        HELIOSTAT_ID,
        cfg,
        device,
        scenario_path=SCENARIO_PATH,
    )
    old_sun = scenario.light_sources.light_source_list[0]
    scenario.light_sources.light_source_list[0] = Sun(
        number_of_rays=old_sun.number_of_rays,
        distribution_parameters={
            "distribution_type": "normal",
            "mean": 0.0,
            "covariance": SUNSHAPE_COVARIANCE_RAD2,
        },
        device=device,
    )
    _, _, test_data, _ = _load_fixed_split_real(
        HELIOSTAT_ID,
        cfg,
        heliostat_group,
        scenario,
        device,
        hel_idx=heliostat_index,
        n_hel=heliostat_group.number_of_heliostats,
    )
    if test_data is None:
        raise RuntimeError("AY37 real test split is missing")
    return scenario, heliostat_group, distance_m, heliostat_index, test_data


def render_candidate(
    checkpoint: pathlib.Path,
    render_mode: str,
    blocker_names: list[str],
    device: torch.device,
):
    """Render one real-data checkpoint using its training-time blocker pose."""
    scenario, heliostat_group, distance_m, heliostat_index, test_data = (
        load_scenario_and_test(device)
    )
    apply_stage1_checkpoint(
        heliostat_group.kinematics,
        checkpoint,
        HELIOSTAT_ID,
        device,
    )
    measured_flux, gt_centroids, rays, motors, active_mask, target_mask = test_data
    kinematics = heliostat_group.kinematics
    base_position = getattr(
        kinematics,
        "_base_position_deviation",
        torch.zeros(
            heliostat_group.number_of_heliostats,
            3,
            device=device,
        ),
    )
    old_rays = scenario.light_sources.light_source_list[0].number_of_rays
    scenario.set_number_of_rays(cfg.DISPLAY_RAYS)
    with torch.no_grad():
        if render_mode == "off":
            predicted_centroids, predicted_flux = _forward_pass(
                scenario,
                heliostat_group,
                rays,
                active_mask,
                target_mask,
                base_position,
                device,
                motor_positions=motors,
            )
        else:
            blocker_rows = [
                heliostat_group.names.index(name)
                for name in blocker_names
                if name in heliostat_group.names
            ]
            options = {}
            if render_mode == "horizontal":
                options = {"fixed_tilt_rows": blocker_rows, "fixed_tilt": 1.0}
            elif render_mode == "random_mix":
                options = {
                    "random_mix_rows": blocker_rows,
                    "random_mix_seed": 0,
                }
            elif render_mode == "receiver":
                options = {
                    "target_index_override": int(
                        scenario.solar_tower.target_name_to_index["receiver"]
                    )
                }
            else:
                raise ValueError(f"Unknown render mode: {render_mode}")
            predicted_centroids, predicted_flux, _ = forward_pass_blocking(
                scenario,
                heliostat_group,
                heliostat_index,
                rays,
                target_mask,
                device,
                motor_positions=motors,
                base_pos_delta=base_position,
                **options,
            )
    scenario.set_number_of_rays(old_rays)
    return (
        scenario,
        heliostat_group,
        distance_m,
        test_data,
        measured_flux,
        gt_centroids,
        predicted_flux,
        predicted_centroids,
        target_mask,
        base_position,
    )


def add_samples(
    axis: plt.Axes,
    values: list[np.ndarray],
    seed_offset: int = 0,
) -> None:
    """Add deterministic jittered per-sample observations to a bar chart."""
    for index, sample_values in enumerate(values):
        finite_values = sample_values[np.isfinite(sample_values)]
        rng = np.random.default_rng(2026 + seed_offset + index)
        jitter = rng.uniform(-0.12, 0.12, size=finite_values.size)
        axis.scatter(
            np.full(finite_values.size, index) + jitter,
            finite_values,
            s=20,
            color="black",
            alpha=0.42,
            zorder=3,
        )


def annotate_bars(
    axis: plt.Axes,
    bars,
    means: np.ndarray,
    medians: np.ndarray,
) -> None:
    """Label each bar with its mean and median."""
    for bar, mean, median in zip(bars, means, medians):
        axis.annotate(
            f"mean {mean:.3f}\nmedian {median:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold",
        )


def plot_by_run(results: dict, candidate) -> None:
    """Plot the four observable metrics for one deflectometry-trained run."""
    candidate_id, label, _, _ = candidate
    labels = [metric[1] for metric in METRIC_SPECS]
    values = [
        np.asarray(results[candidate_id][metric[0]]["per_sample"])
        for metric in METRIC_SPECS
    ]
    means = np.asarray([np.nanmean(value) for value in values])
    medians = np.asarray([np.nanmedian(value) for value in values])
    x = np.arange(len(labels))

    figure, axis = plt.subplots(figsize=(10.0, 6.4), constrained_layout=True)
    bars = axis.bar(
        x,
        means,
        width=0.66,
        color=[metric[2] for metric in METRIC_SPECS],
    )
    add_samples(axis, values, seed_offset=CANDIDATES.index(candidate) * 10)
    annotate_bars(axis, bars, means, medians)
    axis.set_title(
        f"AY37 real test set — deflectometry surface — {label}\n"
        f"Comparison of evaluation metrics — bbox-calibrated sun σ = "
        f"{SUNSHAPE_STD_MRAD:.3f} mrad",
        weight="bold",
    )
    axis.set_ylabel("Error [mrad; lower is better]")
    axis.set_xticks(x, labels)
    axis.set_ylim(bottom=0.0)
    axis.grid(axis="y", alpha=0.25)
    filename = f"{CANDIDATES.index(candidate) + 1:02d}_{candidate_id}.png"
    figure.savefig(BY_RUN_OUT_DIR / filename, dpi=180)
    plt.close(figure)


def plot_by_metric(results: dict, metric) -> None:
    """Plot one observable metric across all deflectometry-trained runs."""
    key, label, _ = metric
    labels = [candidate[1] for candidate in CANDIDATES]
    values = [
        np.asarray(results[candidate[0]][key]["per_sample"])
        for candidate in CANDIDATES
    ]
    means = np.asarray([np.nanmean(value) for value in values])
    medians = np.asarray([np.nanmedian(value) for value in values])
    x = np.arange(len(labels))

    figure, axis = plt.subplots(figsize=(11.5, 6.6), constrained_layout=True)
    bars = axis.bar(x, means, width=0.66, color=RUN_COLORS)
    add_samples(axis, values, seed_offset=100 + METRIC_SPECS.index(metric) * 10)
    annotate_bars(axis, bars, means, medians)
    axis.set_title(
        "AY37 real test set — deflectometry surface\n"
        f"{label.replace(chr(10), ' ')} across training runs — bbox-calibrated sun "
        f"σ = {SUNSHAPE_STD_MRAD:.3f} mrad",
        weight="bold",
    )
    axis.set_ylabel("Error [mrad; lower is better]")
    axis.set_xticks(x, [label.replace(" ", "\n", 1) for label in labels])
    axis.set_ylim(bottom=0.0)
    axis.grid(axis="y", alpha=0.25)
    filename = f"{METRIC_SPECS.index(metric) + 1:02d}_{key}.png"
    figure.savefig(BY_METRIC_OUT_DIR / filename, dpi=180)
    plt.close(figure)


def main() -> None:
    """Evaluate all comparable real-data checkpoints and create both plot views."""
    configure()
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    BY_RUN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    BY_METRIC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    blocker_metadata = json.loads(BLOCKERS_PATH.read_text())
    blocker_names = blocker_metadata["blockers"]
    if "deflectometry" not in blocker_metadata.get("surfaces", "").lower():
        raise RuntimeError("Selected AY37 scenario is not marked as deflectometry")

    missing = [
        str(candidate[2])
        for candidate in CANDIDATES
        if not candidate[2].exists()
    ]
    if missing:
        raise FileNotFoundError("Missing checkpoints:\n" + "\n".join(missing))

    results = {}
    for candidate_id, label, checkpoint, render_mode in CANDIDATES:
        LOG.info("Evaluating %s", label)
        (
            scenario,
            heliostat_group,
            distance_m,
            test_data,
            measured_flux,
            gt_centroids,
            predicted_flux,
            predicted_centroids,
            target_mask,
            base_position,
        ) = render_candidate(checkpoint, render_mode, blocker_names, device)
        _, _, rays, motors, active_mask, _ = test_data
        centroid = (
            torch.linalg.norm(
                predicted_centroids[:, :3] - gt_centroids[:, :3],
                dim=-1,
            )
            / distance_m
            * 1000.0
        ).cpu().numpy()
        vector = _direction_error_mrad(
            heliostat_group.kinematics,
            heliostat_group,
            motors,
            rays,
            gt_centroids,
            active_mask,
            base_position,
            device,
        )
        chamfer, contour_center, contour_diagnostics = contour_metrics(
            predicted_flux,
            measured_flux,
            target_mask,
            scenario,
            distance_m,
            device,
        )
        results[candidate_id] = {
            "label": label,
            "checkpoint": str(checkpoint),
            "render_mode": render_mode,
            "vector_mrad": summarize(vector),
            "centroid_mrad": summarize(centroid),
            "chamfer_mrad": summarize(chamfer),
            "contour_center_mrad": summarize(contour_center),
            "contour_diagnostics": contour_diagnostics,
        }
        LOG.info(
            "%s means — vector %.3f | centroid %.3f | Chamfer %.3f | "
            "contour center %.3f mrad",
            label,
            np.nanmean(vector),
            np.nanmean(centroid),
            np.nanmean(chamfer),
            np.nanmean(contour_center),
        )

    for candidate in CANDIDATES:
        plot_by_run(results, candidate)
    for metric in METRIC_SPECS:
        plot_by_metric(results, metric)

    payload = {
        "heliostat_id": HELIOSTAT_ID,
        "data_mode": "real",
        "benchmark": BENCHMARK_NAME,
        "scenario": str(SCENARIO_PATH),
        "sunshape_std_mrad": SUNSHAPE_STD_MRAD,
        "sunshape_covariance_rad2": SUNSHAPE_COVARIANCE_RAD2,
        "sunshape_calibration_statistic": SUNSHAPE_CALIBRATION_METHOD,
        "surface_source": blocker_metadata.get("surfaces"),
        "blocker_names": blocker_names,
        "golden_standard_available": False,
        "golden_standard_note": (
            "Real PAINT data has no known true perturbation or true mirror normal."
        ),
        "results": results,
    }
    (OUT_DIR / "four_metric_results.json").write_text(json.dumps(payload, indent=2))
    LOG.info("Wrote deflectometry-only evaluation to %s", OUT_DIR)


if __name__ == "__main__":
    main()
