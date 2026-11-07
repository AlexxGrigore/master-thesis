"""Plot BA72 real-data pointing accuracy in mrad and target-plane meters."""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = pathlib.Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "outputs" / "new_mapping_function"

LABELS = (
    "Stage 1\n(baseline)",
    "Stage 2\nblocking OFF",
    "Stage 2, blocking ON\nneighbours horizontal",
    "Stage 2, blocking ON\nneighbours receiver",
    "Stage 2, blocking ON\nrandom mix",
)

PLOT_SPECS = (
    {
        "title": "BA72, real PAINT data (50-20-20 split), IDEAL surface",
        "run_root": OUTPUT_ROOT / "ba72_real_data_ideal",
        "result_paths": (
            "stage1_only/results.json",
            "stage2_arms/blocking_off/results.json",
            "stage2_arms/blocking_on_horizontal/results.json",
            "stage2_arms/blocking_on_receiver/results.json",
            "stage2_arms/blocking_on_random_mix/results.json",
        ),
        "output_name": "ba72_real_ideal_vector_accuracy_mrad_meters.png",
    },
    {
        "title": (
            "BA72, real PAINT data (50-20-20 split), "
            "REAL deflectometry surface"
        ),
        "run_root": OUTPUT_ROOT / "ba72_real_data",
        "result_paths": (
            "stage1_only/results.json",
            "stage2_blocking_comparison/blocking_off/results.json",
            "stage2_arms/blocking_on_horizontal/results.json",
            "stage2_blocking_comparison/blocking_on/results.json",
            "stage2_arms/blocking_on_random_mix/results.json",
        ),
        "output_name": "ba72_real_deflectometry_vector_accuracy_mrad_meters.png",
    },
)


def mrad_to_target_meters(error_mrad: float, distance_m: float) -> float:
    """Convert beam-direction angular error to target-plane displacement."""
    return distance_m * np.tan(error_mrad / 1000.0)


def load_statistics(spec: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Load mean, median, and target distance for one plot specification."""
    means = []
    medians = []
    distance_m = None
    for index, relative_path in enumerate(spec["result_paths"]):
        result = json.loads((spec["run_root"] / relative_path).read_text())
        run_distance_m = float(result["hel_dist_m"])
        if distance_m is None:
            distance_m = run_distance_m
        elif not np.isclose(distance_m, run_distance_m):
            raise ValueError("BA72 run results use inconsistent target distances")
        metric_key = "s1_direction_mrad" if index == 0 else "s2_direction_mrad"
        values = np.asarray(result["per_sample_test"][metric_key], dtype=float)
        means.append(float(np.mean(values)))
        medians.append(float(np.median(values)))
    if distance_m is None:
        raise RuntimeError("No BA72 results were loaded")
    return np.asarray(means), np.asarray(medians), distance_m


def create_plot(spec: dict) -> pathlib.Path:
    """Create one real-data BA72 plot with dual-unit annotations."""
    means, medians, distance_m = load_statistics(spec)
    x = np.arange(len(LABELS))
    width = 0.34

    figure, axis = plt.subplots(figsize=(12.4, 8.1))
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.76)
    mean_bars = axis.bar(
        x - width / 2,
        means,
        width,
        color="#2f7ed8",
        label="mean",
    )
    median_bars = axis.bar(
        x + width / 2,
        medians,
        width,
        color="#f06432",
        label="median",
    )

    for bars, values in ((mean_bars, means), (median_bars, medians)):
        for bar, value in zip(bars, values):
            meters = mrad_to_target_meters(float(value), distance_m)
            axis.annotate(
                f"{value:.3f} mrad\n({meters:.3f} m)",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    best_index = int(np.argmin(means))
    axis.annotate(
        "best mean of the five",
        xy=(x[best_index] - width / 2, means[best_index] + 0.12),
        xytext=(x[best_index] + 0.75, 13.95),
        arrowprops={"arrowstyle": "-", "color": "#888888"},
        color="#888888",
        fontsize=11,
        fontstyle="italic",
        ha="center",
    )
    figure.suptitle(
        spec["title"],
        fontsize=18,
        fontweight="bold",
        x=0.09,
        y=0.97,
        ha="left",
    )
    axis.set_title(
        "Vectorial pointing accuracy on the test split, by training configuration\n"
        f"Meter values are lateral displacement at {distance_m:.2f} m",
        fontsize=12,
        color="#555555",
        loc="left",
        pad=22,
    )
    axis.set_ylabel("direction error [mrad] (test split; lower is better)")
    axis.set_xticks(x, LABELS)
    axis.set_ylim(0.0, 15.2)
    axis.legend(loc="upper left", frameon=False)
    axis.grid(axis="y", alpha=0.32)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    output_path = spec["run_root"] / spec["output_name"]
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def main() -> None:
    """Create the ideal- and deflectometry-surface plots."""
    for spec in PLOT_SPECS:
        print(create_plot(spec))


if __name__ == "__main__":
    main()
