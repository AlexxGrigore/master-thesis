"""Plot AY37 synthetic centroid accuracy in mrad and target-plane meters."""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = pathlib.Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "outputs" / "new_mapping_function" / "ay37_occlusion_ideal"
RESULTS_PATH = RUN_ROOT / "five_metric_evaluation" / "five_metric_results.json"
DISTANCE_PATH = RUN_ROOT / "stage1_only" / "results.json"
OUTPUT_PATH = RUN_ROOT / "ay37_synthetic_centroid_accuracy_mrad_meters.png"

RUN_IDS = (
    "stage1_only",
    "blocking_off",
    "blocking_on_horizontal",
    "blocking_on_vertical",
)
LABELS = (
    "Stage 1\n(baseline)",
    "Stage 2\nblocking OFF",
    "Stage 2, blocking ON\nneighbours horizontal",
    "Stage 2, blocking ON\nneighbours vertical",
)


def mrad_to_target_meters(error_mrad: float, distance_m: float) -> float:
    """Convert angular error to target-plane displacement."""
    return distance_m * np.tan(error_mrad / 1000.0)


def main() -> None:
    """Create the centroid-loss mean/median comparison plot."""
    payload = json.loads(RESULTS_PATH.read_text())
    distance_m = float(json.loads(DISTANCE_PATH.read_text())["hel_dist_m"])
    results = payload["results"]
    means = np.asarray(
        [results[run_id]["centroid_mrad"]["mean"] for run_id in RUN_IDS]
    )
    medians = np.asarray(
        [results[run_id]["centroid_mrad"]["median"] for run_id in RUN_IDS]
    )

    x = np.arange(len(LABELS))
    width = 0.34
    y_max = float(max(means.max(), medians.max())) * 1.38
    figure, axis = plt.subplots(figsize=(12.4, 8.1))
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.76)
    mean_bars = axis.bar(
        x - width / 2, means, width, color="#2f7ed8", label="mean"
    )
    median_bars = axis.bar(
        x + width / 2, medians, width, color="#f06432", label="median"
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
    callout_x = best_index - 0.8 if best_index == len(LABELS) - 1 else best_index + 0.8
    axis.annotate(
        "best mean of the four",
        xy=(x[best_index] - width / 2, means[best_index] + 0.02 * y_max),
        xytext=(callout_x, 0.91 * y_max),
        arrowprops={"arrowstyle": "-", "color": "#888888"},
        color="#888888",
        fontsize=11,
        fontstyle="italic",
        ha="center",
    )
    figure.suptitle(
        "AY37, simulated dataset (ideal surface, all neighbours vertical)",
        fontsize=18,
        fontweight="bold",
        x=0.09,
        y=0.97,
        ha="left",
    )
    axis.set_title(
        "Centroid accuracy on the test split, by training configuration\n"
        f"Meter values are lateral displacement at {distance_m:.2f} m",
        fontsize=12,
        color="#555555",
        loc="left",
        pad=22,
    )
    axis.set_ylabel("centroid error [mrad] (test split; lower is better)")
    axis.set_xticks(x, LABELS)
    axis.set_ylim(0.0, y_max)
    axis.legend(loc="upper left", frameon=False)
    axis.grid(axis="y", alpha=0.32)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.savefig(OUTPUT_PATH, dpi=180)
    plt.close(figure)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
