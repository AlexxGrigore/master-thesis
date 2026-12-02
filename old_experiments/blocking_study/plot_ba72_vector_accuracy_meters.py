"""Plot BA72 vectorial pointing accuracy in mrad and target-plane meters."""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = pathlib.Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "outputs" / "new_mapping_function" / "ba72_occlusion_ideal"
OUTPUT_PATH = RUN_ROOT / "ba72_vector_accuracy_mrad_meters.png"

RUNS = (
    (
        "Stage 1\n(baseline)",
        RUN_ROOT / "stage1_only" / "results.json",
        "s1_direction_mrad",
    ),
    (
        "Stage 2\nblocking OFF",
        RUN_ROOT / "stage2_arms" / "blocking_off" / "results.json",
        "s2_direction_mrad",
    ),
    (
        "Stage 2, blocking ON\nneighbours horizontal",
        RUN_ROOT
        / "stage2_arms"
        / "blocking_on_horizontal"
        / "results.json",
        "s2_direction_mrad",
    ),
    (
        "Stage 2, blocking ON\nneighbours vertical",
        RUN_ROOT
        / "stage2_arms"
        / "blocking_on_vertical"
        / "results.json",
        "s2_direction_mrad",
    ),
)


def mrad_to_target_meters(error_mrad: float, distance_m: float) -> float:
    """Convert an angular error to lateral displacement at the target plane."""
    return distance_m * np.tan(error_mrad / 1000.0)


def main() -> None:
    """Create the BA72 mean/median bar plot with meter equivalents."""
    labels = []
    means = []
    medians = []
    distance_m = None

    for label, result_path, metric_key in RUNS:
        result = json.loads(result_path.read_text())
        run_distance_m = float(result["hel_dist_m"])
        if distance_m is None:
            distance_m = run_distance_m
        elif not np.isclose(distance_m, run_distance_m):
            raise ValueError("BA72 run results use inconsistent target distances")
        values = np.asarray(result["per_sample_test"][metric_key], dtype=float)
        labels.append(label)
        means.append(float(np.mean(values)))
        medians.append(float(np.median(values)))

    if distance_m is None:
        raise RuntimeError("No BA72 results were loaded")

    means_array = np.asarray(means)
    medians_array = np.asarray(medians)
    x = np.arange(len(labels))
    width = 0.34

    figure, axis = plt.subplots(figsize=(12.4, 8.1))
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.76)
    mean_bars = axis.bar(
        x - width / 2,
        means_array,
        width,
        color="#2f7ed8",
        label="mean",
    )
    median_bars = axis.bar(
        x + width / 2,
        medians_array,
        width,
        color="#f06432",
        label="median",
    )

    for bars, values in ((mean_bars, means_array), (median_bars, medians_array)):
        for bar, value in zip(bars, values):
            meters = mrad_to_target_meters(float(value), distance_m)
            axis.annotate(
                f"{value:.3f} mrad\n({meters:.3f} m)",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11,
            )

    axis.annotate(
        "best of the four",
        xy=(x[0], min(means_array[0], medians_array[0]) + 0.015),
        xytext=(x[0] + 0.33, 0.47),
        arrowprops={"arrowstyle": "-", "color": "#888888"},
        color="#888888",
        fontsize=11,
        fontstyle="italic",
        ha="center",
    )
    figure.suptitle(
        "BA72, simulated dataset (ideal surface, all neighbours vertical)",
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
    axis.set_xticks(x, labels)
    axis.set_ylim(0.0, max(means_array.max(), medians_array.max()) + 0.13)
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
