"""Plot strict FEL architecture accuracy against the Stage-1 baseline."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "Centroid mean": ("mrad_before_mean", "mrad_after_mean"),
    "Centroid median": ("mrad_before_median", "mrad_after_median"),
    "Direction mean": (
        "direction_mrad_before_mean",
        "direction_mrad_after_mean",
    ),
    "Direction median": (
        "direction_mrad_before_median",
        "direction_mrad_after_median",
    ),
}
ARCHITECTURES = {
    "encoder": "Encoder only",
    "query": "Encoder–decoder",
}
COLORS = {
    "Stage 1": "#697386",
    "Encoder only": "#e07a3f",
    "Encoder–decoder": "#2176ae",
}
MARKERS = {
    "Stage 1": "o",
    "Encoder only": "s",
    "Encoder–decoder": "D",
}


def load_results(root: Path) -> dict:
    """Load the two strict evaluations from every architecture/cohort run."""
    results: dict = {"interpolation": {}, "extrapolation": {}}
    pattern = re.compile(r"fel_real_defl_tr5_(encoder|query)_n(125|250|360)_")
    for run_dir in sorted(root.glob("fel_real_defl_tr5_*")):
        match = pattern.match(run_dir.name)
        if match is None:
            continue
        architecture, cohort_text = match.groups()
        cohort = int(cohort_text)
        for regime in results:
            paths = list(run_dir.glob(f"evaluation_test_strict_{regime}_*.json"))
            if len(paths) != 1:
                raise RuntimeError(
                    f"Expected one {regime} JSON in {run_dir}, found {len(paths)}"
                )
            payload = json.loads(paths[0].read_text())
            results[regime][(architecture, cohort)] = payload["aggregate"]
    expected = {
        (architecture, cohort)
        for architecture in ARCHITECTURES
        for cohort in (125, 250, 360)
    }
    for regime, values in results.items():
        if set(values) != expected:
            raise RuntimeError(f"Incomplete {regime} results: {set(values) ^ expected}")
    return results


def style_axis(axis: plt.Axes) -> None:
    """Apply the shared publication-style axis formatting."""
    axis.grid(axis="y", color="#d8dde6", linewidth=0.8, alpha=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_xticks([125, 250, 360])
    axis.set_xlabel("Training-cohort size (heliostats)")
    axis.tick_params(axis="x", labelbottom=True)


def plot_absolute(results: dict, destination: Path) -> None:
    """Plot absolute Stage-1 and post-FEL errors in mrad."""
    cohorts = np.array([125, 250, 360])
    figure, axes = plt.subplots(2, 4, figsize=(18, 9), sharex=True)
    for row, regime in enumerate(("interpolation", "extrapolation")):
        for column, (title, (before_key, after_key)) in enumerate(METRICS.items()):
            axis = axes[row, column]
            baseline = [
                results[regime][("encoder", cohort)][before_key]
                for cohort in cohorts
            ]
            series = {"Stage 1": baseline}
            for architecture, label in ARCHITECTURES.items():
                series[label] = [
                    results[regime][(architecture, cohort)][after_key]
                    for cohort in cohorts
                ]
            for label, values in series.items():
                axis.plot(
                    cohorts,
                    values,
                    color=COLORS[label],
                    marker=MARKERS[label],
                    linewidth=2.4,
                    markersize=6.5,
                    label=label,
                )
                for x_value, y_value in zip(cohorts, values, strict=True):
                    axis.annotate(
                        f"{y_value:.2f}",
                        (x_value, y_value),
                        xytext=(0, 7),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        color=COLORS[label],
                    )
            axis.set_title(title, fontweight="bold")
            axis.set_ylabel("Error (mrad)")
            style_axis(axis)
            if column == 0:
                label = "Interpolation\n(known heliostats)" if row == 0 else (
                    "Extrapolation\n(12 held-out heliostats)"
                )
                axis.text(
                    -0.33,
                    0.5,
                    label,
                    transform=axis.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=12,
                    fontweight="bold",
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.925),
    )
    figure.suptitle(
        "FEL accuracy on real PAINT data — deflectometry scenarios",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    figure.text(
        0.5,
        0.948,
        "Strict evaluation: train measurements as context, test sun positions as queries; lower is better",
        ha="center",
        fontsize=10,
        color="#4d5666",
    )
    figure.tight_layout(rect=(0.035, 0.03, 1, 0.885), w_pad=1.8, h_pad=2.2)
    figure.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_improvement(results: dict, destination: Path) -> None:
    """Plot percent improvement of each FEL architecture over Stage 1."""
    cohorts = np.array([125, 250, 360])
    figure, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    width = 34
    offsets = {"encoder": -width / 2, "query": width / 2}
    for row, regime in enumerate(("interpolation", "extrapolation")):
        for column, (title, (before_key, after_key)) in enumerate(METRICS.items()):
            axis = axes[row, column]
            for architecture, label in ARCHITECTURES.items():
                values = []
                for cohort in cohorts:
                    aggregate = results[regime][(architecture, cohort)]
                    improvement = 100 * (
                        aggregate[before_key] - aggregate[after_key]
                    ) / aggregate[before_key]
                    values.append(improvement)
                bars = axis.bar(
                    cohorts + offsets[architecture],
                    values,
                    width=width,
                    color=COLORS[label],
                    alpha=0.92,
                    label=label,
                )
                axis.bar_label(
                    bars,
                    labels=[f"{value:+.1f}%" for value in values],
                    padding=3,
                    fontsize=8,
                    color=COLORS[label],
                )
            axis.axhline(0, color="#697386", linewidth=1)
            axis.set_title(title, fontweight="bold")
            axis.set_ylabel("Improvement over Stage 1 (%)")
            style_axis(axis)
            if column == 0:
                label = "Interpolation\n(known heliostats)" if row == 0 else (
                    "Extrapolation\n(12 held-out heliostats)"
                )
                axis.text(
                    -0.33,
                    0.5,
                    label,
                    transform=axis.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=12,
                    fontweight="bold",
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.915),
    )
    figure.suptitle(
        "Improvement over Stage 1 — real PAINT data",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    figure.text(
        0.5,
        0.945,
        "Positive bars are better; negative bars are regressions",
        ha="center",
        fontsize=10,
        color="#4d5666",
    )
    figure.tight_layout(rect=(0.035, 0.03, 1, 0.875), w_pad=1.8, h_pad=2.2)
    figure.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_360_summary(results: dict, destination: Path) -> None:
    """Plot a concise 360-heliostat comparison for thesis presentation."""
    labels = list(METRICS)
    y_positions = np.arange(len(labels))[::-1]
    series_offsets = {"Stage 1": 0.20, "Encoder only": 0.0, "Encoder–decoder": -0.20}
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)

    for axis, regime in zip(
        axes, ("interpolation", "extrapolation"), strict=True
    ):
        aggregate_encoder = results[regime][("encoder", 360)]
        aggregate_query = results[regime][("query", 360)]
        values_by_series = {
            "Stage 1": [
                aggregate_encoder[before_key]
                for before_key, _ in METRICS.values()
            ],
            "Encoder only": [
                aggregate_encoder[after_key]
                for _, after_key in METRICS.values()
            ],
            "Encoder–decoder": [
                aggregate_query[after_key]
                for _, after_key in METRICS.values()
            ],
        }
        all_values = [value for values in values_by_series.values() for value in values]
        value_min, value_max = min(all_values), max(all_values)
        span = value_max - value_min
        axis.set_xlim(value_min - 0.13 * span, value_max + 0.20 * span)

        for y_value in y_positions:
            if y_value % 2 == 0:
                axis.axhspan(y_value - 0.45, y_value + 0.45, color="#f4f6f9")

        for label, values in values_by_series.items():
            shifted_y = y_positions + series_offsets[label]
            axis.scatter(
                values,
                shifted_y,
                s=88,
                color=COLORS[label],
                marker=MARKERS[label],
                edgecolor="white",
                linewidth=1.0,
                zorder=3,
                label=label,
            )
            for x_value, y_value in zip(values, shifted_y, strict=True):
                axis.annotate(
                    f"{x_value:.2f}",
                    (x_value, y_value),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=COLORS[label],
                )

        axis.set_yticks(y_positions, labels)
        axis.set_ylim(-0.55, len(labels) - 0.45)
        axis.grid(axis="x", color="#d8dde6", linewidth=0.8, alpha=0.9)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, labelsize=11)
        axis.set_xlabel("Error (mrad)   ← lower is better", fontsize=11)
        if regime == "interpolation":
            axis.set_title(
                "Interpolation",
                fontsize=14,
                fontweight="bold",
                pad=12,
            )
            axis.text(
                0.5,
                1.01,
                "360 known heliostats · unseen test sun positions",
                transform=axis.transAxes,
                ha="center",
                fontsize=9.5,
                color="#596273",
            )
        else:
            axis.set_title(
                "Extrapolation",
                fontsize=14,
                fontweight="bold",
                pad=12,
            )
            axis.text(
                0.5,
                1.01,
                "12 held-out heliostats · train context → test queries",
                transform=axis.transAxes,
                ha="center",
                fontsize=9.5,
                color="#596273",
            )

    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.865),
        fontsize=11,
    )
    figure.suptitle(
        "Stage 1 vs FEL architectures — 360-heliostat training cohort",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.925,
        "Real PAINT measurements · deflectometry scenarios · strict test evaluation",
        ha="center",
        fontsize=10.5,
        color="#596273",
    )
    figure.tight_layout(rect=(0.035, 0.045, 1, 0.80), w_pad=3.8)
    figure.savefig(destination, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    """Create both comparison figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(args.raw_root)
    plot_absolute(results, args.output_dir / "absolute_error_comparison.png")
    plot_improvement(results, args.output_dir / "improvement_over_stage1.png")
    plot_360_summary(results, args.output_dir / "accuracy_comparison_360.png")


if __name__ == "__main__":
    main()
