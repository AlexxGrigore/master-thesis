"""
Collapse the per-heliostat preprocessing sensitivity results into one summary
plot: a box plot (with every heliostat as a point) of distance-to-reference
vs. disagreement-between-methods, across heliostats.

Reads outputs already produced by preprocessing_sensitivity_check.py:
  <base_dir>/SUMMARY_ALL.md        -- per-heliostat signal/diff table

Usage
-----
  python preprocessing_sensitivity_summary_plot.py [--base-dir PATH]
"""

import argparse
import pathlib
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

_COLOR_SIGNAL = "#4c72b0"
_COLOR_DIFF = "#c44e52"


def _plain_decimal_log_axis(ax) -> None:
    fmt = FuncFormatter(lambda y, _pos: f"{y:.5f}".rstrip("0").rstrip("."))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _pos: ""))


def _parse_summary_all(path: pathlib.Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    text = path.read_text()
    rows = re.findall(r"\|\s*(\S+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*[\d]+x\s*\|", text)
    hel_ids = [r[0] for r in rows]
    signal = np.array([float(r[1]) for r in rows])
    diff = np.array([float(r[2]) for r in rows])
    return hel_ids, signal, diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Summary (min/median/mean/max) preprocessing sensitivity plot.")
    parser.add_argument(
        "--base-dir", type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[3]
        / "outputs" / "new_mapping_function" / "preprocessing_sensitivity_check",
    )
    parser.add_argument("--output", type=pathlib.Path, default=None)
    args = parser.parse_args()

    base_dir = args.base_dir
    hel_ids, signal, diff = _parse_summary_all(base_dir / "SUMMARY_ALL.md")
    n = len(hel_ids)

    rng = np.random.default_rng(0)

    def _box_with_points(ax, series: list[np.ndarray], colors: list[str], labels: list[str], log_scale: bool = False) -> None:
        bp = ax.boxplot(
            series, positions=range(len(series)), widths=0.5, showmeans=True, showfliers=False, whis=(0, 100),
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=6, zorder=4),
            medianprops=dict(color="black", linewidth=1.6),
            whiskerprops=dict(color="0.3"), capprops=dict(color="0.3"),
            patch_artist=True, zorder=3,
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
            patch.set_edgecolor(color)
        for i, (x, color) in enumerate(zip(series, colors)):
            jitter = rng.uniform(-0.12, 0.12, size=len(x))
            ax.scatter(np.full(len(x), i) + jitter, x, s=16, color=color, alpha=0.6, zorder=2, edgecolor="none")
        ax.set_xticks(range(len(series)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, len(series) - 1 + 0.6)

        # Mean labels last, once the axis limits are final, placed just above
        # each box's top whisker so they never sit on top of the data.
        top_of_box = [float(np.max(x)) for x in series]
        y_top = ax.get_ylim()[1]
        for i, x in enumerate(series):
            mean_val = float(np.mean(x))
            label_y = top_of_box[i] * 1.35 if log_scale else top_of_box[i] + y_top * 0.05
            ax.annotate(
                f"mean = {mean_val:.5f}", xy=(i, label_y),
                fontsize=9, color="black", fontweight="bold", ha="center", va="bottom",
            )
        if log_scale:
            ax.set_ylim(top=y_top * 3)
        else:
            ax.set_ylim(top=y_top * 1.18)

    plt.rcParams.update({
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    })

    fig, ax2 = plt.subplots(1, 1, figsize=(6.5, 5.2))

    ax2.set_yscale("log")
    _box_with_points(
        ax2, [signal, diff], [_COLOR_SIGNAL, _COLOR_DIFF],
        ["distance to\nreference", "disagreement\nbetween methods"],
        log_scale=True,
    )
    _plain_decimal_log_axis(ax2)
    ax2.set_ylabel("centroid distance, mrad (log scale)")
    ax2.set_title("Disagreement stays negligible")

    fig.text(
        0.5, -0.04,
        "box = interquartile range, line = median, diamond = mean, whiskers = min/max, dots = individual heliostats",
        ha="center", fontsize=9.5, color="#555555",
    )

    fig.suptitle(
        f"Does the contour loss's denoise step move the centroid? ({n} heliostats)",
        fontsize=13.5, fontweight="bold", y=1.03,
    )
    fig.tight_layout()

    output = args.output or (base_dir / "preprocessing_sensitivity_summary_stats.png")
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
