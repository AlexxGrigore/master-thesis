"""Presentation figure: centroid vs contour vs projection vs hybrid, all three heliostats.

Simulated dataset has blocking activated; during training blocking was not
used (blocked_*_orientation configs). Median direction/centroid mrad error
on held-out test samples, evaluated against the TRUE unblocked ground truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/alexandru/Master Thesis/master-thesis/new_outputs")
OUTPUT = ROOT / "loss_comparison_all3.png"

HELIOSTATS = ["BA72", "BE25", "AY36"]
LOSSES = [
    ("blocked_orientation", "centroid"),
    ("blocked_contour_orientation", "contour"),
    ("blocked_projection_orientation", "projection\n(blended)"),
    ("blocked_projection_pure_orientation", "projection\n(pure)"),
]
COLORS = {
    "centroid": "#8a8a8a",
    "contour": "#f96d6d",
    "projection\n(blended)": "#54c6eb",
    "projection\n(pure)": "#2f7f99",
    "hybrid": "#f9b233",
}


def load(heliostat: str, cond: str) -> dict:
    path = ROOT / heliostat / "paired_centroid_50" / cond / "results.json"
    return json.loads(path.read_text())


def main() -> None:
    raw = {h: {label: load(h, cond) for cond, label in LOSSES} for h in HELIOSTATS}
    data = {h: {label: raw[h][label]["after_stage2"] for label in raw[h]} for h in HELIOSTATS}
    stage1 = {h: raw[h]["centroid"]["after_stage1"] for h in HELIOSTATS}

    metrics = [("direction_mrad_median", "direction error (mrad)"), ("centroid_mrad_median", "centroid error (mrad)")]
    n_loss = len(LOSSES)
    x = np.arange(n_loss)
    width = 0.6

    fig, axes = plt.subplots(len(HELIOSTATS), 2, figsize=(12, 4 * len(HELIOSTATS)))

    for row, h in enumerate(HELIOSTATS):
        for col, (key, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            values = [data[h][label][key] for _, label in LOSSES]
            colors = [COLORS[label] for _, label in LOSSES]
            bars = ax.bar(x, values, width, color=colors, edgecolor="black", linewidth=0.5)
            for bar, v in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
            s1 = stage1[h][key]
            ax.axhline(s1, color="black", linestyle="--", linewidth=1.3, zorder=3)
            ax.text(
                x[-1] + width / 2 + 0.15, s1, f"stage-1: {s1:.2f}",
                ha="left", va="center", fontsize=8.5, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5),
            )
            ax.set_xlim(-0.6, n_loss + 0.9)
            ax.set_xticks(x)
            ax.set_xticklabels([label for _, label in LOSSES], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{h}\n{ylabel}", fontsize=11)
            else:
                ax.set_ylabel(ylabel, fontsize=11)
            if row == 0:
                ax.set_title(ylabel, fontsize=12)

    fig.suptitle(
        "Centroid vs. contour vs. projection loss (blended 0.7/0.3 vs. pure CDF-only), per heliostat\n"
        "(blocking in data, not used in training) - median error vs. true unblocked ground truth",
        fontsize=13.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
