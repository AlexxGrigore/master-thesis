"""Presentation figure: centroid vs pixel vs pure-projection loss, on REAL data,
with each heliostat's own CALIBRATED sunshape (ideal-aim bbox-threshold method).

Three heliostats spanning the field's Stage-1 accuracy tiers (from
outputs/new_mapping_function/standard_results/standard_results.csv):
AY44 (good, ~2-3 mrad, sunshape=4.447), AN35 (medium, ~3-4 mrad, sunshape=6.702),
BA35 (poor, ~5-7 mrad, sunshape=4.344). 50/20/20 real train/val/test split.
Median direction/centroid mrad error on held-out real test samples after Stage 2.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/alexandru/Master Thesis/master-thesis/outputs/new_mapping_function/real_data_loss_comparison_calibrated_sunshape")
OUTPUT = ROOT / "real_data_loss_comparison_calibrated.png"

HELIOSTATS = [("AY44", "good tier, sunshape 4.45"), ("AN35", "medium tier, sunshape 6.70"), ("BA35", "poor tier, sunshape 4.34")]
LOSSES = [
    ("centroid", "centroid"),
    ("pixel", "pixel"),
    ("projection", "projection\n(pure)"),
]
COLORS = {
    "centroid": "#8a8a8a",
    "pixel": "#9b59b6",
    "projection\n(pure)": "#2f7f99",
}


def load(heliostat: str, cond: str) -> dict:
    path = ROOT / heliostat / cond / "results.json"
    return json.loads(path.read_text())


def main() -> None:
    raw = {h: {label: load(h, cond) for cond, label in LOSSES} for h, _ in HELIOSTATS}
    data = {h: {label: raw[h][label]["after_stage2"] for label in raw[h]} for h, _ in HELIOSTATS}
    stage1 = {h: raw[h]["centroid"]["after_stage1"] for h, _ in HELIOSTATS}

    metrics = [("direction_mrad_median", "direction error (mrad)"), ("centroid_mrad_median", "centroid error (mrad)")]
    n_loss = len(LOSSES)
    x = np.arange(n_loss)
    width = 0.6

    fig, axes = plt.subplots(len(HELIOSTATS), 2, figsize=(12, 4.2 * len(HELIOSTATS)))

    for row, (h, tier) in enumerate(HELIOSTATS):
        for col, (key, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            values = [data[h][label][key] for _, label in LOSSES]
            colors = [COLORS[label] for _, label in LOSSES]
            capped = [min(v, 8.5) for v in values]
            bars = ax.bar(x, capped, width, color=colors, edgecolor="black", linewidth=0.5)
            for bar, v in zip(bars, values):
                va = "bottom" if v <= 8.5 else "top"
                y = min(v, 8.5)
                label_txt = f"{v:.2f}" + (" (clipped)" if v > 8.5 else "")
                ax.text(bar.get_x() + bar.get_width() / 2, y + (0.08 if v <= 8.5 else -0.15),
                        label_txt, ha="center", va=va, fontsize=9)
            s1 = stage1[h][key]
            ax.axhline(s1, color="black", linestyle="--", linewidth=1.3, zorder=3)
            ax.text(
                x[-1] + width / 2 + 0.15, min(s1, 8.5), f"stage-1: {s1:.2f}",
                ha="left", va="center", fontsize=8.5, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5),
            )
            ax.set_ylim(0, 9)
            ax.set_xlim(-0.6, n_loss + 0.9)
            ax.set_xticks(x)
            ax.set_xticklabels([label for _, label in LOSSES], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{h} ({tier})\n{ylabel}", fontsize=10.5)
            else:
                ax.set_ylabel(ylabel, fontsize=11)
            if row == 0:
                ax.set_title(ylabel, fontsize=12)

    fig.suptitle(
        "Centroid vs. pixel vs. pure-projection loss on REAL data, calibrated sunshape per heliostat\n"
        "50/20/20 real train/val/test split - median error vs. observed real centroid (y-axis capped at 8.5, true values labeled)",
        fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
