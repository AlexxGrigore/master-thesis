"""Histograms of the centroid-to-true-axis gap over the field, without blocking.

One bar chart per unit: the distribution over the 372 deflectometry heliostats of
`benchmark_split-balanced_train-50_validation-20` of each heliostat's median gap, in mrad (a
pointing error) and in cm (a distance on the target). Data from `gap_field_scan.py`, aim-at-real-
centroid mode.

Usage
-----
    python plot_gap_histograms.py      # -> new_outputs/gap_field_scan/gap_histogram_{mrad,cm}.png
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "new_outputs" / "gap_field_scan" / "summary.json"
OUT = ROOT / "new_outputs" / "gap_field_scan"

INK, MUTED, GRID = "#2E3440", "#7A8190", "#E6E9ED"
BAR = "#3E7CA6"
MODE = "real"            # aimed where the real spot was, as our datasets are built

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 16, "axes.labelsize": 13, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#C8CDD4", "text.color": INK, "axes.labelcolor": "#4A5260",
    "xtick.color": INK, "ytick.color": MUTED,
})


def histogram(values: np.ndarray, names: list[str], unit: str, xlabel: str, bin_width: float,
              stem: str) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    bins = np.arange(0, values.max() + bin_width, bin_width)
    ax.hist(values, bins=bins, color=BAR, zorder=2)
    med = float(np.median(values))
    ax.axvline(med, color="#D98E4A", lw=2.2, zorder=4)
    ax.text(med, ax.get_ylim()[1] * 0.97, f"  median {med:.2f} {unit}", color="#B8732F",
            fontsize=12.5, fontweight="semibold", va="top")

    order = np.argsort(-values)
    top = ", ".join(f"{names[i]} {values[i]:.2f}" for i in order[:3])
    ax.annotate(f"largest: {top} {unit}", xy=(values[order[0]], 1),
                xytext=(-10, 52), textcoords="offset points", ha="right", fontsize=11,
                color=MUTED, arrowprops=dict(arrowstyle="->", color="#B4BAC4", lw=1.2))

    ax.set_xlabel(xlabel)
    ax.set_ylabel("heliostats")
    ax.set_xlim(0, bins[-1])
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Centroid vs true reflection axis, {len(values)} heliostats, no blocking",
                 pad=14, fontweight="semibold")
    fig.tight_layout()
    fig.text(0.5, -0.02, "one value per heliostat: its median over ~90 real sun positions",
             ha="center", fontsize=11.5, style="italic", color=MUTED)
    p = OUT / f"{stem}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    lo, hi = values.min(), values.max()
    print(f"wrote {p}  (median {med:.2f}, range {lo:.2f}-{hi:.2f} {unit})")


def main() -> None:
    rows = [r for r in json.loads(SRC.read_text()) if r.get(MODE)]
    names = [r["heliostat"] for r in rows]
    histogram(np.array([r[MODE]["gap_mrad_median"] for r in rows]), names, "mrad",
              "centroid distance from the true axis [mrad]", 0.02, "gap_histogram_mrad")
    histogram(np.array([r[MODE]["gap_cm_median"] for r in rows]), names, "cm",
              "centroid distance from the true axis [cm]", 0.2, "gap_histogram_cm")


if __name__ == "__main__":
    main()
