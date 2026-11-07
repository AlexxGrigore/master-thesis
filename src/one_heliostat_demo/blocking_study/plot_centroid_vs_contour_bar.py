"""Bar plots: centroid loss vs upper-contour loss, with and without neighbour blocking.

Accuracy is the direction error of the TRUE reflection axis of the synthetic truth world, which is
only knowable because that world was generated from a known theta*. One bar per loss, median over
the 10 heliostats. The two figures share a y-axis so they can be shown side by side.

Usage
-----
    python plot_centroid_vs_contour_bar.py            # -> new_outputs/kr_loss_study/figures/
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
RES = ROOT / "new_outputs" / "kr_loss_study" / "true_axis_results.json"
OUT = ROOT / "new_outputs" / "kr_loss_study" / "figures"

# condition -> (title, output stem)
CASES = {
    "M3": ("True aiming error: real mirror shape, no blocking",
           "centroid_vs_contour_defl_noblocking"),
    "M0": ("True aiming error: real mirror shape and blocking",
           "centroid_vs_contour_defl_blocking"),
}
METRIC = "axis_dir_mrad"
PAIR = [("focal_spot", "centroid", "#3E7CA6"), ("contour", "upper contour", "#D98E4A"),
        ("pixel", "pixel", "#6BA292")]
S1 = ("s1_axis_dir_mrad", "alignment only", "#A6ADB8")   # motor-based, before any image loss
INK = "#2E3440"

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 18, "axes.labelsize": 14,
    "xtick.labelsize": 17, "ytick.labelsize": 13, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#C8CDD4", "text.color": INK, "axes.labelcolor": "#4A5260",
    "xtick.color": INK, "ytick.color": "#7A8190",
})


def load(condition: str) -> dict:
    by: dict = {}
    for r in json.loads(RES.read_text()):
        if r["condition"] == condition:
            by.setdefault(r["heliostat"], {})[r["loss"]] = r
    return {h: v for h, v in by.items() if all(l in v for l, _, _ in PAIR)}


def bars(condition: str) -> list[tuple[str, str, float]]:
    """Stage 1 first, then one bar per image loss: (label, colour, median over heliostats)."""
    data = load(condition)
    s1key, s1label, s1colour = S1
    out = [(s1label, s1colour,
            float(np.median([data[h][PAIR[0][0]][s1key] for h in data])))]
    out += [(label, colour, float(np.median([data[h][l][METRIC] for h in data])))
            for l, label, colour in PAIR]
    return out


def figure(condition: str, title: str, stem: str, ymax: float) -> None:
    rows = bars(condition)

    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for i, (label, colour, med) in enumerate(rows):
        ax.bar(i, med, width=0.52, color=colour, zorder=2, linewidth=0)
        ax.text(i, med + ymax * 0.02, f"{med:.2f}", ha="center", va="bottom",
                fontsize=18, fontweight="semibold", color=colour)

    # the motor-based solution stands apart from the three image-based ones
    ax.axvline(0.5, color="#B4BAC4", ls=(0, (2, 4)), lw=1.6, zorder=1)
    ax.text(0.0, ymax * 0.965, "motor based", ha="center", va="center", fontsize=12.5,
            color="#7A8190")
    ax.text((len(rows) + 0.0) / 2, ymax * 0.965, "image based", ha="center", va="center",
            fontsize=12.5, color="#7A8190")

    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([lbl for lbl, _, _ in rows])
    ax.set_xlim(-0.62, len(rows) - 0.38)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Error [mrad]", labelpad=10)
    ax.set_title(title, pad=18, fontweight="semibold")
    ax.grid(axis="y", color="#E6E9ED", lw=1.0, zorder=0)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.text(0.5, -0.015, "lower is better", ha="center", va="top", fontsize=12.5,
             style="italic", color="#7A8190")
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{stem}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p, f"({len(load(condition))} heliostats, "
                      f"medians {[(lbl, round(m, 3)) for lbl, _, m in rows]})")


def main() -> None:
    ymax = max(m for c in CASES for _, _, m in bars(c)) * 1.22
    for condition, (title, stem) in CASES.items():
        figure(condition, title, stem, ymax)


if __name__ == "__main__":
    main()
