"""Bar plot: true-axis accuracy of each Stage-2 loss, trained to convergence (overnight run).

Median over the held-out `val` samples of the angle between the learned and the true reflection
axis. Each loss is taken at the epoch budget it converged at (CONVERGENCE_RESULTS.md, written by
`overnight_convergence.py`); alignment only (Stage 1) is the grey reference.

Usage
-----
    python plot_converged_accuracy_bars.py AA30
        # -> new_outputs/AA30/noblocking_loss_study_lr_act_pc/accuracy_bars.png
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AA30"
BASE = ROOT / "new_outputs" / HELIOSTAT
SUMMARY = BASE / "noblocking_loss_study_lr_act_pc" / "CONVERGENCE_RESULTS.md"
OUT = BASE / "noblocking_loss_study_lr_act_pc" / "accuracy_bars.png"
BARS = [("stage1", "alignment\nonly", "#A6ADB8"), ("centroid", "centroid", "#3E7CA6"),
        ("contour", "upper\ncontour", "#D98E4A"), ("pixel", "pixel", "#6BA292"),
        ("projection", "projection", "#8468A8"),
        ("projection_pixel", "projection\n+ pixel", "#C0587E")]
TABLE_NAMES = {"centroid": "centroid", "upper contour": "contour", "pixel": "pixel",
               "projection": "projection", "projection + pixel": "projection_pixel"}
INK = "#2E3440"


def budgets() -> dict[str, int]:
    out = {}
    for line in SUMMARY.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells and cells[0] in TABLE_NAMES and cells[1].isdigit():
            out[TABLE_NAMES[cells[0]]] = int(cells[1])
    return out


def main() -> None:
    b = budgets()

    def methods(budget: int) -> dict:
        p = BASE / f"noblocking_loss_study_lr_act_pc_e{budget}" / "results.json"
        return json.loads(p.read_text())["methods"]

    rows = []
    for key, label, colour in BARS:
        v = np.asarray(methods(300 if key == "stage1" else b[key])[key]["axis_dir_mrad"])
        rows.append((label, colour, float(np.median(v)), float(v.max()),
                     "" if key == "stage1" else f"{b[key]} ep"))

    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 17, "axes.labelsize": 13, "figure.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#C8CDD4", "text.color": INK, "axes.labelcolor": "#4A5260",
        "xtick.color": INK, "ytick.color": "#7A8190", "xtick.labelsize": 13,
    })
    ymax = max(r[3] for r in rows) * 1.2
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    for i, (label, colour, med, mx, ep) in enumerate(rows):
        # median: solid; max: the same colour, light, next to it
        ax.bar(i - w / 2, med, width=w, color=colour, zorder=2, linewidth=0)
        ax.bar(i + w / 2, mx, width=w, color=colour, alpha=0.35, zorder=2, linewidth=0)
        ax.text(i - w / 2, med + ymax * 0.015, f"{med:.2f}", ha="center", va="bottom",
                fontsize=12.5, fontweight="semibold", color=colour)
        ax.text(i + w / 2, mx + ymax * 0.015, f"{mx:.2f}", ha="center", va="bottom",
                fontsize=11.5, color=colour)
    ax.bar(0, 0, color="#6E7684", label="median")
    ax.bar(0, 0, color="#6E7684", alpha=0.35, label="max")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=11)
    ax.axvline(0.5, color="#B4BAC4", ls=(0, (2, 4)), lw=1.6, zorder=1)
    ax.text(0.0, ymax * 0.965, "motor based", ha="center", va="center", fontsize=11.5,
            color="#7A8190")
    ax.text((len(rows) - 1 + 1) / 2, ymax * 0.965, "image based", ha="center", va="center",
            fontsize=11.5, color="#7A8190")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] + (f"\n({r[4]})" if r[4] else "") for r in rows])
    ax.set_xlim(-0.62, len(rows) - 0.38)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Error [mrad]", labelpad=10)
    ax.set_title(f"True aiming error: {HELIOSTAT}, real mirror shape, no blocking", pad=18,
                 fontweight="semibold")
    ax.grid(axis="y", color="#E6E9ED", lw=1.0, zorder=0)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.text(0.5, -0.02, "lower is better   |   median and max over 20 held-out samples; "
             "each loss trained to convergence (epochs under its name)", ha="center", va="top",
             fontsize=11, style="italic", color="#7A8190")
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT, [(r[0].replace("\n", " "), round(r[2], 2), round(r[3], 2)) for r in rows])


if __name__ == "__main__":
    main()
