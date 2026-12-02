"""BC61: original vs mirrored kinematic error (THETA_SCALE=-1), same heliostat and blocking setup.
Run from the repo root. Mean pointing error over the 17 clean test photos, projected onto the
target plane (east, up) [mrad]; 0 = true beam; arrows from the true beam to each mean error.

Reads outputs/daic_v3_axis/beams_0.jsonl (original) and bc61_mirror.jsonl (mirrored).
Writes outputs/daic_v3_sim/report/bc61_mirror.{png,pdf}.
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.titlesize": 15})
FITS = (("clean", "off", "Clean data, blocking off", "#2a6fdb", "o"),
        ("worst", "off", "Blocked data, blocking off", "#e07b39", "o"),
        ("worst", "model_all", "Blocked data, model all", "#2ca02c", "D"))


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["heliostat"] == "BC61":
            out[(r["dataset"], r["arm"])] = r
    return out


runs = (("Original error", load("outputs/daic_v3_axis/beams_0.jsonl")),
        ("Mirrored error", load("outputs/daic_v3_axis/bc61_mirror.jsonl")))
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharex=True, sharey=True)
for ax, (title, R) in zip(axes, runs):
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.plot(0, 0, marker="+", ms=16, mew=2.2, color="black", zorder=5)
    for j, (ds, arm, lab, c, m) in enumerate(FITS):
        r = R[(ds, arm)]
        p = (r["mean_east_mrad"], r["mean_up_mrad"])
        ax.plot([0, p[0]], [0, p[1]], color=c, lw=2.2, zorder=3, solid_capstyle="round")
        ax.scatter(*p, s=120, color=c, marker=m, edgecolor="white", lw=1.2, zorder=4)
        # median true pointing error, listed in the empty quadrant
        right = p[0] < 0
        ax.text(0.96 if right else 0.04, 0.95 - 0.075 * j, f"{r['true_axis_median_mrad']:.2f} mrad",
                transform=ax.transAxes, color=c, fontsize=13, fontweight="bold",
                ha="right" if right else "left", va="top")
    ax.text(0.96 if right else 0.04, 0.95 - 0.075 * 3, "median true\npointing error", transform=ax.transAxes,
            color="#555555", fontsize=11, ha="right" if right else "left", va="top")
    ax.set_title(title)
    ax.set_xlabel("East error [mrad]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Up error [mrad]")
axes[0].set_xlim(-0.6, 0.6)
axes[0].set_ylim(-0.45, 0.45)
handles = [plt.Line2D([], [], ls="", marker=m, ms=10, color=c, label=lab) for _, _, lab, c, m in FITS]
handles.append(plt.Line2D([], [], ls="", marker="+", ms=13, mew=2.2, color="black", label="True beam"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=12.5)
fig.text(0.5, 0.115, "Mean error over the 17 clean test photos (line from the true beam to the mean)",
         ha="center", fontsize=12, color="#444444")
fig.suptitle("BC61: original vs mirrored kinematic error", fontsize=16)
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig("outputs/daic_v3_sim/report/bc61_mirror.png", dpi=200)
fig.savefig("outputs/daic_v3_sim/report/bc61_mirror.pdf")
print("wrote outputs/daic_v3_sim/report/bc61_mirror.png")
