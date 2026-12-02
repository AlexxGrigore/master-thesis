"""Schematic: the blocking push adds to or cancels the clean pointing error.

Two panels on the target plane. The true beam hits the cross. The clean calibration
misses by a fixed error (grey arrow). Blocking pushes the calibration further (orange
arrow, same length in both panels). The error after blocking (red, dashed) grows when the
push points along the clean error and shrinks when it points against it, while the
distance from the clean calibration (the orange arrow) is the same.
Writes outputs/daic_v3_sim/report/sketch_push_vs_bias.{png,pdf}.
"""

import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[3] / "outputs/daic_v3_sim/report"
GREY, ORANGE, RED, BLUE = "#555555", "#e07b39", "#c0392b", "#2a6fdb"

clean = np.array([1.0, 0.35])
push_len = 0.55

def rot(v, deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ v


u0 = clean / np.linalg.norm(clean)
# (title, push direction, clean-label offset, blocked-label offset)
cases = [("Push along the clean error: error grows", rot(u0, 25), (0.12, -0.08, "left", "top"), (0.1, 0.0, "left", "center")),
         ("Push against the clean error: error shrinks", rot(-u0, -25), (0.0, 0.11, "center", "bottom"),
          (-0.05, 0.1, "center", "bottom"))]

fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, (title, u, lc, lb) in zip(axs, cases):
    blocked = clean + push_len * u
    arrow = dict(arrowstyle="-|>", lw=2.2, mutation_scale=16, shrinkA=0, shrinkB=0)
    ax.annotate("", xy=clean, xytext=(0, 0), arrowprops=dict(color=GREY, **arrow))
    ax.annotate("", xy=blocked, xytext=clean, arrowprops=dict(color=ORANGE, **arrow))
    ax.plot([0, blocked[0]], [0, blocked[1]], "--", color=RED, lw=1.8, zorder=0)
    ax.plot(0, 0, "x", color="k", ms=11, mew=2.5)
    ax.plot(*clean, "o", color=GREY, ms=9)
    ax.plot(*blocked, "o", color=RED, ms=9)
    ax.text(0, -0.13, "true beam", ha="center", va="top", fontsize=9)
    ax.text(clean[0] + lc[0], clean[1] + lc[1], "clean\ncalibration", ha=lc[2], va=lc[3], fontsize=9, color=GREY)
    ax.text(blocked[0] + lb[0], blocked[1] + lb[1], "calibration\nwith blocking", ha=lb[2], va=lb[3], fontsize=9,
            color=RED)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.35, 1.85)
    ax.set_ylim(-0.45, 1.05)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#cccccc")
    ax.set_xlabel("target plane, sideways", fontsize=9)
    ax.set_ylabel("target plane, up", fontsize=9)

handles = [plt.Line2D([], [], color=GREY, lw=2.2, label="clean error (fixed per heliostat)"),
           plt.Line2D([], [], color=ORANGE, lw=2.2, label="push from blocking (same in both)"),
           plt.Line2D([], [], color=RED, lw=1.6, ls="--", label="error with blocking")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "sketch_push_vs_bias.png", dpi=200)
fig.savefig(OUT / "sketch_push_vs_bias.pdf")
print(OUT / "sketch_push_vs_bias.png")
