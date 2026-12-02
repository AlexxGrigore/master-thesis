"""Clearer version of the score comparison: one row per photo group, one dot per photo.

Left: d_u - d_b, right: d_u - 2 d_b (cov + lopsidedness distance), 4 paper heliostats pooled.
x = (score - heliostat's simulated-unblocked median) / (its flag limit - that median), symlog.
Run from ``src``: ``python -m blocking_study.score_compare_strip``
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from blocking_study.score_compare_plot import values  # noqa: E402
from blocking_study.score_variants import OUT  # noqa: E402
from blocking_study.score_variants_report import load  # noqa: E402

GROUPS = [("sim_clean", "Simulated, unblocked", "#0072B2"),
          ("sim_blocked", "Simulated, blocked", "#E69F00"),
          ("real", "Real", "#000000"),
          ("real_shadow", "Real + random shadow", "#CC79A7"),
          ("real_worst", "Real + worst shadow", "#D55E00")]
LO, HI = -3000.0, 3000.0

rows = load()
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
for ax, (form, title) in zip(axes, [("gain", "Old score: d_u - d_b"), ("pen2", "New score: d_u - 2 d_b")]):
    v = values(rows, form)
    ax.axvspan(1, HI, color="#EEEEEE", zorder=0)
    ax.axvline(1, color="#555555", ls="--", lw=1, zorder=1)
    for y, (kind, label, col) in enumerate(GROUPS):
        x = np.clip(v[kind], LO, HI)
        yy = y + rng.uniform(-0.28, 0.28, len(x))
        ax.scatter(x, yy, s=9, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot([np.median(v[kind])] * 2, [y - 0.36, y + 0.36], color=col, lw=3, zorder=3)
        ax.text(1.02, y, f"{np.mean(v[kind] > 1) * 100:.0f} %", transform=ax.get_yaxis_transform(),
                va="center", fontsize=10, color=col, fontweight="bold")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(LO, HI)
    ax.set_title(title, fontsize=11, loc="left")
    ax.text(1.02, -0.75, "share\nflagged", transform=ax.get_yaxis_transform(), fontsize=8, color="#555555", va="center")
    ax.text(1.5, -0.75, "flagged", fontsize=8, color="#555555", va="center")
    ax.set_xlabel("Score (0 = typical simulated unblocked photo, 1 = flag limit)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
axes[0].set_yticks(range(len(GROUPS)), [g[1] for g in GROUPS])
axes[0].set_ylim(len(GROUPS) - 0.5, -0.9)
fig.text(0.01, 0.01, "One dot per photo, thick tick = median. 4 paper heliostats (BA72, BF39, AX39, AM38); "
         "values beyond +-3000 drawn at the edge.", fontsize=8, color="#555555")
fig.tight_layout(rect=(0, 0.03, 0.97, 1))
fig.savefig(OUT / "figures" / "compare_strip.png", dpi=180)
print("ok")
