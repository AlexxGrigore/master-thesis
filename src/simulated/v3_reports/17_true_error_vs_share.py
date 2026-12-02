"""Simulated v3 runs (run from outputs/daic_v3_sim): TRUE pointing error after calibration against
the blocked share, every arm, in the presentation style of the shift plot.

Per heliostat: median true pointing error over its clean test photos (angle between the
calibrated and the true reflected beam). Line = median over the 30 heliostats that reach every
share, band = +-1 std (mostly the spread between heliostats). Dashed line = the calibration on clean data (median over heliostats).
Removal at "all" leaves almost no training photos; its off-scale value is written beside the plot.
Writes report/true_error_vs_share_all_arms.{png,pdf}.
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.titlesize": 17})
V = {}
for f in glob.glob("*/v3_sp100/*/*/run_meta.json"):
    h, _, ds, arm, _ = f.split("/")
    V[(h, ds, arm)] = json.load(open(f))["test_after_stage2"]["true_direction_mrad_median"]
S = ["clean", "p10", "p30", "p50", "p70", "p90", "worst"]
X = np.array([0, 10, 30, 50, 70, 90, 100])
XL = ["0", "10", "30", "50", "70", "90", "all"]
A = [("off", "Not modelled", "#e07b39", "o"), ("flat", "Neighbours flat", "#999999", "s"),
     ("remove", "Removal", "#8e44ad", "v"), ("detect_model", "Detect + model", "#27ae60", "^"),
     ("model_all", "Modelled", "#2a6fdb", "D")]
H = sorted({k[0] for k in V if all((k[0], s, a) in V for s in S for a, *_ in A)})
YMAX = 1.0

fig, ax = plt.subplots(figsize=(9, 5.6))
for k, (a, lab, c, mk) in enumerate(A):
    Y = np.array([[V[(h, s, a)] for h in H] for s in S])
    m, sd = np.median(Y, 1), Y.std(1, ddof=1)
    dx = (k - 2) * 1.2
    ax.fill_between(X, np.maximum(m - sd, 0), m + sd, color=c, alpha=0.06, lw=0)
    ax.plot(X + dx, m, "-", marker=mk, color=c, lw=3, ms=9, mec="white", mew=1.2, label=lab)
    for x, v in zip(X, m):
        if v > YMAX:  # off-scale median: value right of the plot area
            ax.annotate(f"{v:.2f}", (x + dx, YMAX), xytext=(x + 6, YMAX * 0.9), color=c, fontsize=13,
                        fontweight="bold", ha="left", va="center", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, shrinkA=2, shrinkB=0))
base = np.median([V[(h, "clean", "off")] for h in H])
ax.axhline(base, color="#555555", lw=1.6, ls="--", label="Clean data")
ax.set_xticks(X)
ax.set_xticklabels(XL)
ax.set_xlim(right=X[-1] + 16)
ax.set_ylim(0, YMAX)
ax.set_xlabel("Blocked training photos [%]")
ax.set_ylabel("Error [mrad]")
ax.set_title("True pointing error", pad=12)
ax.grid(alpha=0.2)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=14)
fig.tight_layout()
fig.savefig("report/true_error_vs_share_all_arms.png", dpi=200)
fig.savefig("report/true_error_vs_share_all_arms.pdf")
print("heliostats", len(H), "clean baseline", round(base, 3))
for a, lab, *_ in A:
    Y = np.array([[V[(h, s, a)] for h in H] for s in S])
    print(f"{lab:16s}", " ".join(f"{v:.3f}" for v in np.median(Y, 1)), "| std", " ".join(f"{v:.2f}" for v in Y.std(1, ddof=1)))
