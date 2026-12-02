"""Presentation figure (run from outputs/daic_v3_sim): calibration accuracy against the
share of blocked training photos.

Accuracy = true reflection axis error after Stage 2, mean over the clean test photos
[mrad]. Line = median over the heliostats that reach every share; band = +-1 standard
deviation over the same heliostats. Arms: blocking not modelled, detect + model, model all.
Writes report/accuracy_vs_share.{png,pdf}.
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})

V = {}
for f in glob.glob("*/v3_sp100/*/*/run_meta.json"):
    h, _, ds, arm, _ = f.split("/")
    V[(h, ds, arm)] = json.load(open(f))["test_after_stage2"]["true_direction_mrad_mean"]
S = ["clean", "p10", "p30", "p50", "p70", "p90", "worst"]
X = np.array([0, 10, 30, 50, 70, 90, 100])
A = [("off", "Blocking not modelled", "#e07b39", "o", -1.5),
     ("detect_model", "Detect + model", "#27ae60", "^", 0.0),
     ("model_all", "Model all", "#2a6fdb", "D", 1.5)]
H = sorted({k[0] for k in V if all((k[0], s, a) in V for s in S for a, *_ in A)})

fig, ax = plt.subplots(figsize=(9, 5.6))
for a, lab, c, mk, dx in A:
    Y = np.array([[V[(h, s, a)] for h in H] for s in S])
    med, sd = np.median(Y, 1), Y.std(1, ddof=1)
    ax.fill_between(X, med - sd, med + sd, color=c, alpha=0.12, lw=0)
    ax.plot(X + dx, med, "-", marker=mk, color=c, lw=2.4, ms=8, mec="white", mew=1, label=lab)
ax.set_xticks(X)
ax.set_xticklabels(["0", "10", "30", "50", "70", "90", "all"])
ax.set_xlabel("Blocked training photos [%]")
ax.set_ylabel("True error after calibration [mrad]")
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
leg = ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=11)
ax.text(1.0, 1.01, f"{len(H)} heliostats, line = median, band = ±1 std", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=10, color="#666666")
fig.tight_layout()
fig.savefig("report/accuracy_vs_share.png", dpi=200)
fig.savefig("report/accuracy_vs_share.pdf")
for a, lab, *_ in A:
    Y = np.array([[V[(h, s, a)] for h in H] for s in S])
    print(f"{lab:24s} median " + " ".join(f"{m:.3f}" for m in np.median(Y, 1)) + " | std " +
          " ".join(f"{x:.3f}" for x in Y.std(1, ddof=1)))
