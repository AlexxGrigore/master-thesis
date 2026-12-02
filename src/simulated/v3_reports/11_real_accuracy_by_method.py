"""Real data, v3 DAIC runs (run from outputs/daic_v3_real): calibration accuracy per method.

Direction error after Stage 2 (mean over the test photos, mrad) for the three real-data arms:
blocking not modelled, neighbours flat, and blocking modelled (neighbour tilts fitted per photo).
Dots = heliostats (grey lines join the same heliostat), bar = mean +- 1 std over heliostats.
Heliostats whose calibration fails in every arm (not-modelled error >= 5 mrad) are left out and
listed in the caption. Writes ../daic_v3_sim/report/real_accuracy_by_method.{png,pdf}.
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.titlesize": 17})

RUN = "blocking_calibration_v3"
ARMS = [("no_blocking_window_sun", "Not modelled", "#e07b39"),
        ("flat_neighbours_window_sun", "Neighbours flat", "#999999"),
        ("score_tilts", "Modelled", "#2a6fdb")]
V = {}
for f in glob.glob(f"{RUN}/*/*/run_meta.json"):
    _, arm, h, _ = f.split("/")
    V[(arm, h)] = json.load(open(f))["test_after_stage2"]["direction_mrad_mean"]
H = sorted(h for h in {k[1] for k in V} if all((a, h) in V for a, *_ in ARMS))
failed = [h for h in H if V[(ARMS[0][0], h)] >= 5]
H = [h for h in H if h not in failed]
Y = np.array([[V[(a, h)] for h in H] for a, *_ in ARMS])

fig, ax = plt.subplots(figsize=(7.5, 5.6))
x = np.arange(len(ARMS))
rng = np.random.default_rng(0)
jit = rng.uniform(-0.08, 0.08, len(H))
for j in range(len(H)):
    ax.plot(x + jit[j], Y[:, j], "-", color="#cccccc", lw=0.8, zorder=1)
for i, (_, lab, c) in enumerate(ARMS):
    ax.scatter(x[i] + jit, Y[i], s=28, color=c, alpha=0.55, edgecolors="none", zorder=2)
    m, sd = Y[i].mean(), Y[i].std(ddof=1)
    ax.errorbar(x[i] + 0.28, m, yerr=sd, fmt="o", color=c, ms=10, mec="white", mew=1.2, capsize=6, lw=2.2, zorder=3)
    ax.annotate(f"{m:.2f}\n± {sd:.2f}", (x[i] + 0.28, m), xytext=(10, 0), textcoords="offset points",
                ha="left", va="center", fontsize=13, color=c, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab, _ in ARMS])
ax.set_xlim(-0.5, len(ARMS) - 0.15)
ax.set_ylim(bottom=0)
ax.set_ylabel("Direction error [mrad]")
ax.grid(alpha=0.25, axis="y")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Real data", pad=12)
fig.tight_layout()
fig.savefig("../daic_v3_sim/report/real_accuracy_by_method.png", dpi=200)
fig.savefig("../daic_v3_sim/report/real_accuracy_by_method.pdf")
for i, (_, lab, _) in enumerate(ARMS):
    print(lab.replace("\n", " "), f"mean {Y[i].mean():.3f} std {Y[i].std(ddof=1):.3f} median {np.median(Y[i]):.3f}")
