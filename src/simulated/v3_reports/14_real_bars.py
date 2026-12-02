"""Real data, v3 DAIC runs (run from outputs/daic_v3_real): two presentation views.

Per heliostat: MEDIAN direction error over its test photos.
1. ``real_bars``: direction error per method as bars, mean +- 1 std over heliostats.
2. ``real_change``: per heliostat, direction error of each method minus not modelled;
   dots = heliostats, bar = median, dashed line = no change.
BC61 is left out: its calibration fails in every method (median 27 mrad).
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.titlesize": 17})
RUN = "blocking_calibration_v3"
ARMS = [("no_blocking_window_sun", "Not modelled", "#e07b39"),
        ("flat_neighbours_window_sun", "Neighbours flat", "#999999"),
        ("score_tilts", "Modelled", "#2a6fdb")]
V = {}
for f in glob.glob(f"{RUN}/*/*/run_meta.json"):
    _, arm, h, _ = f.split("/")
    V[(arm, h)] = json.load(open(f))["test_after_stage2"]["direction_mrad_median"]
EXCLUDE = {"BC61"}  # calibration fails in every method (median 27 mrad)
H = sorted(h for h in {k[1] for k in V} if all((a, h) in V for a, *_ in ARMS) and h not in EXCLUDE)
Y = np.array([[V[(a, h)] for h in H] for a, *_ in ARMS])
OUT = "../daic_v3_sim/report/"

# 1. bars
fig, ax = plt.subplots(figsize=(7.5, 5.4))
x = np.arange(len(ARMS))
m, sd = Y.mean(1), Y.std(1, ddof=1)
ax.bar(x, m, width=0.6, color=[c for *_, c in ARMS], alpha=0.85, yerr=sd, capsize=8,
       error_kw=dict(lw=1.8, ecolor="#333333"))
for i in range(len(ARMS)):
    ax.text(x[i] - 0.15, m[i] / 2, f"{m[i]:.2f}", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab, _ in ARMS])
ax.set_ylabel("Direction error [mrad]")
ax.set_title("Real data", pad=12)
ax.set_ylim(0, float((m + sd).max()) * 1.1)
ax.grid(alpha=0.2, axis="y")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "real_bars.png", dpi=200)
fig.savefig(OUT + "real_bars.pdf")

# 2. per-heliostat change vs not modelled
fig, ax = plt.subplots(figsize=(7.5, 5.4))
rng = np.random.default_rng(0)
for i, (_, lab, c) in enumerate(ARMS[1:]):
    d = Y[i + 1] - Y[0]
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=45, color=c, alpha=0.7, edgecolors="none")
    ax.hlines(np.median(d), i - 0.25, i + 0.25, color=c, lw=3.5)
ax.axhline(0, color="#555555", lw=1.4, ls="--")
ax.set_xticks([0, 1])
ax.set_xticklabels([lab for _, lab, _ in ARMS[1:]])
ax.set_xlim(-0.6, 1.6)
lim = float(np.abs(Y[1:] - Y[0]).max()) * 1.1
ax.set_ylim(-lim, lim)
ax.set_ylabel("Change vs not modelled [mrad]")
ax.set_title("Real data: direction error change", pad=12)
ax.grid(alpha=0.2, axis="y")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "real_change.png", dpi=200)
fig.savefig(OUT + "real_change.pdf")
print("heliostats", len(H), "left out", sorted(EXCLUDE))
for i, (_, lab, _) in enumerate(ARMS):
    print(lab, f"mean {Y[i].mean():.3f} std {Y[i].std(ddof=1):.3f}")
for i, (_, lab, _) in enumerate(ARMS[1:]):
    d = Y[i + 1] - Y[0]
    print(lab, f"median {np.median(d):+.3f}, range {d.min():+.3f} .. {d.max():+.3f}, n {len(d)}")
