"""Presentation figure (run from outputs/daic_v3_axis): the same simulated calibrations seen
through two lenses.

Left: what the real-data metric sees. DIRECTION error after calibration (calibrated beam vs the
line to the measured spot centroid); dashed line = the clean calibration's direction error.
Right: what happens to the calibration. Distance from the clean calibration (angle between the
two calibrated beams), the measure of the blocking-induced shift.
Both on the clean test photos, mean per heliostat; line = median over the 30 heliostats that
reach every share, band = +-1 std.
Writes ../daic_v3_sim/report/two_lenses.{png,pdf}.
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.titlesize": 14})

B = {}
for f in glob.glob("beams_*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        B[(r["heliostat"], r["dataset"], r["arm"])] = np.array(r["r_pred"], float)
META, DIR = {}, {}
for f in glob.glob("../daic_v3_sim/*/v3_sp100/*/*/run_meta.json"):
    h, _, ds, arm, _ = f.split("/")[2:]
    m = json.load(open(f))
    META[(h, ds, arm)] = m
    DIR[(h, ds, arm)] = m["test_after_stage2"]["direction_mrad_mean"]


def beams(h, ds, arm):
    m = META.get((h, ds, arm), {})
    return B.get((h, ds, m.get("same_as") or arm))


def dist(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1000 * float(np.mean(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))))


S = ["clean", "p10", "p30", "p50", "p70", "p90", "worst"]
X = np.array([0, 10, 30, 50, 70, 90, 100])
XL = ["0", "10", "30", "50", "70", "90", "all"]
A = [("off", "Not modelled", "#e07b39", "o"), ("model_all", "Modelled", "#2a6fdb", "D")]
H = sorted({k[0] for k in META if all((k[0], s, a) in DIR and beams(k[0], s, a) is not None for s in S for a, *_ in A)})

lens = {
    "dir": lambda h, s, a: DIR[(h, s, a)],
    "dist": lambda h, s, a: 0.0 if (s == "clean" and a == "off") else dist(beams(h, s, a), beams(h, "clean", "off")),
}
plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.titlesize": 17})
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
titles = {"dir": "Direction error", "dist": "Shift in true pointing error"}
subs = {"dir": "", "dist": "away from the clean calibration"}
for ax, key in zip(axs, ("dir", "dist")):
    for k, (a, lab, c, mk) in enumerate(A):
        Y = np.array([[lens[key](h, s, a) for h in H] for s in S])
        m, sd = np.median(Y, 1), Y.std(1, ddof=1)
        ax.fill_between(X, np.maximum(m - sd, 0), m + sd, color=c, alpha=0.12, lw=0)
        ax.plot(X + (k - 0.5) * 1.5, m, "-", marker=mk, color=c, lw=3, ms=9, mec="white", mew=1.2, label=lab)
    if key == "dir":  # baseline: the calibration on clean data (median over heliostats)
        base = np.median([DIR[(h, "clean", "off")] for h in H])
        ax.axhline(base, color="#555555", lw=1.6, ls="--", label="Clean data")
        ax.set_ylim(0, 0.6)
    else:
        ax.set_ylim(0, 0.32)
    ax.set_xticks(X)
    ax.set_xticklabels(XL)
    ax.set_xlabel("Blocked training photos [%]")
    ax.set_ylabel("mrad")
    ax.set_title(titles[key], pad=30)
    ax.text(0.5, 1.025, subs[key], transform=ax.transAxes, ha="center", fontsize=13, color="#666666")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=14)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("../daic_v3_sim/report/two_lenses.png", dpi=200)
fig.savefig("../daic_v3_sim/report/two_lenses.pdf")
for key in ("dir", "dist"):
    for a, lab, *_ in A:
        Y = np.array([[lens[key](h, s, a) for h in H] for s in S])
        print(key, lab, " ".join(f"{v:+.3f}" for v in np.median(Y, 1)))
