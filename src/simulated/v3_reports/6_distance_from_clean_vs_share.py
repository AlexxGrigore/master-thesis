"""Simulated v3 report (run from outputs/daic_v3_axis): distance from the clean calibration
against the blocked share, for every arm.

Distance = mean angle [mrad] over the clean test photos between the beam of a calibration
and the beam of the same heliostat's clean, not-modelled calibration (exact atan2 angle;
arccos is not accurate enough at these small angles). Needs the ``beams*.jsonl`` files
written by ``slurm/axis_vectors.py``. Runs that are identical to "not modelled" (nothing
flagged, ``same_as`` in run_meta) take the not-modelled beams. Removal runs left without
training photos are reported separately. Writes ../daic_v3_sim/report/distance_vs_share{,_all_arms}.{png,pdf} and distance_vs_share.md.
"""

import glob
import json
import statistics as st

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

B = {}
for f in glob.glob("beams_*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        B[(r["heliostat"], r["dataset"], r["arm"])] = np.array(r["r_pred"], float)
META = {}
for f in glob.glob("../daic_v3_sim/*/v3_sp100/*/*/run_meta.json"):
    h, _, ds, arm, _ = f.split("/")[2:]
    META[(h, ds, arm)] = json.load(open(f))


def beams(h, ds, arm):
    """Calibrated beams of one fit, following same_as; None if missing or uncalibrated."""
    m = META.get((h, ds, arm), {})
    if m.get("uncalibrated"):
        return None
    if "same_as" in m:
        arm = m["same_as"]
    return B.get((h, ds, arm))


def dist(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1000 * float(np.mean(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))))


S = ["clean", "p10", "p30", "p50", "p70", "p90", "worst"]
X = [0, 10, 30, 50, 70, 90, 100]
XL = ["0", "10", "30", "50", "70", "90", "all"]
A = [("off", "Not modelled", "#e07b39", "o"), ("flat", "Neighbours flat", "#999999", "s"),
     ("remove", "Removal", "#8e44ad", "v"), ("detect_model", "Detect + model", "#27ae60", "^"),
     ("model_all", "Modelled", "#2a6fdb", "D")]
HS = sorted({k[0] for k in META})
D = {}
for h in HS:
    ref = beams(h, "clean", "off")
    for s in S:
        for a, *_ in A:
            b = beams(h, s, a)
            if ref is not None and b is not None and not (s == "clean" and a == "off"):
                D[(h, s, a)] = dist(b, ref)
H = [h for h in HS if all((h, s, a) in D for s in S[1:6] for a, *_ in A)]
uncal = sorted(h for h in HS if META.get((h, "worst", "remove"), {}).get("uncalibrated"))


def med(a, s):
    v = [D[(h, s, a)] for h in H if (h, s, a) in D]
    return st.median(v) if v else float("nan"), len(v)


plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.titlesize": 17})


TITLE = "Shift from clean calibration"


def plot(arms, name, band_alpha, ymax=None, hs=None, note=None):
    """Median over heliostats (line) and +-1 std (band) per blocked share for the given arms.

    ``hs`` = heliostat set (default: those reaching every share); only shares every one of
    them has are drawn. ``note`` replaces the default caption.
    """
    hs = hs or H
    shares = [s for s in S if all((h, s, "model_all") in D for h in hs)]
    xs = [x for x, s in zip(X, S) if s in shares]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    n = len(arms)
    for k, (a, lab, c, mk) in enumerate(arms):
        dx = (k - (n - 1) / 2) * 1.2
        m, sd = [], []
        for s in shares:
            v = np.array([0.0 if (a == "off" and s == "clean") else D[(h, s, a)] for h in hs if (h, s, a) in D
                          or (a == "off" and s == "clean")])
            m.append(np.median(v))
            sd.append(v.std(ddof=1))
        m, sd = np.array(m), np.array(sd)
        ax.fill_between(xs, np.maximum(m - sd, 0), m + sd, color=c, alpha=band_alpha, lw=0)
        ax.plot(np.array(xs) + dx, m, "-", marker=mk, color=c, lw=3, ms=9, mec="white", mew=1.2, label=lab)
        if ymax is not None:
            for x, v in zip(xs, m):
                if v > ymax:  # off-scale median: arrow at the top edge with its value
                    # value written right of the plot area, clear of every line and band
                    ax.annotate(f"{v:.2f}", (x + dx, ymax), xytext=(x + 6, ymax * 0.9),
                                color=c, fontsize=13, fontweight="bold", ha="left", va="center",
                                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, shrinkA=2, shrinkB=0),
                                annotation_clip=False)
    ax.set_xticks(X)
    ax.set_xticklabels(XL)
    ax.set_xlabel("Blocked training photos [%]")
    ax.set_ylabel("Shift [mrad]")
    ax.set_title(TITLE, pad=12)
    ax.set_ylim(0, ymax)
    if ymax is not None:
        ax.set_xlim(right=X[-1] + 16)  # room for the off-scale value
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=min(n, 3), fontsize=14)
    fig.tight_layout()
    fig.savefig(f"../daic_v3_sim/report/{name}.pdf")
    fig.savefig(f"../daic_v3_sim/report/{name}.png", dpi=200)


ARM = {a: (a, lab, c, mk) for a, lab, c, mk in A}
plot([ARM["off"], ARM["model_all"]], "distance_vs_share", 0.15)
plot([ARM[a] for a in ("off", "flat", "remove", "detect_model", "model_all")], "distance_vs_share_all_arms", 0.07, ymax=0.4)


out = ["# Distance from the clean calibration against the blocked share (simulated v3)", "",
       "Distance = mean angle between the calibrated beam and the same heliostat's clean, not-modelled calibration, "
       "over the clean test photos [mrad]. No ground truth needed. 0 % = the arm run on clean data, i.e. the "
       f"run-to-run noise of that arm. Median over the {len(H)} heliostats that reach every share "
       f"(left out: {', '.join(sorted(set(HS) - set(H)))}; they enter the 'all' column).", "",
       "| Arm | " + " | ".join(f"{x} %" if x != "all" else "all" for x in XL) + " |", "|---|" + "---|" * len(S)]
for a, lab, *_ in A:
    cells = []
    for s in S:
        m, n = med(a, s)
        cells.append("-" if a == "off" and s == "clean" else f"{m:.3f}")
    out.append(f"| {lab} | " + " | ".join(cells) + " |")
out += ["", "## Paired against not modelled (same heliostat, same share)", "",
        "Heliostats where the arm is closer to clean than not modelled, and the Wilcoxon signed-rank p.", "",
        "| Arm | " + " | ".join(XL[1:]) + " |", "|---|" + "---|" * (len(S) - 1)]
for a, lab, *_ in A[1:]:
    cells = []
    for s in S[1:]:
        hh = [h for h in HS if (h, s, a) in D and (h, s, "off") in D]
        x, y = [D[(h, s, a)] for h in hh], [D[(h, s, "off")] for h in hh]
        diff = [u - v for u, v in zip(x, y)]
        p = wilcoxon(x, y).pvalue if any(diff) else 1.0
        cells.append(f"{sum(d < 0 for d in diff)}/{len(hh)}, p {p:.3f}")
    out.append(f"| {lab} | " + " | ".join(cells) + " |")
out += ["", f"Removal at 'all' leaves no training photos on {len(uncal)} heliostats ({', '.join(uncal)}); "
        "they are left out of that cell, and the rest keep only a few photos.", "", "![](distance_vs_share.png)"]
open("../daic_v3_sim/report/distance_vs_share.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
CTRL = ["AM38", "AX39", "BF39"]
CNOTE = "Control heliostats AM38, AX39, BF39: line = median, band = ±1 std; 'all' = 58-88 % blocked"
plot([ARM["off"], ARM["model_all"]], "distance_vs_share_controls", 0.15, hs=CTRL, note=CNOTE)
plot([ARM[a] for a in ("off", "flat", "remove", "detect_model", "model_all")], "distance_vs_share_controls_all_arms",
     0.07, ymax=0.4, hs=CTRL, note=CNOTE)
for h in CTRL:
    print(h, " | ".join(f"{s} " + " ".join(f"{a}={D[(h, s, a)]:.3f}" for a in ("off", "flat", "remove", "detect_model",
                                                                           "model_all") if (h, s, a) in D)
                        for s in S if (h, s, "model_all") in D))
