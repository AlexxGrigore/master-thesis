"""Simulated v3 runs judged with the DIRECTION error (run from outputs/daic_v3_sim).

The direction error is the only accuracy measure available on real data (centroid-referenced:
the angle between the predicted beam and the beam through the measured spot centroid). This
script redraws the simulated results through that lens, to see whether the effect of blocking
and of modelling it would be visible there.

1. ``direction_accuracy_vs_share``: direction error after calibration against the blocked
   share, median over heliostats (line) and +-1 std (band).
2. ``direction_change_vs_share``: change in direction error relative to the same heliostat's
   clean, not-modelled calibration (signed; 0 = the clean value), median and +-1 std.

Arms: not modelled, detect + model, model all. 30 heliostats that reach every share.
Writes ../daic_v3_sim/report/direction_{accuracy,change}_vs_share.{png,pdf} (run from outputs/daic_v3_sim).
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})

DIR, TRUE = {}, {}
for f in glob.glob("*/v3_sp100/*/*/run_meta.json"):
    h, _, ds, arm, _ = f.split("/")
    t = json.load(open(f))["test_after_stage2"]
    DIR[(h, ds, arm)] = t["direction_mrad_mean"]
    TRUE[(h, ds, arm)] = t["true_direction_mrad_mean"]
S = ["clean", "p10", "p30", "p50", "p70", "p90", "worst"]
X = np.array([0, 10, 30, 50, 70, 90, 100])
XL = ["0", "10", "30", "50", "70", "90", "all"]
A = [("off", "Blocking not modelled", "#e07b39", "o"), ("detect_model", "Detect + model", "#27ae60", "^"),
     ("model_all", "Model all", "#2a6fdb", "D")]
H = sorted({k[0] for k in DIR if all((k[0], s, a) in DIR for s in S for a, *_ in A)})
BANNER = "Simulated data judged with the DIRECTION error (as on real data), NOT the true pointing error"


def plot(values, ylabel, name, zero_line):
    fig, ax = plt.subplots(figsize=(9, 5.9))
    for k, (a, lab, c, mk) in enumerate(A):
        Y = np.array([[values(h, s, a) for h in H] for s in S])
        m, sd = np.median(Y, 1), Y.std(1, ddof=1)
        ax.fill_between(X, m - sd, m + sd, color=c, alpha=0.12, lw=0)
        ax.plot(X + (k - 1) * 1.2, m, "-", marker=mk, color=c, lw=2.4, ms=8, mec="white", mew=1, label=lab)
    if zero_line:
        ax.axhline(0, color="#555555", lw=1, ls="--")
    else:
        ax.set_ylim(bottom=0)
    ax.set_xticks(X)
    ax.set_xticklabels(XL)
    ax.set_xlabel("Blocked training photos [%]")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=11)
    fig.suptitle(BANNER, fontsize=11.5, color="#b03a2e", fontweight="bold", y=0.985)
    ax.set_title(f"{len(H)} heliostats, line = median, band = ±1 std", fontsize=10, color="#666666", loc="right")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(f"report/{name}.png", dpi=200)
    fig.savefig(f"report/{name}.pdf")
    for k, (a, lab, *_) in enumerate(A):
        Y = np.array([[values(h, s, a) for h in H] for s in S])
        print(f"{name:28s} {lab:22s} median " + " ".join(f"{v:+.3f}" for v in np.median(Y, 1)) +
              " | std " + " ".join(f"{v:.3f}" for v in Y.std(1, ddof=1)))


plot(lambda h, s, a: DIR[(h, s, a)], "Direction error after calibration [mrad]", "direction_accuracy_vs_share", False)
plot(lambda h, s, a: DIR[(h, s, a)] - DIR[(h, "clean", "off")],
     "Direction error minus clean calibration's [mrad]", "direction_change_vs_share", True)

# for the text: the same change in the true pointing error, and how the two relate
for lab, M in (("true pointing error", TRUE), ("direction error", DIR)):
    d = [M[(h, "worst", "off")] - M[(h, "clean", "off")] for h in H]
    dm = [M[(h, "worst", "model_all")] - M[(h, "clean", "off")] for h in H]
    print(f"{lab:20s} all blocked, change vs clean: not modelled median {np.median(d):+.3f} "
          f"(|.| {np.median(np.abs(d)):.3f}), model all median {np.median(dm):+.3f} (|.| {np.median(np.abs(dm)):.3f})")
