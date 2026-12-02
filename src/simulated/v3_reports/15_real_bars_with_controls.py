"""Real data, v3 DAIC runs (run from outputs/daic_v3_real): bars side by side for the blocked
set and the unblockable controls.

Per heliostat: MEDIAN direction error over its test photos; bars = mean +- 1 std over heliostats.
Left: the 30 heliostats of the simulated results, with BC61 (real calibration fails) replaced by BF39.
Right: the 10 unblockable control heliostats. Their "modelled" run found nothing to model (no
neighbour can block them), so it is the not-modelled calibration with another seed; no
neighbours-flat run exists for them. Same y-scale in both panels.
Writes ../daic_v3_sim/report/real_bars_with_controls.{png,pdf}.
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.titlesize": 17})
COL = {"Not modelled": "#e07b39", "Neighbours flat": "#999999", "Modelled": "#2a6fdb"}
CTRL = ["AA31", "AA32", "AA44", "AB27", "AB29", "AB33", "AC28", "AC31", "AC35", "AE36"]


def med(path):
    return json.load(open(path))["test_after_stage2"]["direction_mrad_median"]


blocked = {}
for lab, arm in (("Not modelled", "no_blocking_window_sun"), ("Neighbours flat", "flat_neighbours_window_sun"),
                 ("Modelled", "score_tilts")):
    blocked[lab] = {f.split("/")[2]: med(f) for f in glob.glob(f"blocking_calibration_v3/{arm}/*/run_meta.json")}
# the same 30 heliostats as the simulated results (the blocked set without AM38, AX39, BF39, which
# never reach every blocked share in simulation)
SIM30 = sorted(h for h in set.intersection(*(set(v) for v in blocked.values())) if h not in {"AM38", "AX39", "BF39"})
H = sorted([h for h in SIM30 if h != "BC61"] + ["BF39"])  # BC61 (real calibration fails, 27-39 mrad) -> BF39
panels = [
    (f"Blocked heliostats ({len(H)})", {lab: [blocked[lab][h] for h in H] for lab in blocked}),
    (f"Unblockable heliostats ({len(CTRL)})", {
        "Not modelled": [med(f"blocking_calibration_v3/no_blocking_window_sun/{h}/run_meta.json") for h in CTRL],
        "Modelled": [med(f"blocking_calibration_seed1_v3/score_tilts/{h}/run_meta.json") for h in CTRL]}),
]
top = max(np.mean(v) + np.std(v, ddof=1) for _, d in panels for v in d.values()) * 1.1

fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
for ax, (title, data) in zip(axs, panels):
    labs = list(data)
    x = np.arange(len(labs))
    m = np.array([np.mean(data[k]) for k in labs])
    sd = np.array([np.std(data[k], ddof=1) for k in labs])
    ax.bar(x, m, width=0.6, color=[COL[k] for k in labs], alpha=0.85, yerr=sd, capsize=8,
           error_kw=dict(lw=1.8, ecolor="#333333"))
    for i in range(len(labs)):
        ax.text(x[i] - 0.15, m[i] / 2, f"{m[i]:.2f}", ha="center", va="center", color="white", fontsize=16,
                fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.6, len(labs) - 0.4)
    ax.set_title(title, pad=12)
    ax.set_ylim(0, top)
    ax.grid(alpha=0.2, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Direction error [mrad]")
fig.tight_layout()
fig.savefig("../daic_v3_sim/report/real_bars_with_controls.png", dpi=200)
fig.savefig("../daic_v3_sim/report/real_bars_with_controls.pdf")
for title, data in panels:
    print(title, {k: f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" for k, v in data.items()})
