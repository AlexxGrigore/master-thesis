"""Paper figures (run from outputs/daic_v3_real): real-data direction error per method, as two
separate figures with the same y-scale.

Per heliostat: MEDIAN direction error over its test photos; bar = mean, error bar = +-1 std over
heliostats.
* ``real_bars_blocked``: the 30 heliostats of the simulated results, with BC61 (real calibration
  fails in every method, 27-39 mrad) replaced by BF39.
* ``real_bars_unblockable``: the 10 unblockable control heliostats. Their "modelled" run found
  nothing to model, so it is the not-modelled calibration with another seed; no neighbours-flat
  run exists for them.
Writes ../daic_v3_sim/report/real_bars_{blocked,unblockable}.{png,pdf}.
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9,
                     "axes.titlesize": 11, "axes.linewidth": 0.8, "pdf.fonttype": 42})
COL = {"Not modelled": "#e07b39", "Neighbours flat": "#999999", "Modelled": "#2a6fdb"}
CTRL = ["AA31", "AA32", "AA44", "AB27", "AB29", "AB33", "AC28", "AC31", "AC35", "AE36"]


def med(path):
    return json.load(open(path))["test_after_stage2"]["direction_mrad_median"]


blocked = {}
for lab, arm in (("Not modelled", "no_blocking_window_sun"), ("Neighbours flat", "flat_neighbours_window_sun"),
                 ("Modelled", "score_tilts")):
    blocked[lab] = {f.split("/")[2]: med(f) for f in glob.glob(f"blocking_calibration_v3/{arm}/*/run_meta.json")}
common = set.intersection(*(set(v) for v in blocked.values()))
H = sorted((common - {"AM38", "AX39", "BF39", "BC61"}) | {"BF39"})
figs = [
    ("real_bars_blocked", f"{len(H)} blocked heliostats", {k: [blocked[k][h] for h in H] for k in blocked}),
    ("real_bars_unblockable", f"Control: {len(CTRL)} unblockable heliostats", {
        "Not modelled": [med(f"blocking_calibration_v3/no_blocking_window_sun/{h}/run_meta.json") for h in CTRL],
        "Modelled": [med(f"blocking_calibration_seed1_v3/score_tilts/{h}/run_meta.json") for h in CTRL]}),
]
top = max(np.mean(v) + np.std(v, ddof=1) for _, _, d in figs for v in d.values()) * 1.12

for name, title, data in figs:
    labs = list(data)
    fig, ax = plt.subplots(figsize=(1.25 * len(labs) + 0.9, 2.9))
    x = np.arange(len(labs))
    m = np.array([np.mean(data[k]) for k in labs])
    sd = np.array([np.std(data[k], ddof=1) for k in labs])
    ax.bar(x, m, width=0.62, color=[COL[k] for k in labs], alpha=0.9, yerr=sd, capsize=4,
           error_kw=dict(lw=1.0, ecolor="#333333", capthick=1.0))
    for i in range(len(labs)):
        ax.text(x[i] - 0.15, m[i] / 2, f"{m[i]:.2f}", ha="center", va="center", color="white", fontsize=10,
                fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.55, len(labs) - 0.45)
    ax.set_ylim(0, top)
    ax.set_ylabel("Direction error [mrad]")
    ax.set_title(title, pad=8)
    ax.grid(alpha=0.25, axis="y", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"../daic_v3_sim/report/{name}.png", dpi=300)
    fig.savefig(f"../daic_v3_sim/report/{name}.pdf")
    plt.close(fig)
    print(name, {k: f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" for k, v in data.items()})

# combined figure with panels (a) and (b), same y-scale
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"width_ratios": [3, 2.4]})
for ax, (name, title, data), tag in zip(axs, figs, ("(a)", "(b)")):
    labs = list(data)
    x = np.arange(len(labs))
    m = np.array([np.mean(data[k]) for k in labs])
    sd = np.array([np.std(data[k], ddof=1) for k in labs])
    ax.bar(x, m, width=0.62, color=[COL[k] for k in labs], alpha=0.9, yerr=sd, capsize=4,
           error_kw=dict(lw=1.0, ecolor="#333333", capthick=1.0))
    for i in range(len(labs)):
        ax.text(x[i] - 0.15, m[i] / 2, f"{m[i]:.2f}", ha="center", va="center", color="white", fontsize=10,
                fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.55, len(labs) - 0.45)
    ax.set_ylim(0, top)
    ax.set_title(f"{tag} {title}", pad=8)
    ax.grid(alpha=0.25, axis="y", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Direction error [mrad]")
fig.tight_layout()
fig.savefig("../daic_v3_sim/report/real_bars_ab.png", dpi=300)
fig.savefig("../daic_v3_sim/report/real_bars_ab.pdf")
