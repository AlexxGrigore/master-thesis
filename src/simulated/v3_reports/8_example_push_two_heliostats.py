"""Real example of the blocking push (simulated v3, run from outputs/daic_v3_axis).

Presentation figure. For two heliostats at maximum blocking (every training photo
blocked) it plots, on the target plane, where three calibrations point relative to the
true beam: clean data, blocked data with blocking not modelled, and blocked data with
blocking modelled. Marker = mean pointing error over the 18 clean test photos
(sideways, up) [mrad]. Below each panel: the true error (mean angle to the true beam)
and the distance from the clean calibration (mean angle between the beams), both exact
per-photo angles. Both panels share one scale.
BC60: the push adds to the clean error; BA73: it cancels part of it.
Writes ../daic_v3_sim/report/example_push_BC60_BA73.{png,pdf}.
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})

B = {}
for f in ["beams_0.jsonl", "beams_1.jsonl", "beams_2.jsonl"]:
    for line in open(f):
        r = json.loads(line)
        B[(r["heliostat"], r["dataset"], r["arm"])] = r


def dist(a, b):
    a, b = np.array(a, float), np.array(b, float)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return 1000 * float(np.mean(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))))


GREY, ORANGE, BLUE = "#4d4d4d", "#e07b39", "#2a6fdb"
FITS = [(("clean", "off"), "Clean data", GREY, "o"),
        (("worst", "off"), "Blocked, not modelled", ORANGE, "s"),
        (("worst", "model_all"), "Blocked, modelled", BLUE, "D")]
CASES = [("BC60", "BC60: blocking adds to the error"), ("BA73", "BA73: blocking cancels part of it")]

pts = {h: {k: np.array([B[(h, *k)]["mean_east_mrad"], B[(h, *k)]["mean_up_mrad"]]) for k, *_ in FITS}
       for h, _ in CASES}
# one scale for both panels: shared half-ranges in x and y
half = np.max([np.ptp(np.vstack([np.zeros(2), *p.values()]), 0) for p in pts.values()], axis=0) / 2 + [0.1, 0.12]

fig = plt.figure(figsize=(12, 5.2))
gs = fig.add_gridspec(2, 2, height_ratios=[5, 0.8], hspace=0.22, wspace=0.25,
                      left=0.07, right=0.98, top=0.86, bottom=0.0)
for col, (h, title) in enumerate(CASES):
    ax = fig.add_subplot(gs[0, col])
    p = pts[h]
    arrow = dict(arrowstyle="-|>", lw=2.2, mutation_scale=18, shrinkA=7, shrinkB=7)
    ax.annotate("", xy=p[("clean", "off")], xytext=(0, 0), arrowprops=dict(color=GREY, alpha=0.6, **arrow))
    ax.annotate("", xy=p[("worst", "off")], xytext=p[("clean", "off")], arrowprops=dict(color=ORANGE, **arrow))
    ax.plot(0, 0, "x", color="k", ms=14, mew=3, zorder=4)
    ax.annotate("True beam", (0, 0), xytext=(10, 10), textcoords="offset points", ha="left", fontsize=12)
    for k, lab, c, mk in FITS:
        ax.plot(*p[k], mk, color=c, ms=13, mec="white", mew=1.5, label=lab, zorder=5)
    allp = np.vstack([np.zeros(2), *p.values()])
    cen = (allp.min(0) + allp.max(0)) / 2
    ax.set_xlim(cen[0] - half[0], cen[0] + half[0])
    ax.set_ylim(cen[1] - half[1], cen[1] + half[1])
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Sideways error [mrad]")
    if col == 0:
        ax.set_ylabel("Vertical error [mrad]")
    ax.set_title(title, pad=10)

    # numbers below the panel, colour-coded like the markers
    tx = fig.add_subplot(gs[1, col])
    tx.axis("off")
    ref = B[(h, "clean", "off")]["r_pred"]
    rows = [("True error", [B[(h, *k)]["true_axis_mean_mrad"] for k, *_ in FITS]),
            ("Distance from clean", [0.0, dist(B[(h, "worst", "off")]["r_pred"], ref),
                                     dist(B[(h, "worst", "model_all")]["r_pred"], ref)])]
    xs = [0.55, 0.72, 0.89]
    for r, (name, vals) in enumerate(rows):
        y = 0.75 - r * 0.45
        tx.text(0.0, y, name + " [mrad]", ha="left", va="center", fontsize=11.5)
        for i, v in enumerate(vals):
            if v is None:
                continue
            tx.text(xs[i], y, f"{v:.2f}", ha="center", va="center", fontsize=12.5,
                    color=FITS[i][2], fontweight="bold")

handles = [plt.Line2D([], [], ls="", marker=mk, color=c, ms=11, mec="white", label=lab) for _, lab, c, mk in FITS]
handles.append(plt.Line2D([], [], color=ORANGE, lw=2.2, label="Push from blocking"))
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 1.0))
fig.savefig("../daic_v3_sim/report/example_push_BC60_BA73.png", dpi=200)
fig.savefig("../daic_v3_sim/report/example_push_BC60_BA73.pdf")
