"""Control group (run from outputs/daic_ctrl): 10 heliostats that no neighbour can block.

Same measure and style as 6_distance_from_clean_vs_share.py: distance [mrad] between each
arm's calibrated beam and the heliostat's clean, not-modelled calibration, mean over the
clean test photos. No photo of these heliostats can be blocked, so every blocked share is
the same clean dataset and each arm is drawn as one flat line. Detection flagged no photo,
so removal, detect + model and model all are the not-modelled calibration itself
(``same_as`` in run_meta, distance 0); only neighbours flat is a separate training run.
Writes ../daic_v3_sim/report/distance_vs_share_unblockable{,_all_arms}.{png,pdf} and .md.
"""

import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.titlesize": 17})

B = {}
for line in open("beams_ctrl.jsonl"):
    r = json.loads(line)
    B[(r["heliostat"], r["arm"])] = np.array(r["r_pred"], float)
META = {}
for f in glob.glob("outputs/simulated/*/v3_sp100/clean/*/run_meta.json"):
    p = f.split("/")
    META[(p[2], p[5])] = json.load(open(f))


def dist(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1000 * float(np.mean(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))))


A = [("off", "Not modelled", "#e07b39", "o"), ("flat", "Neighbours flat", "#999999", "s"),
     ("remove", "Removal", "#8e44ad", "v"), ("detect_model", "Detect + model", "#27ae60", "^"),
     ("model_all", "Modelled", "#2a6fdb", "D")]
H = sorted({h for h, _ in B})
D = {}
for h in H:
    for a, *_ in A:
        m = META[(h, a)]
        D[(h, a)] = 0.0 if a == "off" or m.get("same_as") == "off" else dist(B[(h, a)], B[(h, "off")])

X = [0, 10, 30, 50, 70, 90, 100]
XL = ["0", "10", "30", "50", "70", "90", "all"]
NOTE = f"{len(H)} unblockable heliostats, line = median, band = ±1 std; same clean photos at every share"


TITLE = "Unblockable heliostats"


def plot(arms, name, ymax):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    n = len(arms)
    for k, (a, lab, c, mk) in enumerate(arms):
        v = np.array([D[(h, a)] for h in H])
        m, sd = np.median(v), v.std(ddof=1)
        dx = (k - (n - 1) / 2) * 1.2
        ax.fill_between(X, max(m - sd, 0), m + sd, color=c, alpha=0.15 if n == 2 else 0.08, lw=0)
        ax.plot(np.array(X) + dx, [m] * len(X), "-", marker=mk, color=c, lw=3, ms=9, mec="white", mew=1.2,
                label=lab)
    ax.set_xticks(X)
    ax.set_xticklabels(XL)
    ax.set_xlabel("Blocked training photos [%]")
    ax.set_ylabel("Shift from clean calibration [mrad]")
    ax.set_title(TITLE, pad=12)
    ax.set_ylim(-0.01, ymax)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=min(n, 3), fontsize=14)
    fig.tight_layout()
    fig.savefig(f"../daic_v3_sim/report/{name}.pdf")
    fig.savefig(f"../daic_v3_sim/report/{name}.png", dpi=200)


ARM = {a: (a, lab, c, mk) for a, lab, c, mk in A}
# same y-range as the blocked-heliostat plots, so the two can sit side by side
plot([ARM["off"], ARM["model_all"]], "distance_vs_share_unblockable", 0.30)
plot([ARM[a] for a, *_ in A], "distance_vs_share_unblockable_all_arms", 0.40)

out = ["# Control: heliostats no neighbour can block (simulated v3 settings)", "",
       "10 heliostats with no real blocker in the blocking screen (AE36, AO32, AW38, AW41, AW44, BA39, BA61, BC71, "
       "BF54, BG38), 100x100 surface points, 10 rays, 100 + 500 epochs, no early stop. Only the clean dataset exists; "
       "every blocked share would be the same photos.", "",
       "Distance = mean angle between the arm's calibrated beam and the clean, not-modelled calibration over the clean "
       "test photos [mrad]. Detection flagged 0 photos on every heliostat, so removal, detect + model and model all are "
       "the not-modelled calibration itself (distance 0).", "",
       "| Heliostat | True error, not modelled | True error, neighbours flat | Distance, neighbours flat | "
       "Photos flagged |", "|---|---|---|---|---|"]
for h in H:
    out.append(f"| {h} | {META[(h, 'off')]['test_after_stage2']['true_direction_mrad_mean']:.3f} | "
               f"{META[(h, 'flat')]['test_after_stage2']['true_direction_mrad_mean']:.3f} | {D[(h, 'flat')]:.3f} | "
               f"{META[(h, 'remove')].get('n_flagged')} |")
v = np.array([D[(h, "flat")] for h in H])
out += ["", f"Neighbours flat: median distance {np.median(v):.3f} mrad, std {v.std(ddof=1):.3f}, max {v.max():.3f} "
        "(run-to-run noise: the blocked heliostats' arms on clean data sit at 0.04).", "",
        "![](distance_vs_share_unblockable.png)", "", "![](distance_vs_share_unblockable_all_arms.png)"]
open("../daic_v3_sim/report/distance_vs_share_unblockable.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))


# bar version (2026-11-23): one bar per arm (median over the 10 heliostats, error bar = 1 std, dots =
# heliostats). Not modelled is the reference itself (the clean calibration), so it is not drawn.
def bars():
    arms = A[1:]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    rng = np.random.default_rng(0)
    for i, (a, lab, c, _) in enumerate(arms):
        v = np.array([D[(h, a)] for h in H])
        m, sd = np.median(v), v.std(ddof=1)
        ax.bar(i, m, width=0.6, color=c, alpha=0.85, yerr=sd if sd > 0 else None, capsize=8,
               error_kw=dict(lw=1.8, ecolor="#333333"))
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=28, color="#333333", alpha=0.6, zorder=3, lw=0)
        txt = f"{m:.3f}" if m > 0 else "0\n(same as\nnot modelled)"
        ax.text(i, max(m + sd, v.max()) + 0.006, txt, ha="center", va="bottom", fontsize=13,
                fontweight="bold" if m > 0 else "normal", color="#222222" if m > 0 else "#666666")
    ax.set_xticks(range(len(arms)), [lab for _, lab, *_ in arms])
    ax.set_ylabel("Shift [mrad]")
    ax.set_title(f"Shift from clean calibration: {len(H)} unblockable heliostats", pad=12)
    ax.set_ylim(0, 0.14)
    ax.grid(alpha=0.2, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("../daic_v3_sim/report/shift_unblockable_bars.pdf")
    fig.savefig("../daic_v3_sim/report/shift_unblockable_bars.png", dpi=200)


bars()


# neighbours flat only (2026-11-23): the other arms are the not-modelled calibration itself (nothing
# flagged, nothing to model), so they are 0 by construction and are not drawn.
def flat_only():
    v = np.array([D[(h, "flat")] for h in H])
    m, sd = np.median(v), v.std(ddof=1)
    fig, ax = plt.subplots(figsize=(4.6, 5.2))
    rng = np.random.default_rng(0)
    ax.bar(0, m, width=0.55, color="#999999", alpha=0.85, yerr=sd, capsize=8, error_kw=dict(lw=1.8, ecolor="#333333"))
    ax.scatter(rng.uniform(-0.1, 0.1, len(v)), v, s=28, color="#333333", alpha=0.6, zorder=3, lw=0)
    ax.text(0, max(m + sd, v.max()) + 0.006, f"{m:.3f}", ha="center", va="bottom", fontsize=15, fontweight="bold")
    ax.set_xticks([0], ["Neighbours flat"])
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0, 0.12)
    ax.set_ylabel("Shift from clean calibration [mrad]")
    ax.set_title(f"{len(H)} unblockable heliostats", pad=12)
    ax.grid(alpha=0.2, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("../daic_v3_sim/report/shift_unblockable_flat.pdf")
    fig.savefig("../daic_v3_sim/report/shift_unblockable_flat.png", dpi=200)


flat_only()
