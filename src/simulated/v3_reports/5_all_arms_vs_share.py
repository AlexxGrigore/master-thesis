"""Simulated v3 report (run from outputs/daic_v3_sim): every arm against the blocked share.

True reflection axis error after Stage 2 (mean over the clean test photos), median over
the heliostats that reach every share. Writes report/all_arms_vs_share.{png,md}.
Removal at "all blocked" leaves (almost) no training photos, so it is listed in the
table but left off the plot.
"""

import glob
import json
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V, NF, NT = {}, {}, {}
for f in glob.glob("*/v3_sp100/*/*/run_meta.json"):
    h, _, ds, arm, _ = f.split("/")
    d = json.load(open(f))
    V[(h, ds, arm)] = d["test_after_stage2"]["true_direction_mrad_mean"]
    NF[(h, ds)] = NF.get((h, ds)) or (d.get("n_flagged") if arm == "remove" else None)
S = ["clean", "p10", "p30", "p50", "p70", "p90", "worst"]
X = [0, 10, 30, 50, 70, 90, 100]
XL = ["0", "10", "30", "50", "70", "90", "all"]
A = [("off", "Not modelled", "#e07b39", "o"), ("flat", "Neighbours flat", "#999999", "s"),
     ("remove", "Removal", "#8e44ad", "v"), ("detect_model", "Detect + model", "#27ae60", "^"),
     ("model_all", "Model all", "#2a6fdb", "D")]
H = sorted({k[0] for k in V if all((k[0], s, a) in V for s in S for a, *_ in A)})

med = {(a, s): st.median(V[(h, s, a)] for h in H) for a, *_ in A for s in S}
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for a, lab, c, mk in A:
    xs = [x for x, s in zip(X, S) if not (a == "remove" and s == "worst")]
    ys = [med[(a, s)] for s in S if not (a == "remove" and s == "worst")]
    ax.plot(xs, ys, "-", marker=mk, color=c, lw=2 if a in ("off", "model_all") else 1.2, ms=6, label=lab)
ax.set_xticks(X)
ax.set_xticklabels(XL)
ax.set_xlabel("Blocked training photos [%]")
ax.set_ylabel("True error after Stage 2 [mrad]")
ax.set_title(f"Simulated, {len(H)} heliostats, median of the mean test error\n"
             f"(removal at 'all' leaves almost no photos: median {med[('remove', 'worst')]:.1f} mrad, not shown)", fontsize=10)
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("report/all_arms_vs_share.png", dpi=160)

out = ["# All arms against the blocked share (simulated v3, true reflection axis error)", "",
       f"{len(H)} heliostats that reach every share (left out, no 70/90 % set: {', '.join(sorted({k[0] for k in V} - set(H)))}), "
       "one run each, after Stage 2. Value = median over heliostats of the mean error on the clean test photos [mrad].", "",
       "| Arm | " + " | ".join(f"{x} %" if x != "all" else "all" for x in XL) + " |", "|---|" + "---|" * len(S)]
for a, lab, *_ in A:
    out.append(f"| {lab} | " + " | ".join(f"{med[(a, s)]:.3f}" for s in S) + " |")
out += ["", "## Paired against not modelled (same heliostat, same share)", "",
        "Median difference to not modelled [mrad] and the number of heliostats where the arm is lower.", "",
        "| Arm | " + " | ".join(XL[1:]) + " |", "|---|" + "---|" * (len(S) - 1)]
for a, lab, *_ in A[1:]:
    cells = []
    for s in S[1:]:
        d = [V[(h, s, a)] - V[(h, s, "off")] for h in H]
        cells.append(f"{st.median(d):+.3f} ({sum(x < 0 for x in d)}/{len(H)})")
    out.append(f"| {lab} | " + " | ".join(cells) + " |")
out += ["", "Removal at 'all': every training photo is blocked, so detection removes all or nearly all of them "
        "and the heliostat is left (almost) uncalibrated.", "", "![](all_arms_vs_share.png)"]
open("report/all_arms_vs_share.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
