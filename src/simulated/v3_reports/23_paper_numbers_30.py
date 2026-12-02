"""Three paper numbers recomputed on the paper's 30-heliostat simulated set (the 33 DAIC v3 runs
minus AM38, AX39, BF39). Analysis only. Run from the repo root.

1. Distance from clean vs blocked share: medians per arm and share, and paired counts / Wilcoxon p
   against not modelled (same definitions as 6_distance_from_clean_vs_share.py).
2. Centroid shift per blocked-light bin (new_outputs/centroid_shift, blocked vs unblocked renders).
3. Spearman correlation of the true-error change under full blocking with the shift along the
   clean error and with the shift size (outputs/daic_v3_axis/analysis_rows.json).

Writes outputs/daic_v3_sim/report/paper_numbers_30.md.
"""

import glob
import json
import os
import pathlib
import statistics as st

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[3]
EXCL = {"AM38", "AX39", "BF39"}
OUT = ROOT / "outputs" / "daic_v3_sim" / "report" / "paper_numbers_30.md"

# ---- 1. distance from clean ----
os.chdir(ROOT / "outputs" / "daic_v3_axis")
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
XL = ["0", "10", "30", "50", "70", "90", "all"]
A = [("off", "Not modelled"), ("flat", "Neighbours flat"), ("remove", "Removal"),
     ("detect_model", "Detect + model"), ("model_all", "Modelled")]
HS = sorted({k[0] for k in META} - EXCL)
D = {}
for h in HS:
    ref = beams(h, "clean", "off")
    for s in S:
        for a, _ in A:
            b = beams(h, s, a)
            if ref is not None and b is not None and not (s == "clean" and a == "off"):
                D[(h, s, a)] = dist(b, ref)
uncal = sorted(h for h in HS if META.get((h, "worst", "remove"), {}).get("uncalibrated"))

L = ["# Paper numbers on the 30-heliostat simulated set", "",
     f"Set: the 33 DAIC v3 runs minus AM38, AX39, BF39 ({len(HS)} heliostats: {', '.join(HS)}).", "",
     "## 1. Distance from the clean calibration against the blocked share", "",
     "Distance = mean angle between the calibrated beam and the same heliostat's clean, not-modelled beam over the "
     "clean test photos [mrad]. Every cell is the median over these 30 (n in brackets where it is not 30).", "",
     "| Arm | " + " | ".join(f"{x} %" if x != "all" else "all" for x in XL) + " |", "|---|" + "---|" * len(S)]
for a, lab in A:
    cells = []
    for s in S:
        v = [D[(h, s, a)] for h in HS if (h, s, a) in D]
        if a == "off" and s == "clean":
            cells.append("-")
        else:
            cells.append(f"{st.median(v):.3f}" + ("" if len(v) == len(HS) else f" (n {len(v)})"))
    L.append(f"| {lab} | " + " | ".join(cells) + " |")
L += ["", "Paired against not modelled (same heliostat, same share): heliostats where the arm is closer to clean, "
      "Wilcoxon signed-rank p.", "", "| Arm | " + " | ".join(XL[1:]) + " |", "|---|" + "---|" * (len(S) - 1)]
for a, lab in A[1:]:
    cells = []
    for s in S[1:]:
        hh = [h for h in HS if (h, s, a) in D and (h, s, "off") in D]
        x, y = [D[(h, s, a)] for h in hh], [D[(h, s, "off")] for h in hh]
        diff = [u - v for u, v in zip(x, y)]
        p = wilcoxon(x, y).pvalue if any(diff) else 1.0
        cells.append(f"{sum(d < 0 for d in diff)}/{len(hh)}, p {p:.3f}" if p >= 0.001 else
                     f"{sum(d < 0 for d in diff)}/{len(hh)}, p < 0.001")
    L.append(f"| {lab} | " + " | ".join(cells) + " |")
ctrl = [D[(h, "clean", "model_all")] for h in HS]
L += ["", f"Removal at 'all' leaves no training photos on {', '.join(uncal)}: left out of that cell.",
      f"Control (modelled on clean data) = the 0 % cell of 'Modelled': {st.median(ctrl):.3f}.", ""]

# ---- 2. centroid shift per blocked-light bin ----
SH = ROOT / "new_outputs" / "centroid_shift"
pct, sh, nh = [], [], 0
for h in HS:
    p = SH / f"{h}.json"
    if not p.exists():
        continue
    nh += 1
    for r in json.loads(p.read_text())["rows"]:
        pct.append(r["blocked_pct"]), sh.append(r["shift_mrad"])
pct, sh = np.array(pct), np.array(sh)
BINS = ((0, 5, "< 5 %"), (5, 10, "5-10 %"), (10, 20, "10-20 %"), (20, 40, "20-40 %"), (40, 101, "> 40 %"))
L += ["## 2. Centroid shift per blocked-light bin", "",
      f"{len(sh)} blocked/unblocked render pairs, {nh} heliostats (new_outputs/centroid_shift). Shift [mrad].", "",
      "| Blocked light | n | median | 95th pct | max |", "|---|---|---|---|---|"]
for lo, hi, lab in BINS:
    v = sh[(pct >= lo) & (pct < hi)]
    L.append(f"| {lab} | {len(v)} | {np.median(v):.2f} | {np.percentile(v, 95):.2f} | {v.max():.2f} |")
L += ["", f"Overall: median {np.median(sh):.2f}, 95th pct {np.percentile(sh, 95):.2f}, max {sh.max():.2f} mrad.", ""]

# ---- 3. Spearman ----
rows = json.loads((ROOT / "outputs" / "daic_v3_axis" / "analysis_rows.json").read_text())
L += ["## 3. True-error change under full blocking vs the axis shift", "",
      "Per heliostat: change of the mean true error, clean -> all photos blocked; shift = fitted axis blocked minus "
      "clean (east, up); along = its component along the clean error vector; size = its length "
      "(outputs/daic_v3_axis/analysis_rows.json).", "",
      "| Arm | n | rho (change, along) | p | rho (change, size) | p | same on all 33: along / size |",
      "|---|---|---|---|---|---|---|"]
for a, lab in (("off", "Not modelled"), ("flat", "Neighbours flat")):
    r30 = [r for r in rows if r["a"] == a and r["h"] not in EXCL]
    r33 = [r for r in rows if r["a"] == a]
    ra = spearmanr([r["imp"] for r in r30], [r["along"] for r in r30])
    rs = spearmanr([r["imp"] for r in r30], [r["dn"] for r in r30])
    a33 = spearmanr([r["imp"] for r in r33], [r["along"] for r in r33])[0]
    s33 = spearmanr([r["imp"] for r in r33], [r["dn"] for r in r33])[0]
    L.append(f"| {lab} | {len(r30)} | {ra[0]:+.2f} | {ra[1]:.1g} | {rs[0]:+.2f} | {rs[1]:.2f} | "
             f"{a33:+.2f} / {s33:+.2f} |")
r30 = [r for r in rows if r["h"] not in EXCL]
ra, rs = spearmanr([r["imp"] for r in r30], [r["along"] for r in r30]), spearmanr([r["imp"] for r in r30],
                                                                                    [r["dn"] for r in r30])
a33 = spearmanr([r["imp"] for r in rows], [r["along"] for r in rows])[0]
s33 = spearmanr([r["imp"] for r in rows], [r["dn"] for r in rows])[0]
L.append(f"| Both arms pooled (as in the earlier 0.84 / 0.15) | {len(r30)} | {ra[0]:+.2f} | {ra[1]:.1g} | "
         f"{rs[0]:+.2f} | {rs[1]:.2f} | {a33:+.2f} / {s33:+.2f} |")
L += ["", "Note on 2: new_outputs/centroid_shift has 33 heliostats (6064 pairs); the 5624 pairs quoted in the paper "
      "are already the 30 (the figure script fig_blocking_effect_30.py uses the 30), so only the label '33 "
      "heliostats' was wrong and the bin values are unchanged."]
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
