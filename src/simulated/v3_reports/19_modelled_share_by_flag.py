"""What "model all" puts into the calibration, split by the detector's verdict (simulated, 30 heliostats).

Run from the repo root. Uses the existing pass-1 fits (no new fitting, no calibration): every train
photo of the clean / random / worst pools has its fitted tilts (-> fitted blocked share, exactly what
"model all" models) and its detection score; the true blocked share comes from the dataset truth.

Two scores, both from the stored covariance distances:
* ``gain``  d_u - d_b      (the score the calibration runs used; flag limit = their run_meta value)
* ``covm3`` covm3 d_u - 2 d_b, flags from the 2026-11-23 DAIC fits of the same photos (score_variants_det30)
* ``pen2``  d_u - 2 d_b    (penalised; flag limit = 99th percentile of the heliostat's clean photos,
                            train + val + test, the same rule as run_simulated.flag_limit)
The tilts and the fitted share do not depend on the score.

Writes outputs/daic_v3_sim/report/modelled_share_by_flag_{gain,pen2}.{png,pdf} and a summary md.
"""

import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

H = ("AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 BA72 BA73 "
     "BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65").split()
FITS = "outputs/daic_2026-11-16/simulated/{h}/fits/{src}"
OUT = "outputs/daic_v3_sim/report/"
plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "axes.titlesize": 15})
C_NO, C_YES = "#2a6fdb", "#e07b39"


def score(r, form):
    return r["dist_unblocked"] - (2.0 if form == "pen2" else 1.0) * r["dist_best"]


DET30 = "new_outputs/score_variants_det30"


def covm3_flags(h):
    """(src, k) -> flagged, with covm3 d_u - 2 d_b from the 2026-11-23 DAIC fits (same photos);
    limit = 99th percentile of the heliostat's clean photos (train + val + test)."""
    import pathlib
    import sys
    sys.path.insert(0, "src")
    os.environ["SV_NAME"] = "score_variants_det30"
    import blocking_study.twin_shadow_compare as tw

    def sc(r):
        try:
            return tw.score(r, 2.0)
        except ZeroDivisionError:
            return float("nan")
    recs = {g: [json.loads(p.read_text()) for p in pathlib.Path(DET30, h, g).glob("*.json")]
            for g in ("sim_clean", "sim_blocked")}
    c = np.array([sc(r) for r in recs["sim_clean"]])
    lim = float(np.quantile(c[np.isfinite(c)], 0.99))
    out = {}
    for g in recs:
        for r in recs[g]:
            src, split, k = r["name"].split("_")
            if split == "train":
                v = sc(r)
                out[(src, int(k))] = bool(v > lim) if np.isfinite(v) else None
    return out


def collect(form):
    rows = []
    for h in H:
        clean_all = [json.load(open(f)) for f in glob.glob(FITS.format(h=h, src="clean") + "/*.json")]
        fl3 = covm3_flags(h) if form == "covm3" else None
        if form == "covm3":
            lim = None
        elif form == "gain":
            lim = json.load(open(f"outputs/daic_v3_sim/{h}/v3_sp100/p50/detect_model/run_meta.json"))["flag_limit"]
        else:
            s = [score(r, form) for r in clean_all if np.isfinite(r["score"])]
            lim = float(np.quantile(s, 0.99))
        truth = {}
        for f in glob.glob(f"datasets/simulated/{h}/truth/*.json"):
            for t in json.load(open(f)):
                truth[(t["source"], t["k"])] = t["blocked_pct"]
        for src in ("clean", "rand", "worst"):
            for f in glob.glob(FITS.format(h=h, src=src) + "/train_*.json"):
                k = int(os.path.basename(f)[6:10])
                r = json.load(open(f))
                if (src, k) not in truth or not r["tilts"] or not np.isfinite(r["score"]):
                    continue
                if fl3 is not None:
                    f3 = fl3.get((src, k))
                    if f3 is None:
                        continue
                    rows.append((truth[(src, k)], r["blocked_pct"], f3))
                else:
                    rows.append((truth[(src, k)], r["blocked_pct"], score(r, form) > lim))
    t, b, fl = (np.array(x) for x in zip(*rows))
    return t, b, fl.astype(bool)


def figure(form, t, b, fl):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    bins = np.linspace(0, 50, 51)
    for sel, lab, c in ((~fl, "Not flagged", C_NO), (fl, "Flagged", C_YES)):
        a1.hist(np.clip(b[sel], 0, 50), bins=bins, weights=np.full(sel.sum(), 100 / sel.sum()), color=c,
                alpha=0.55, label=f"{lab} ({sel.sum()})")
    a1.set_xlabel("Blocked share modelled [%]")
    a1.set_ylabel("Photos [%]")
    a1.set_title("What model all adds")
    a1.legend(frameon=False)
    a1.spines[["top", "right"]].set_visible(False)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(t))
    a2.scatter(t[order], b[order], s=6, c=np.where(fl[order], C_YES, C_NO), alpha=0.35, lw=0)
    a2.plot([0, 60], [0, 60], color="#555555", ls="--", lw=1.2)
    a2.set_xlim(-1, 60)
    a2.set_ylim(-1, 60)
    a2.set_xlabel("True blocked share [%]")
    a2.set_ylabel("Blocked share modelled [%]")
    a2.set_title("Modelled vs true")
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT + f"modelled_share_by_flag_{form}.png", dpi=200)
    fig.savefig(OUT + f"modelled_share_by_flag_{form}.pdf")
    plt.close(fig)


def table(form, t, b, fl):
    out = [f"### {form}: {dict(gain='cov, d_u - d_b', pen2='cov, d_u - 2 d_b', covm3='covm3, d_u - 2 d_b (2026-11-23 fits)')[form]}", "",
           "| photos | n | modelled median | 90 % below | modelled < 1 % | true median |", "|---|---|---|---|---|---|"]
    for lab, sel in (("not flagged", ~fl), ("  not flagged, truly < 1 %", ~fl & (t < 1)),
                     ("  not flagged, truly >= 1 % (missed)", ~fl & (t >= 1)), ("flagged", fl),
                     ("  flagged, truly < 1 % (false alarm)", fl & (t < 1))):
        if sel.sum() == 0:
            out.append(f"| {lab} | 0 | | | | |")
            continue
        out.append(f"| {lab} | {sel.sum()} | {np.median(b[sel]):.2f} % | {np.percentile(b[sel], 90):.1f} % | "
                   f"{(b[sel] < 1).mean() * 100:.0f} % | {np.median(t[sel]):.1f} % |")
    blocked = t >= 1
    out += ["", f"caught (flagged among truly >= 1 %): {fl[blocked].mean() * 100:.0f} %; "
                f"false alarms (flagged among truly < 1 %): {fl[~blocked].mean() * 100:.1f} %", ""]
    return out


md = ["# Model all: blocked share it models, by detector verdict (simulated, 30 heliostats, train photos)", "",
      "No new fitting: pass-1 fits. Modelled share = blocked share of the fitted tilts (what model all uses).", ""]
for form in ("gain", "pen2", "covm3"):
    t, b, fl = collect(form)
    figure(form, t, b, fl)
    md += table(form, t, b, fl)
open(OUT + "modelled_share_by_flag.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
