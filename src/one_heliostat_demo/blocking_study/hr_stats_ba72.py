"""Statistics over all draws of the BA72 100x100 study (family ba72_hr): new_outputs/BA72/ba72_hr/RESULTS.md + plots.

Training claims: paired over draws (unit = one draw, value = median hit error over the 20 evaluation samples),
paired t-test + Wilcoxon, 95 % CI of the mean difference, Holm correction within each table.
Detection / sun / fit: pooled over draws, rates with 95 % Wilson intervals.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("BLOCKMIX_TAG", "ba72_hr")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import blockmix_ba72 as bm  # noqa: E402
import blockmix_train as bt  # noqa: E402

DRAWS = range(8)
SHARES = (10, 30, 50, 70, 90)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def table(res, comps, title) -> list[str]:
    rows = []
    for a, b, name in comps:
        ds = sorted(set(res.get(a, {})) & set(res.get(b, {})))
        if len(ds) < 3:
            continue
        x, y = np.array([res[a][d] for d in ds]), np.array([res[b][d] for d in ds])
        diff = x - y
        p = st.ttest_rel(x, y).pvalue
        w = st.wilcoxon(diff).pvalue if np.any(diff != 0) else float("nan")
        half = st.t.ppf(0.975, len(ds) - 1) * diff.std(ddof=1) / np.sqrt(len(ds))
        rows.append([name, a, b, len(ds), diff.mean(), half, p, w, int((diff < 0).sum())])
    adj = holm([r[6] for r in rows])
    out = [f"### {title}", "", "| comparison | draws | mean difference [mrad] | 95 % CI | paired t p | Holm p | "
           "Wilcoxon p | first lower in |", "|---|---|---|---|---|---|---|---|"]
    for r, pa in zip(rows, adj):
        out.append(f"| {r[0]} ({r[1]} vs {r[2]}) | {r[3]} | {r[4]:+.3f} | [{r[4] - r[5]:+.3f}, {r[4] + r[5]:+.3f}] | "
                   f"{r[6]:.4f} | {pa:.4f} | {r[7]:.4f} | {r[8]}/{r[3]} |")
    return out + [""]


def main() -> None:
    res = {}
    for path in bt.OUT_ROOT.glob("s*/*/results.json"):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    arms = json.loads((bt.OUT_ROOT / "arms.json").read_text())
    L = ["# BA72 blocking study at 100x100 x 10 rays (photos and pipeline), training 25x25 x 10, 8 draws", "",
         "3 independent neighbour tilts, sun 3-4 mrad per photo, the same nested blocked share in every split; detector "
         "= covariance shape change (sun-size direction removed), flag limit per draw from the other 7 draws' clean "
         "photos (1 % false alarms). Value per draw = median pointing error at the target over the 20 evaluation "
         "samples [mrad].", "", "## Pointing error per arm (mean over draws, per-draw values)", "",
         "| arm | mean | " + " | ".join(f"d{d}" for d in DRAWS) + " |", "|---|---|" + "---|" * len(DRAWS)]
    for a in arms:
        if a in res:
            L.append(f"| {a} {arms[a]['label']} | {np.mean(list(res[a].values())):.3f} | "
                     + " | ".join(f"{res[a][d]:.3f}" if d in res[a] else "-" for d in DRAWS) + " |")
    L += ["", "## Training statistics", ""]
    L += table(res, [(f"hB{p}", "hA", f"{p} %: blocking hurts") for p in SHARES], "R6a: blocked photos kept vs clean")
    L += table(res, [(f"hF{p}", f"hB{p}", f"{p} %: modelling helps") for p in SHARES]
               + [(f"hD{p}", f"hB{p}", f"{p} %: removal helps") for p in SHARES if p <= 50], "R6b: remedies vs kept")
    L += table(res, [(f"hF{p}", "hA", f"{p} %: modelling vs clean") for p in SHARES]
               + [(f"hD{p}", "hA", f"{p} %: removal vs clean") for p in SHARES if p <= 50], "R6c: remedies vs clean")
    L += table(res, [("hF50", "hE50", "fitted vs true neighbours"), ("hD50", "hC50", "detected vs oracle removal"),
                     ("hF50", "hD50", "modelling vs removal")], "R5: 50 % details")
    L += table(res, [("hB4", "hA", "blocking hurts"), ("hD4", "hB4", "removal helps"), ("hF4", "hB4", "fitted tilts help"),
                     ("hE4", "hB4", "true poses help"), ("hD4", "hA", "removal vs clean"),
                     ("hF4", "hA", "fitted tilts vs clean"), ("hF4", "hE4", "fitted tilts vs true poses")],
               "R7: neighbours aimed elsewhere (fit assumes tilts), 50 %")

    # detection on the datasets, pooled
    L += ["## Detection on the datasets (pooled over draws)", "", "| dataset | caught (train + selection) | 95 % CI | "
          "false alarms | 95 % CI |", "|---|---|---|---|---|"]
    for name in [f"p{p}" for p in SHARES] + ["aim50"]:
        c = b = f = n = 0
        for d in DRAWS:
            pth = bm.root(d) / "pipeline_summary.json"
            if not pth.exists():
                continue
            v = json.loads(pth.read_text())[name]
            for s in ("train", "test"):
                c, b = c + v[s]["caught"], b + v[s]["blocked"]
                f, n = f + v[s]["false_alarms"], n + v[s]["n"] - v[s]["blocked"]
        lo, hi = wilson(c, b)
        flo, fhi = wilson(f, n)
        L.append(f"| {name} | {c}/{b} ({100 * c / max(b, 1):.1f} %) | [{lo:.1f}, {hi:.1f}] | {f}/{n} "
                 f"({100 * f / max(n, 1):.1f} %) | [{flo:.1f}, {fhi:.1f}] |")
    # detection curve pooled
    curve = {}
    for d in DRAWS:
        pth = bm.root(d) / "curve_summary.json"
        if pth.exists():
            for x in json.loads(pth.read_text())["rows"]:
                k, n = curve.get(x["level"], (0, 0))
                curve[x["level"]] = (k + x["flagged"], n + x["n"])
    L += ["", "## R3: detection rate vs blocking level (train photos, pooled over draws)", "",
          "| blocked light | flagged | rate | 95 % CI |", "|---|---|---|---|"]
    for lv in sorted(curve):
        k, n = curve[lv]
        lo, hi = wilson(k, n)
        L.append(f"| {lv:.0f} % | {k}/{n} | {100 * k / max(n, 1):.1f} % | [{lo:.1f}, {hi:.1f}] |")
    # sun + fit accuracy pooled
    sun = {"clean": [], "blocked": []}
    fit = {"p90": [], "aim50": []}
    for d in DRAWS:
        R = bm.root(d)
        if not (R / "pipeline_summary.json").exists():
            continue
        for label, var, pick in (("clean", "clean", lambda t: True), ("blocked", "p90", lambda t: t["blocked"])):
            for s in ("train", "test"):
                tr = json.loads((R / var / f"truth_{s}.json").read_text())
                sc = {x["train_index"]: x for x in json.loads((R / var / f"scores_{s}.json").read_text())}
                sun[label] += [sc[t["train_index"]]["sun_fit_mrad"] - t["sun_mrad"] for t in tr if pick(t)]
        for var in fit:
            fit[var] += [(x["true_pct"], x["fit_pct"]) for x in
                         json.loads((R / var / "blocker_spec_fitted.json").read_text())["samples"] if x["truly_blocked"]]
    L += ["", "## R2: sun-size accuracy (pooled)", "", "| photos | n | median error [mrad] | 95th pct |abs error| |",
          "|---|---|---|---|"]
    for k, v in sun.items():
        v = np.array(v)
        if len(v):
            L.append(f"| {k} | {len(v)} | {np.median(v):+.3f} | {np.quantile(np.abs(v), 0.95):.3f} |")
    L += ["", "## R4: pattern recovery (pooled, flagged truly blocked photos)", "",
          "| world | n | median |error| [points] | correlation |", "|---|---|---|---|"]
    for k, v in fit.items():
        if v:
            t, f = np.array(v).T
            L.append(f"| {'3 tilts' if k == 'p90' else 'aimed elsewhere'} | {len(v)} | {np.median(np.abs(f - t)):.1f} | "
                     f"{np.corrcoef(t, f)[0, 1]:.2f} |")
    out = bt.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    def band(keys, xs, color, label, marker):
        m, h = [], []
        for k in keys:
            v = np.array(list(res.get(k, {}).values()))
            m.append(v.mean() if len(v) else np.nan)
            h.append(st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
        m, h = np.array(m), np.array(h)
        ax.plot(xs, m, marker=marker, color=color, lw=2, label=label)
        ax.fill_between(xs, m - h, m + h, color=color, alpha=0.15, lw=0)

    a = np.array(list(res.get("hA", {}).values()))
    if len(a):
        ax.axhline(a.mean(), color="#009E73", lw=2, label="clean training")
    band([f"hB{p}" for p in SHARES], SHARES, "#D55E00", "blocked photos kept", "o")
    band([f"hD{p}" for p in SHARES if p <= 50], [p for p in SHARES if p <= 50], "#CC79A7", "flagged photos removed", "s")
    band([f"hF{p}" for p in SHARES], SHARES, "#0072B2", "fitted neighbours modelled", "^")
    ax.set_xlabel("share of photos blocked (every split) [%]")
    ax.set_ylabel("pointing error [mrad], mean over draws, band = 95 % CI")
    ax.set_xticks(SHARES)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "share_curve.png", dpi=150)

    if curve:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        lv = sorted(k for k in curve if curve[k][1])
        rt = [100 * curve[k][0] / curve[k][1] for k in lv]
        ci = np.array([wilson(*curve[k]) for k in lv])
        ax.plot(lv, rt, "o-", color="#0072B2", lw=2)
        ax.fill_between(lv, ci[:, 0], ci[:, 1], color="#0072B2", alpha=0.15, lw=0)
        ax.set_xlabel("blocked light in the photo [%]")
        ax.set_ylabel("photos flagged [%] (band = 95 % CI)")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "detection_curve.png", dpi=150)


if __name__ == "__main__":
    main()
