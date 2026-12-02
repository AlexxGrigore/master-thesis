"""Aggregation report of simulated pass 2: blocking cost and the four blocking arms vs ``off``.

Reads the downloaded result tree (no training, no ray tracing) and writes plots, CSV tables
and ``report.md`` into ``<root>/report/``.

Input layout (as on the umbrella share)::

    <root>/simulated/<id>/<dataset>/<arm>/run_meta.json     calibration result of one arm
    <root>/simulated_truth/<id>/truth/<dataset>.json        blocked share of every train photo

Headline metric: true direction error (fitted vs true reflected beam), median over the
heliostat's held-out test photos; centroid error is reported as a secondary metric.
Every comparison is paired per heliostat (same heliostat, same test photos) and tested with
the Wilcoxon signed-rank test.

Usage (from ``src/``)::

    python -m simulated.report ../outputs/daic_2026-11-16
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import spearmanr, wilcoxon

ARMS = ("off", "flat", "remove", "detect_model", "model_all")
BLOCKED = ("p10", "p30", "p50", "p70", "p90", "worst")
SKIP_DIRS = {"test", "timing"}  # old tag folders, not part of the run
# Okabe-Ito, colour-blind safe; off is the grey reference
COLOURS = {"off": "#7f7f7f", "flat": "#0072B2", "remove": "#D55E00",
           "detect_model": "#009E73", "model_all": "#E69F00"}
METRICS = {"true_direction": "true_direction_mrad_median", "centroid": "centroid_mrad_median"}
N_BOOT = 5000
RNG = np.random.default_rng(0)


def load(root: pathlib.Path) -> dict:
    """Collect every arm result and the truth summary per (heliostat, dataset)."""
    rows: dict[tuple[str, str], dict] = {}
    for meta in sorted((root / "simulated").glob("*/*/*/run_meta.json")):
        arm, ds, hid = meta.parent.name, meta.parent.parent.name, meta.parent.parent.parent.name
        if hid in SKIP_DIRS or arm not in ARMS:
            continue
        m = json.loads(meta.read_text())
        test = m.get("test_after_stage2") or {}
        r = rows.setdefault((hid, ds), {"hid": hid, "dataset": ds})
        for name, key in METRICS.items():
            r[f"{arm}:{name}"] = test.get(key)
        if arm == "off":
            for k in ("n_flagged", "n_truly_blocked", "n_caught"):
                r[k] = m.get(k)
        if arm == "remove" and "uncalibrated" in m:
            r["remove_uncalibrated"] = True
    for (hid, ds), r in rows.items():
        t = root / "simulated_truth" / hid / "truth" / f"{ds}.json"
        if t.exists():
            photos = json.loads(t.read_text())
            pct = np.array([p.get("blocked_pct", 0.0) if p.get("blocked") else 0.0 for p in photos])
            r["n_train"] = len(photos)
            r["mean_blocked_pct_all"] = float(pct.mean()) if len(pct) else 0.0
            r["mean_blocked_pct_blocked"] = float(pct[pct > 0].mean()) if (pct > 0).any() else 0.0
    return rows


def paired(rows: dict, ds: str, a: str, b: str, metric: str, ds_b: str | None = None,
           exclude_uncal: bool = False) -> np.ndarray:
    """a(ds) - b(ds_b) per heliostat with both values present."""
    ds_b = ds_b or ds
    out = []
    for (hid, d), r in rows.items():
        if d != ds:
            continue
        if exclude_uncal and r.get("remove_uncalibrated"):
            continue
        rb = rows.get((hid, ds_b), {})
        x, y = r.get(f"{a}:{metric}"), rb.get(f"{b}:{metric}")
        if x is not None and y is not None:
            out.append(x - y)
    return np.array(out)


def summarise(d: np.ndarray) -> dict:
    """Median, bootstrap 95 % CI of the median, mean, share improved, Wilcoxon p."""
    if len(d) == 0:
        return {"n": 0}
    boots = np.median(RNG.choice(d, (N_BOOT, len(d))), axis=1)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return {"n": len(d), "median": float(np.median(d)), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "mean": float(d.mean()),
            "n_lower": int((d < 0).sum()), "n_higher": int((d > 0).sum()), "p": float(p)}


def holm(ps: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (family = the dict)."""
    keys = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return out


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def level(rows: dict, ds: str, arm: str, metric: str) -> np.ndarray:
    return np.array([r[f"{arm}:{metric}"] for (h, d), r in rows.items()
                     if d == ds and r.get(f"{arm}:{metric}") is not None])


def plot_cost(cost: dict, out: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(BLOCKED))
    med = [cost[d]["median"] for d in BLOCKED]
    err = [[cost[d]["median"] - cost[d]["lo"] for d in BLOCKED],
           [cost[d]["hi"] - cost[d]["median"] for d in BLOCKED]]
    ax.axhline(0, color="#bbbbbb", lw=1)
    ax.errorbar(x, med, yerr=err, fmt="o", color="#333333", ms=8, capsize=4, lw=2)
    for i, d in enumerate(BLOCKED):
        ax.annotate(f"p={fmt_p(cost[d]['p'])}\nn={cost[d]['n']}", (i, cost[d]["hi"]),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#555555")
    ax.set_xticks(x, BLOCKED)
    ax.set_ylim(top=max(cost[d]["hi"] for d in BLOCKED) + 0.04)
    ax.set_xlabel("dataset (share of train photos blocked)")
    ax.set_ylabel("off minus clean [mrad]")
    ax.set_title("Cost of blocking, true direction error (median, 95 % CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_arms(eff: dict, out: pathlib.Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    arms = ARMS[1:]
    x = np.arange(len(BLOCKED))
    w = 0.18
    ax.axhline(0, color="#bbbbbb", lw=1)
    for j, a in enumerate(arms):
        xs = x + (j - 1.5) * w
        med = np.array([eff[(d, a)]["median"] for d in BLOCKED])
        lo = np.array([eff[(d, a)]["lo"] for d in BLOCKED])
        hi = np.array([eff[(d, a)]["hi"] for d in BLOCKED])
        ax.errorbar(xs, med, yerr=[med - lo, hi - med], fmt="o", ms=7, capsize=3, lw=1.8,
                    color=COLOURS[a], label=a)
        for xi, d in zip(xs, BLOCKED):
            if eff[(d, a)]["p"] < 0.05:
                ax.annotate("*", (xi, eff[(d, a)]["hi"]), textcoords="offset points", xytext=(0, 1),
                            ha="center", fontsize=12, color=COLOURS[a])
    ax.set_xticks(x, BLOCKED)
    ax.set_xlabel("dataset (share of train photos blocked)")
    ax.set_ylabel("arm minus off [mrad]  (below 0 = better)")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_cost_vs_amount(rows: dict, out: pathlib.Path) -> tuple[float, float]:
    xs, ys = [], []
    for (hid, d), r in rows.items():
        if d != "worst":
            continue
        c = rows.get((hid, "clean"), {}).get("off:true_direction")
        if r.get("off:true_direction") is None or c is None or "mean_blocked_pct_all" not in r:
            continue
        xs.append(r["mean_blocked_pct_all"])
        ys.append(r["off:true_direction"] - c)
    xs, ys = np.array(xs), np.array(ys)
    rho, p = spearmanr(xs, ys)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axhline(0, color="#bbbbbb", lw=1)
    ax.scatter(xs, ys, s=14, color="#0072B2", alpha=0.6, edgecolor="none")
    ax.set_xlabel("mean light lost per train photo, worst [%]")
    ax.set_ylabel("off(worst) minus off(clean) [mrad]")
    ax.set_title(f"Blocking cost vs amount, worst  (Spearman {rho:.2f}, p={fmt_p(p)})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(ls="--", lw=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return float(rho), float(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=pathlib.Path)
    args = ap.parse_args()
    root = args.root.resolve()
    out = root / "report"
    out.mkdir(exist_ok=True)
    rows = load(root)

    # long table of every (heliostat, dataset)
    keys = sorted({k for r in rows.values() for k in r})
    keys = ["hid", "dataset"] + [k for k in keys if k not in ("hid", "dataset")]
    with open(out / "per_heliostat.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in sorted(rows.values(), key=lambda r: (r["hid"], r["dataset"])):
            wr.writerow(r)

    md = ["# Simulated pass 2: blocking cost and blocking arms", "",
          "Source: `simulated/<id>/<dataset>/<arm>/run_meta.json`, downloaded 2026-11-16.",
          "Metric: true direction error (fitted vs true reflected beam), median over each "
          "heliostat's held-out test photos. Centroid error is secondary (last section).",
          "All differences are paired per heliostat; p = Wilcoxon signed-rank; CI = bootstrap "
          "95 % of the median difference.", ""]

    # coverage and blocking amount
    md += ["## Datasets", "",
           "| dataset | heliostats | light lost per train photo, mean [%] | per blocked photo [%] | flagged | truly blocked | caught |",
           "|---|---|---|---|---|---|---|"]
    for ds in ("clean",) + BLOCKED:
        rs = [r for (h, d), r in rows.items() if d == ds and r.get("off:true_direction") is not None]
        a = np.mean([r.get("mean_blocked_pct_all", np.nan) for r in rs])
        b = np.nanmean([r.get("mean_blocked_pct_blocked", np.nan) if r.get("mean_blocked_pct_blocked") else np.nan
                        for r in rs]) if ds != "clean" else 0.0
        fl = sum(r.get("n_flagged") or 0 for r in rs)
        tb = sum(r.get("n_truly_blocked") or 0 for r in rs)
        ca = sum(r.get("n_caught") or 0 for r in rs)
        md.append(f"| {ds} | {len(rs)} | {a:.1f} | {b:.1f} | {fl} | {tb} | {ca} |")
    md += ["", "Flagged = photos above the 99th-percentile clean score; caught = flagged and truly "
           "blocked; flagged minus caught = false alarms.", ""]

    # absolute levels
    md += ["## Error level per arm (median over heliostats) [mrad]", "",
           "| dataset | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for ds in ("clean",) + BLOCKED:
        cells = []
        for a in ARMS:
            v = level(rows, ds, a, "true_direction")
            cells.append(f"{np.median(v):.3f}" if len(v) else "")
        md.append(f"| {ds} | " + " | ".join(cells) + " |")
    md.append("")

    # blocking cost
    cost = {ds: summarise(paired(rows, ds, "off", "off", "true_direction", ds_b="clean")) for ds in BLOCKED}
    plot_cost(cost, out / "blocking_cost.png")
    md += ["## 1. Cost of blocking (off on the blocked dataset minus off on clean)", "",
           "![](blocking_cost.png)", "",
           "| dataset | n | median [mrad] | 95 % CI | mean | worse / better | p | p (Holm, 6 tests) |",
           "|---|---|---|---|---|---|---|---|"]
    hc = holm({d: cost[d]["p"] for d in BLOCKED})
    for ds in BLOCKED:
        c = cost[ds]
        md.append(f"| {ds} | {c['n']} | {c['median']:+.3f} | [{c['lo']:+.3f}, {c['hi']:+.3f}] | "
                  f"{c['mean']:+.3f} | {c['n_higher']} / {c['n_lower']} | {fmt_p(c['p'])} | {fmt_p(hc[ds])} |")
    # run-to-run noise: heliostats that lose almost no light on worst still change between runs
    nz = np.array([r["off:true_direction"] - rows[(h, "clean")]["off:true_direction"]
                   for (h, d), r in rows.items() if d == "worst" and r.get("mean_blocked_pct_all", 99) < 1.0
                   and r.get("off:true_direction") is not None and (h, "clean") in rows])
    q = np.percentile(np.abs(nz), [50, 90]) if len(nz) else [np.nan, np.nan]
    md += ["", f"Run-to-run noise: on the {len(nz)} heliostats that lose under 1 % of light per train photo "
           f"on `worst` (practically unblocked), off(worst) minus off(clean) still has |difference| "
           f"median {q[0]:.3f} / p90 {q[1]:.3f} mrad. A single heliostat's difference is dominated by "
           "this noise; only the field-wide paired statistics above can resolve effects of a few "
           "hundredths of a mrad."]
    rho, prho = plot_cost_vs_amount(rows, out / "cost_vs_blocked_amount.png")
    md += ["", "![](cost_vs_blocked_amount.png)", "",
           f"On `worst`, the cost against the mean light lost per train photo: Spearman {rho:.2f} (p={fmt_p(prho)}).", ""]

    # arm effects
    eff = {(ds, a): summarise(paired(rows, ds, a, "off", "true_direction")) for ds in BLOCKED for a in ARMS[1:]}
    plot_arms(eff, out / "arms_vs_off.png", "Arm minus off, true direction error (median, 95 % CI, * p<0.05)")
    eff_x = {(ds, a): summarise(paired(rows, ds, a, "off", "true_direction", exclude_uncal=True))
             for ds in BLOCKED for a in ARMS[1:]}
    plot_arms(eff_x, out / "arms_vs_off_no_uncalibrated.png",
              "Arm minus off, without heliostats where remove left no photo")
    md += ["## 2. Each arm against off (same dataset)", "", "![](arms_vs_off.png)", "",
           "| dataset | arm | n | median [mrad] | 95 % CI | mean | better / worse | p | p (Holm, 24 tests) |",
           "|---|---|---|---|---|---|---|---|---|"]
    hp = holm({k: v["p"] for k, v in eff.items()})
    for ds in BLOCKED:
        for a in ARMS[1:]:
            e = eff[(ds, a)]
            md.append(f"| {ds} | {a} | {e['n']} | {e['median']:+.3f} | [{e['lo']:+.3f}, {e['hi']:+.3f}] | "
                      f"{e['mean']:+.3f} | {e['n_lower']} / {e['n_higher']} | {fmt_p(e['p'])} | {fmt_p(hp[(ds, a)])} |")
    n_uncal = sum(1 for r in rows.values() if r.get("remove_uncalibrated"))
    uncal = [(r["hid"], r["dataset"], r.get("remove:true_direction")) for r in rows.values()
             if r.get("remove_uncalibrated")]
    md += ["", f"`remove` left no train photo on {n_uncal} (heliostat, dataset) pairs; there its "
           "result is the uncalibrated starting model:", "",
           ", ".join(f"{h} {d} ({v:.1f} mrad)" for h, d, v in sorted(uncal)), "",
           "Without those pairs (all arms, so the comparison stays paired):", "",
           "![](arms_vs_off_no_uncalibrated.png)", ""]

    # secondary metric
    md += ["## 3. Secondary: centroid error, arm minus off", "",
           "| dataset | " + " | ".join(ARMS[1:]) + " |", "|---|" + "---|" * 4]
    for ds in BLOCKED:
        cells = []
        for a in ARMS[1:]:
            s = summarise(paired(rows, ds, a, "off", "centroid"))
            cells.append(f"{s['median']:+.3f} (p {fmt_p(s['p'])})" if s["n"] else "")
        md.append(f"| {ds} | " + " | ".join(cells) + " |")
    cc = {ds: summarise(paired(rows, ds, "off", "off", "centroid", ds_b="clean")) for ds in BLOCKED}
    md += ["", "Centroid cost of blocking (off minus clean): " +
           ", ".join(f"{ds} {cc[ds]['median']:+.3f} (p {fmt_p(cc[ds]['p'])})" for ds in BLOCKED), ""]

    # machine-readable summary
    summ = {"cost": cost, "arms": {f"{d}:{a}": v for (d, a), v in eff.items()},
            "arms_no_uncalibrated": {f"{d}:{a}": v for (d, a), v in eff_x.items()},
            "cost_vs_amount_spearman": [rho, prho]}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    (out / "report.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
