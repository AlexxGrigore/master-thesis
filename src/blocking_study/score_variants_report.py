"""Report for ``score_variants``: every distance x score form, judged on four questions.

1. Simulated detection: share of simulated blocked photos above the heliostat's limit (99th
   percentile of its simulated unblocked scores) and AUC blocked vs unblocked.
2. Real false alarms: share of real photos flagged where a neighbour can block < 5 % of the spot.
3. Real shadows: the same real photo with and without an added shadow (paired). Share of pairs
   where the score rises, AUC shadow vs plain, flagged with shadow minus flagged without.
4. The user's visual goal: median score / limit of simulated blocked vs real photos.

Run: ``python -m blocking_study.score_variants report`` (from ``src``).
"""

from __future__ import annotations

import collections
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from blocking_study.score_variants import HIDS, KINDS, OUT  # noqa: E402

COLOURS = {"sim_clean": "#0072B2", "sim_blocked": "#E69F00", "real": "#000000", "real_shadow": "#CC79A7",
           "real_worst": "#D55E00"}
LABELS = {"sim_clean": "Simulated, unblocked", "sim_blocked": "Simulated, blocked",
          "real": "Real photos", "real_shadow": "Real photos + added shadow",
          "real_worst": "Real photos + worst shadow"}
DISTANCES = ("cov", "cov10", "xy", "m3", "covm3", "odd", "full")
FORMS = {"gain": lambda u, b: u - b, "share": lambda u, b: 1 - b / u if u > 0 else 0.0,
         "pen2": lambda u, b: u - 2 * b, "pen5": lambda u, b: u - 5 * b}
FORM_TEXT = {"gain": "d_u - d_b", "share": "1 - d_b/d_u", "pen2": "d_u - 2 d_b", "pen5": "d_u - 5 d_b"}


def _vec(m):
    return np.array([m[0], m[1], np.sqrt(2.0) * m[2]])


def distances(rec: dict) -> dict[str, tuple[float, float]]:
    """(d_unblocked, d_best) per distance; the best candidate is chosen per distance."""
    ph, pr = rec["photo"], rec["pred"]
    out = {}
    cands = [c["f"] for c in rec["candidates"]]

    def proj(v, d):
        n = np.linalg.norm(d)
        if n == 0:
            return v
        d = d / n
        return v - (v @ d) * d

    sun = {m: _vec(rec["sun_hi"][m]) - _vec(rec["sun_lo"][m]) for m in ("c25", "c10")}
    sun3 = np.array(rec["sun_hi"]["c25"][3:]) - np.array(rec["sun_lo"]["c25"][3:])
    scale = {m: np.linalg.norm(_vec(pr[m])) for m in ("c25", "c10")}
    var = pr["c25"][0] + pr["c25"][1]

    def d_cov(f, m="c25"):
        v = proj(_vec(ph[m]) - _vec(f[m]), sun[m])
        return float(v @ v / scale[m] ** 2)

    def d_m3(f):
        v = proj(np.array(ph["c25"][3:]) - np.array(f["c25"][3:]), sun3)
        return float(v @ v / var ** 3)

    fns = {"cov": d_cov, "cov10": lambda f: d_cov(f, "c10"),
           "xy": lambda f: float((ph["c25"][2] - f["c25"][2]) ** 2 / scale["c25"] ** 2),
           "m3": d_m3, "covm3": lambda f: d_cov(f) + d_m3(f),
           "odd": lambda f: f["e_odd"] / pr["a2"], "full": lambda f: f["e_full"]}
    for name, fn in fns.items():
        u = fn(pr)
        b = min([fn(c) for c in cands], default=u)
        out[name] = (u, b)
    return out


def load() -> list[dict]:
    rows = []
    for hid in HIDS:
        for kind in KINDS:
            for f in sorted((OUT / hid / kind).glob("*.json")):
                rec = json.loads(f.read_text())
                rows.append(dict(hid=hid, kind=kind, name=rec["name"], k=rec["k"], possible=rec["possible_pct"],
                                 true_pct=rec["true_pct"], n_blockers=len(rec["blockers"]), d=distances(rec)))
    return rows


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(rows: list[dict], dist: str, form: str) -> dict:
    fn = FORMS[form]
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        u, b = r["d"][dist]
        by[r["hid"]][r["kind"]][r["k"] if r["kind"].startswith("real") else r["name"]] = (fn(u, b), r)
    res = dict(sim_caught=[], sim_fa=[], sim_auc=[], real_flag=[], real_low_flag=[], rise=[], shadow_auc=[],
               shadow_net=[], worst_flag=[], worst_net=[], worst_auc=[], med_blocked=[], med_real=[], per_hid={})
    pooled = collections.defaultdict(list)
    for hid in HIDS:
        g = by[hid]
        if not g["sim_clean"]:
            continue
        clean = np.array([v for v, _ in g["sim_clean"].values()])
        lim = float(np.quantile(clean, 0.99))
        mid = float(np.median(clean))
        span = (lim - mid) if lim != mid else 1.0  # (v - mid) / span: unblocked median 0, limit 1
        blk = np.array([v for v, _ in g["sim_blocked"].values()])
        real = {k: v for k, (v, _) in g["real"].items()}
        real_low = [v for v, r in g["real"].values() if r["possible"] < 5]
        shadow = {k: v for k, (v, _) in g["real_shadow"].items()}
        pairs = [(real[k], shadow[k]) for k in shadow if k in real]
        h = dict(limit=lim, sim_caught=np.mean(blk > lim) * 100 if len(blk) else np.nan,
                 sim_fa=np.mean(clean > lim) * 100, sim_auc=auc(blk, clean),
                 real_flag=np.mean(np.array(list(real.values())) > lim) * 100 if real else np.nan,
                 real_low_n=len(real_low),
                 rise=np.mean([s > p for p, s in pairs]) * 100 if pairs else np.nan,
                 shadow_auc=auc([s for _, s in pairs], [p for p, _ in pairs]) if pairs else np.nan,
                 shadow_flag=np.mean([s > lim for _, s in pairs]) * 100 if pairs else np.nan,
                 plain_flag=np.mean([p > lim for p, _ in pairs]) * 100 if pairs else np.nan,
                 med_blocked=float(np.median((blk - mid) / span)) if len(blk) else np.nan,
                 med_real=float(np.median((np.array(list(real.values())) - mid) / span)) if real else np.nan,
                 n_pairs=len(pairs))
        h["shadow_net"] = h["shadow_flag"] - h["plain_flag"]
        worst = {k: v for k, (v, _) in g["real_worst"].items()}
        wp = [(real[k], worst[k]) for k in worst if k in real]
        h["worst_flag"] = np.mean([s > lim for _, s in wp]) * 100 if wp else np.nan
        h["worst_net"] = h["worst_flag"] - (np.mean([p > lim for p, _ in wp]) * 100 if wp else np.nan)
        h["worst_auc"] = auc([s for _, s in wp], [p for p, _ in wp]) if wp else np.nan
        res["per_hid"][hid] = h
        pooled["real_low"] += [v > lim for v in real_low]
        for k in ("sim_caught", "sim_fa", "sim_auc", "real_flag", "rise", "shadow_auc", "shadow_net",
                  "worst_flag", "worst_net", "worst_auc", "med_blocked", "med_real"):
            res[k].append(h[k])
    out = {k: float(np.nanmean(v)) if isinstance(v, list) and v else np.nan for k, v in res.items()
           if k != "per_hid"}
    out["real_low_flag"] = float(np.mean(pooled["real_low"]) * 100) if pooled["real_low"] else np.nan
    out["real_low_n"] = len(pooled["real_low"])
    out["blocked_right_of_real"] = sum(h["med_blocked"] > h["med_real"] for h in res["per_hid"].values())
    out["per_hid"] = res["per_hid"]
    return out


def plot_hist(rows: list[dict], dist: str, form: str, path: pathlib.Path) -> None:
    """Score / heliostat limit, pooled over the heliostats, four photo kinds."""
    fn = FORMS[form]
    vals = collections.defaultdict(list)
    for hid in HIDS:
        hr = [r for r in rows if r["hid"] == hid]
        clean = [fn(*r["d"][dist]) for r in hr if r["kind"] == "sim_clean"]
        if not clean:
            continue
        lim, mid = float(np.quantile(clean, 0.99)), float(np.median(clean))
        span = (lim - mid) if lim != mid else 1.0
        for r in hr:
            vals[r["kind"]].append((fn(*r["d"][dist]) - mid) / span)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    allv = np.concatenate([np.asarray(v) for v in vals.values()])
    lo, hi = np.quantile(allv, [0.01, 0.99])
    lo, hi = min(lo, -2.0), max(hi, 2.0)
    neg = -np.logspace(0, np.log10(-lo), 15)[::-1]
    pos = np.logspace(0, np.log10(hi), 25)
    edges = np.concatenate([neg, np.linspace(-1, 1, 9)[1:-1], pos])
    for kind in KINDS:
        v = np.clip(np.asarray(vals[kind]), lo, hi)
        if len(v) == 0:
            continue
        ax.hist(v, bins=edges, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=2,
                color=COLOURS[kind], label=f"{LABELS[kind]}: {np.mean(np.asarray(vals[kind]) > 1) * 100:.0f} % flagged")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(lo, hi)
    ax.axvline(1, color="#666666", ls="--", lw=1)
    ax.set_xlabel(f"Score, 0 = unblocked median, 1 = flag limit   ({dist}, {FORM_TEXT[form]}; clipped 1-99 %)")
    ax.set_ylabel("Share of photos [%]")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def report() -> None:
    rows = load()
    counts = collections.Counter((r["hid"], r["kind"]) for r in rows)
    table = []
    for dist in DISTANCES:
        for form in FORMS:
            e = evaluate(rows, dist, form)
            table.append((dist, form, e))
    (OUT / "summary.json").write_text(json.dumps(
        [dict(distance=d, form=f, **{k: v for k, v in e.items()}) for d, f, e in table], indent=1, default=float))
    figs = OUT / "figures"
    figs.mkdir(exist_ok=True)
    for dist in DISTANCES:
        for form in FORMS:
            plot_hist(rows, dist, form, figs / f"hist_{dist}_{form}.png")
    lines = ["# Detection score variants (4 paper heliostats, local overnight run)", "",
             "Photos per heliostat and kind:", "",
             "| | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    for hid in HIDS:
        lines.append(f"| {hid} | " + " | ".join(str(counts[(hid, k)]) for k in KINDS) + " |")
    lines += ["", "Columns are the mean over the 4 heliostats (each with its own limit) unless noted.",
              "- sim caught / sim AUC: simulated blocked vs unblocked.",
              "- real low FA: real photos flagged where < 5 % of the spot can be blocked (pooled; n photos in brackets).",
              "- real flagged: all real photos.",
              "- shadow rise: share of real photos whose score goes up when the shadow is added (paired).",
              "- shadow AUC: shadowed vs the same photos plain. shadow net: flagged with shadow minus flagged plain.",
              "- blocked > real: heliostats (of 4) where the simulated blocked median is right of the real median.", "",
              "| distance | form | sim caught | sim AUC | real low FA | real flagged | shadow rise | shadow AUC | shadow net | worst flagged | worst net | worst AUC | blocked > real |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d, f, e in table:
        lines.append(f"| {d} | {FORM_TEXT[f]} | {e['sim_caught']:.0f} % | {e['sim_auc']:.2f} | "
                     f"{e['real_low_flag']:.0f} % ({e['real_low_n']}) | {e['real_flag']:.0f} % | {e['rise']:.0f} % | "
                     f"{e['shadow_auc']:.2f} | {e['shadow_net']:+.0f} pts | {e['worst_flag']:.0f} % | {e['worst_net']:+.0f} pts | "
                     f"{e['worst_auc']:.2f} | {e['blocked_right_of_real']}/4 |")
    lines += ["", "## Per heliostat", ""]
    for d, f, e in table:
        lines.append(f"**{d}, {FORM_TEXT[f]}**: " + "; ".join(
            f"{h} caught {v['sim_caught']:.0f} %, real {v['real_flag']:.0f} %, shadow +{v['shadow_net']:.0f} pts "
            f"(AUC {v['shadow_auc']:.2f}, {v['n_pairs']} pairs)" for h, v in e["per_hid"].items()))
        lines.append("")
    (OUT / "RESULTS_table.md").write_text("\n".join(lines))
    print("\n".join(lines[:60]))
