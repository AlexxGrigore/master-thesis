"""Same shadow, two images: is it flagged on the simulated twin and on the real photo?

For every real train photo with an added shadow (``real_shadow`` random, ``real_worst`` worst) on
the 4 paper heliostats, the identical shadow map (same tilts, renders and transmission,
``score_variants inject --twin``) was also multiplied onto the photo's simulated unblocked twin
(same world photo: sun direction, blockers; pool ``clean/train``). Six paired groups:

  simulated twin, + random shadow, + worst shadow   (``sim_clean`` train, ``sim_shadow``, ``sim_worst``)
  real photo,     + random shadow, + worst shadow   (``real``, ``real_shadow``, ``real_worst``)

Score: d_u - 2 d_b (cov + lopsidedness, the recommended score) and, for reference, d_u - d_b.
Limit per heliostat: 99th percentile of its simulated unblocked scores (all splits), as everywhere.
x = (score - unblocked median) / (limit - median): 0 = typical unblocked photo, 1 = limit.

Outputs ``new_outputs/score_variants/twin/``: ``twin_strip.png``, ``twin_pairs.png``,
``twin_summary.json``, ``TWIN_RESULTS.md``.
Run from ``src``: ``python -m blocking_study.twin_shadow_compare``
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from blocking_study.score_variants import HIDS, OUT  # noqa: E402
from blocking_study.score_variants_report import distances  # noqa: E402

DIST = "covm3"
FORMS = {"pen2": ("New score: d_u - 2 d_b", 2.0), "gain": ("Old score: d_u - d_b", 1.0)}
GROUPS = [("twin", "Simulated twin", "#0072B2"),
          ("sim_shadow", "Simulated twin + random shadow", "#56B4E9"),
          ("sim_worst", "Simulated twin + worst shadow", "#E69F00"),
          ("real", "Real photo", "#000000"),
          ("real_shadow", "Real photo + random shadow", "#CC79A7"),
          ("real_worst", "Real photo + worst shadow", "#D55E00")]
SRC_KIND = {"twin": "sim_clean", "sim_shadow": "sim_shadow", "sim_worst": "sim_worst",
            "real": "real", "real_shadow": "real_shadow", "real_worst": "real_worst"}
LO, HI = -3000.0, 3000.0
TW = OUT / "twin"


def score(rec: dict, c: float) -> float:
    u, b = distances(rec)[DIST]
    return u - c * b


def collect() -> tuple[dict, dict]:
    """vals[form][group] -> {(hid, k): normalised score}; pct[(hid, k)] -> blocked % (random, worst)."""
    vals = {f: {g: {} for g, _, _ in GROUPS} for f in FORMS}
    pct = {}
    for hid in HIDS:
        recs = {kind: [json.loads(p.read_text()) for p in sorted((OUT / hid / kind).glob("*.json"))]
                for kind in set(SRC_KIND.values())}
        for f, (_, c) in FORMS.items():
            clean = np.array([score(r, c) for r in recs["sim_clean"]])
            lim, mid = float(np.quantile(clean, 0.99)), float(np.median(clean))
            span = (lim - mid) if lim != mid else 1.0
            for g, _, _ in GROUPS:
                for r in recs[SRC_KIND[g]]:
                    if g == "twin" and r["split"] != "train":
                        continue
                    vals[f][g][(hid, r["k"])] = (score(r, c) - mid) / span
        for g in ("real_shadow", "real_worst"):
            for r in recs[g]:
                pct.setdefault((hid, r["k"]), {})[g] = r["true_pct"]
    # keep only photos present in all six groups
    keys = set.intersection(*(set(vals["pen2"][g]) for g, _, _ in GROUPS))
    for f in vals:
        for g in vals[f]:
            vals[f][g] = {k: v for k, v in vals[f][g].items() if k in keys}
    return vals, pct


def strip(vals: dict) -> None:
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, f in zip(axes, ("gain", "pen2")):
        ax.axvspan(1, HI, color="#EEEEEE", zorder=0)
        ax.axvline(1, color="#555555", ls="--", lw=1, zorder=1)
        ax.axhline(2.5, color="#BBBBBB", lw=0.8, zorder=1)
        for y, (g, label, col) in enumerate(GROUPS):
            x = np.clip(np.array(list(vals[f][g].values())), LO, HI)
            ax.scatter(x, y + rng.uniform(-0.28, 0.28, len(x)), s=9, color=col, alpha=0.5, lw=0, zorder=2)
            ax.plot([np.median(x)] * 2, [y - 0.36, y + 0.36], color=col, lw=3, zorder=3)
            ax.text(1.02, y, f"{np.mean(x > 1) * 100:.0f} %", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=10, color=col, fontweight="bold")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(LO, HI)
        ax.set_title(FORMS[f][0], fontsize=11, loc="left")
        ax.text(1.02, -0.8, "share\nflagged", transform=ax.get_yaxis_transform(), fontsize=8, color="#555555",
                va="center")
        ax.text(1.5, -0.8, "flagged", fontsize=8, color="#555555", va="center")
        ax.set_xlabel("Score (0 = typical simulated unblocked photo, 1 = flag limit)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False)
    axes[0].set_yticks(range(len(GROUPS)), [g[1] for g in GROUPS])
    axes[0].set_ylim(len(GROUPS) - 0.5, -0.95)
    n = len(vals["pen2"]["real"])
    fig.text(0.01, 0.01, f"Same {n} photos in every row (4 paper heliostats), and the same shadow map on the "
             "simulated twin and on the real photo. One dot per photo, thick tick = median; beyond +-3000 drawn "
             "at the edge.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 0.97, 1))
    fig.savefig(TW / "twin_strip.png", dpi=180)
    plt.close(fig)


def pairs(vals: dict, pct: dict) -> None:
    """Score with the worst shadow vs blocked %, simulated twin and real photo of the same shadow."""
    v = vals["pen2"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (g, tag) in zip(axes, (("shadow", "real_shadow"), ("worst", "real_worst"))):
        keys = sorted(v["real"])
        p = np.array([pct[k][tag] for k in keys])
        ys = np.clip([v[f"sim_{g}"][k] for k in keys], LO, HI)
        yr = np.clip([v[tag][k] for k in keys], LO, HI)
        for a, b, x in zip(ys, yr, p):
            ax.plot([x, x], [a, b], color="#DDDDDD", lw=0.6, zorder=1)
        ax.scatter(p, ys, s=14, color="#0072B2", label="simulated twin + shadow", zorder=2)
        ax.scatter(p, yr, s=14, color="#D55E00", label="real photo + same shadow", zorder=2)
        ax.axhline(1, color="#555555", ls="--", lw=1)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(LO, HI)
        ax.set_xlabel("Light blocked by the added shadow [%]")
        ax.set_title(f"{'Random' if g == 'shadow' else 'Worst'} shadow", fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("New score d_u - 2 d_b (1 = flag limit)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, "Grey line joins the same shadow on the two images. Dashed = flag limit.", fontsize=8,
             color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(TW / "twin_pairs.png", dpi=180)
    plt.close(fig)


def summary(vals: dict, pct: dict) -> dict:
    out = {}
    for f in FORMS:
        v = vals[f]
        keys = sorted(v["real"])
        s = {g: float(np.mean([v[g][k] > 1 for k in keys]) * 100) for g, _, _ in GROUPS}
        for base, sh in (("twin", "sim_shadow"), ("twin", "sim_worst"), ("real", "real_shadow"),
                         ("real", "real_worst")):
            s[f"{sh}_rise"] = float(np.mean([v[sh][k] > v[base][k] for k in keys]) * 100)
        per = {}
        for hid in HIDS:
            kk = [k for k in keys if k[0] == hid]
            per[hid] = {g: float(np.mean([v[g][k] > 1 for k in kk]) * 100) for g, _, _ in GROUPS} | {"n": len(kk)}
        s["per_heliostat"] = per
        out[f] = s
    out["n"] = len(vals["pen2"]["real"])
    out["median_pct"] = {t: float(np.median([pct[k][t] for k in vals["pen2"]["real"]]))
                         for t in ("real_shadow", "real_worst")}
    return out


def write_md(s: dict) -> None:
    lines = ["# Same shadow on the simulated twin and on the real photo", "",
             f"{s['n']} real train photos (4 paper heliostats) that got an added shadow. The identical shadow map "
             "(same tilts, renders, transmission, renormalised to max 255) was multiplied onto each photo's "
             "simulated unblocked twin (same sun direction and blockers). Median light blocked: random "
             f"{s['median_pct']['real_shadow']:.0f} %, worst {s['median_pct']['real_worst']:.0f} %.", "",
             "Score cov + lopsidedness; limit = 99th percentile of the heliostat's simulated unblocked scores.", "",
             "| share flagged | d_u - 2 d_b | d_u - d_b |", "|---|---|---|"]
    for g, label, _ in GROUPS:
        lines.append(f"| {label} | {s['pen2'][g]:.0f} % | {s['gain'][g]:.0f} % |")
    lines += ["", "| score rises when the shadow is added | d_u - 2 d_b | d_u - d_b |", "|---|---|---|"]
    for g, label in (("sim_shadow", "simulated twin, random"), ("sim_worst", "simulated twin, worst"),
                     ("real_shadow", "real photo, random"), ("real_worst", "real photo, worst")):
        lines.append(f"| {label} | {s['pen2'][g + '_rise']:.0f} % | {s['gain'][g + '_rise']:.0f} % |")
    lines += ["", "Per heliostat, d_u - 2 d_b, share flagged:", "",
              "| | n | twin | twin + random | twin + worst | real | real + random | real + worst |",
              "|---|---|---|---|---|---|---|---|"]
    for hid, d in s["pen2"]["per_heliostat"].items():
        lines.append(f"| {hid} | {d['n']} | " + " | ".join(f"{d[g]:.0f} %" for g, _, _ in GROUPS) + " |")
    lines += ["", "![strip](twin_strip.png)", "", "![pairs](twin_pairs.png)", ""]
    (TW / "TWIN_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    TW.mkdir(parents=True, exist_ok=True)
    vals, pct = collect()
    strip(vals)
    pairs(vals, pct)
    s = summary(vals, pct)
    (TW / "twin_summary.json").write_text(json.dumps(s, indent=1))
    write_md(s)
    print(json.dumps({f: {g: round(s[f][g]) for g, _, _ in GROUPS} for f in FORMS}, indent=1))
