"""Paired projection-vs-centroid test on the true reflection axis, pooled over all heliostats.

The 10-heliostat study left projection and the focal-spot (centroid) loss statistically tied. This
recomputes the same paired comparison on the enlarged sample (10 original + 30 confirmation
heliostats), restricted to M0-M2, the conditions that were rerun.

Unit of analysis is the heliostat, not the run: per heliostat we take the median of
(projection - focal_spot) over its conditions, so a heliostat contributes one number and the
conditions do not pseudo-replicate.

Usage
-----
    python kr_projection_vs_centroid.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[3]
RES = ROOT / "new_outputs" / "kr_loss_study" / "true_axis_results.json"
CONDITIONS = ("M0", "M1", "M2")
EXCLUDE = ("AY36",)          # no member-matched ideal scenario, so its M1 runs do not exist
METRICS = ("axis_dir_mrad", "axis_hit_mrad")


def load() -> dict:
    rows = json.loads(RES.read_text())
    out: dict = {}
    for r in rows:
        if r["heliostat"] in EXCLUDE or r["condition"] not in CONDITIONS:
            continue
        out[(r["heliostat"], r["condition"], r["loss"])] = r
    return out


def boot_ci(d: np.ndarray, n: int = 20000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(d, size=(n, d.size), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def paired(table: dict, metric: str) -> dict:
    per_hel, per_cond = {}, {c: [] for c in CONDITIONS}
    hels = sorted({k[0] for k in table})
    for h in hels:
        diffs = []
        for c in CONDITIONS:
            a, b = table.get((h, c, "projection")), table.get((h, c, "focal_spot"))
            if a is None or b is None:
                continue
            d = a[metric] - b[metric]
            diffs.append(d)
            per_cond[c].append((h, d))
        if diffs:
            per_hel[h] = float(np.median(diffs))
    d = np.array(list(per_hel.values()))
    res = {
        "n_heliostats": int(d.size),
        "median_diff": float(np.median(d)),
        "ci95": boot_ci(d),
        "p_wilcoxon": float(stats.wilcoxon(d, alternative="two-sided").pvalue),
        "wins_projection": int((d < 0).sum()),
        "wins_focal_spot": int((d > 0).sum()),
        "per_heliostat": per_hel,
        "per_condition": {},
    }
    for c, pairs in per_cond.items():
        if len(pairs) < 3:
            continue
        v = np.array([x for _, x in pairs])
        res["per_condition"][c] = {
            "n": int(v.size), "median_diff": float(np.median(v)),
            "p_wilcoxon": float(stats.wilcoxon(v, alternative="two-sided").pvalue),
            "wins_projection": int((v < 0).sum()),
        }
    return res


def main() -> None:
    table = load()
    report = {}
    for metric in METRICS:
        r = paired(table, metric)
        report[metric] = r
        name = "direction" if metric == "axis_dir_mrad" else "target hit point"
        print(f"\n=== true axis {name} error, projection - focal_spot (mrad) ===")
        print(f"n = {r['n_heliostats']} heliostats, conditions {'/'.join(CONDITIONS)}")
        print(f"median diff {r['median_diff']:+.4f}  95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
              f"  p = {r['p_wilcoxon']:.3f}")
        print(f"projection better on {r['wins_projection']}/{r['n_heliostats']} heliostats")
        for c, s in r["per_condition"].items():
            print(f"  {c}: n {s['n']:3d}  median {s['median_diff']:+.4f}  p {s['p_wilcoxon']:.3f}"
                  f"  projection wins {s['wins_projection']}/{s['n']}")
        # absolute levels, both losses
        for loss in ("focal_spot", "projection"):
            vals = [v[metric] for k, v in table.items() if k[2] == loss]
            print(f"  level {loss:11s}: median {np.median(vals):.3f} mrad over {len(vals)} runs")
    out = RES.parent / "projection_vs_centroid.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
