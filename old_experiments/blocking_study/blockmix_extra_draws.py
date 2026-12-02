"""Extra draws for the BA72 blockmix experiment (50 % share), for a firm p-value over draws.

Draws 0-2 are left untouched. For every NEW draw:
  1. generate      theta* for the draw, clean + mix50 + oracle datasets (the same blocking plan)
  2. detect        detector scores; flag limit = 99th percentile of z_max on the clean train sets of ALL other
                   draws (old and new); detected-removal dataset
  3. spec          true blocker spec (arm E) and fitted spec (arm F)
  4. train         arms A, B, C, D, then E, F (E/F reuse the Stage 1 of C/D); 4 runs in parallel
Then aggregate (RESULTS.md) and the paired test over ALL draws (stats.md).

Usage
-----
    python blockmix_extra_draws.py 3 4 5 6 7        # all steps for these draws
    python blockmix_extra_draws.py --stats-only
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pathlib

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

log = logging.getLogger("extra_draws")

OLD_DRAWS = (0, 1, 2)
PARALLEL = 3
REMOVAL_ARMS = ("A", "B", "C", "D")
MODELLING_ARMS = ("E", "F")
COMPARISONS = (("B", "A", "blocking hurts (B vs A)"),
               ("C", "B", "oracle removal helps (C vs B)"),
               ("D", "B", "detected removal helps (D vs B)"),
               ("E", "B", "true-neighbour modelling helps (E vs B)"),
               ("F", "B", "fitted-neighbour modelling helps (F vs B)"),
               ("D", "A", "detected removal vs clean (D vs A)"),
               ("F", "A", "fitted modelling vs clean (F vs A)"))


def prepare(new_draws: list[int]) -> None:
    from artist.util import get_device

    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    import gen_study_dataset as gsd
    from blocking_detection_flux_ladder import LadderRenderer

    device = get_device()
    for d in new_draws:
        if not (bm.root(d) / bm.mix() / "blocking_report.json").exists():
            bm.generate(d, device)
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    all_draws = sorted(set(OLD_DRAWS) | set(new_draws))
    clean = {}
    for d in all_draws:
        cached = bm.root(d) / "defl_free" / "detector_scores.json"
        clean[d] = json.loads(cached.read_text()) if cached.exists() else bm.score(d, "defl_free", r)
    for d in new_draws:
        if (bm.root(d) / bm.mix() / "detector.json").exists():
            continue
        others = [x for o in all_draws if o != d for x in clean[o]]
        limit = float(np.quantile([x["z_max"] for x in others], 1.0 - bm.CALIB_FPR))
        records = bm.score(d, bm.mix(), r)
        for x in records:
            x["flagged"] = bool(x["z_max"] > limit)
        n_b = sum(x["truly_blocked"] for x in records)
        tp = sum(x["flagged"] and x["truly_blocked"] for x in records)
        fp = sum(x["flagged"] and not x["truly_blocked"] for x in records)
        summary = {"n_train": len(records), "n_truly_blocked": n_b, "caught": tp, "missed": n_b - tp,
                   "false_alarms": fp, "z_limit": limit,
                   "calibrated_on": {"draws": [o for o in all_draws if o != d], "n_clean": len(others),
                                     "fpr": bm.CALIB_FPR}}
        (bm.root(d) / bm.mix() / "detector.json").write_text(json.dumps({"summary": summary, "samples": records},
                                                                         indent=2))
        log.info(f"DETECTOR draw {d}: {summary}")
        bm._removal_variant(d, bm.mix("_detected"), {x["train_index"] for x in records if x["flagged"]})
    for d in new_draws:
        if not (bm.root(d) / bm.mix() / "blocker_spec_true.json").exists():
            bm.true_spec(d, device)
        if not (bm.root(d) / bm.mix() / "blocker_spec_fitted.json").exists():
            bm.fit_spec(d, r)


def run_arm(arm: str, draw: int) -> int:
    log_path = _here.parents[2] / "outputs" / "new_mapping_function" / "ba72_blockmix" / f"s{draw}" / f"{arm}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as fh:
        code = subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "run", arm, str(draw)],
                               stdout=fh, stderr=subprocess.STDOUT, cwd=str(_here))
    log.info(f"  {arm} s{draw} exit {code} ({(time.time() - t0) / 60:.1f} min)")
    return code


def train(new_draws: list[int]) -> None:
    with ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(lambda job: run_arm(*job), [(a, d) for d in new_draws for a in REMOVAL_ARMS]))
    with ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(lambda job: run_arm(*job), [(a, d) for d in new_draws for a in MODELLING_ARMS]))


def stats() -> None:
    """Paired comparisons over draws (the draw is the unit: one number per arm and draw)."""
    from scipy import stats as st

    import blockmix_train as bt
    res = {}
    for path in sorted(bt.OUT_ROOT.glob("s*/*/results.json")):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    lines = ["# BA72 blockmix (50 % share): paired tests over draws", "",
             "Unit = one draw (its own theta*, detector, fits and trainings); value = median pointing error at the",
             "target over the 20 held-out clean samples [mrad]. Difference = first arm minus second arm.", "",
             "| comparison | draws | mean difference [mrad] | 95 % CI | paired t p | Wilcoxon p | first arm lower in |",
             "|---|---|---|---|---|---|---|"]
    for a, b, name in COMPARISONS:
        if a not in res or b not in res:
            continue
        ds = sorted(set(res[a]) & set(res[b]))
        diff = np.array([res[a][d] - res[b][d] for d in ds])
        if len(diff) < 2:
            continue
        t = st.ttest_rel([res[a][d] for d in ds], [res[b][d] for d in ds])
        half = st.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        w = st.wilcoxon(diff).pvalue if len(diff) >= 5 else float("nan")
        lines.append(f"| {name} | {len(ds)} | {diff.mean():+.3f} | [{diff.mean() - half:+.3f}, {diff.mean() + half:+.3f}] "
                     f"| {t.pvalue:.4f} | {w:.4f} | {int((diff < 0).sum())}/{len(diff)} |")
    lines += ["", "Per draw [mrad]:", "", "| draw | " + " | ".join(a for a in "ABCDEF" if a in res) + " |",
              "|---|" + "---|" * sum(a in res for a in "ABCDEF")]
    for d in sorted({d for v in res.values() for d in v}):
        lines.append(f"| {d} | " + " | ".join(f"{res[a][d]:.3f}" if d in res.get(a, {}) else "-"
                                             for a in "ABCDEF" if a in res) + " |")
    out = bt.RESULTS / "stats.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("draws", nargs="*", type=int)
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()
    from artist.util import set_logger_config
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not args.stats_only:
        t0 = time.time()
        prepare(args.draws)
        log.info(f"datasets ready ({(time.time() - t0) / 60:.1f} min); training")
        train(args.draws)
        subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "aggregate"], cwd=str(_here))
    stats()


if __name__ == "__main__":
    main()
