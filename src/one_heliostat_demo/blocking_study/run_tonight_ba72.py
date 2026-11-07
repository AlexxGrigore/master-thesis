"""Night of 2026-09-29: per-photo sun in training (experiment 1) + neighbours outside the fit's model (experiment 2).

Plan: new_outputs/BA72/blockmix/PLAN_2026-09-29_tonight.md. Draws 0-7, at most 3 training runs at once.

  1. prep 1   step-1 sun size on the clean twin photos (sunvar_clean/detector_scores.json) for arm A3p
  2. prep 2   robustness world per draw (blockmix_aim_ba72.prepare): photos, detector, 3-tilt fit, specs
  3. train    exp 1 arms A3p B3p D3p, then E3p F3p (Stage 1 reused from the 3-tilt run);
              exp 2 arms B4 D4, then E4 F4
  4. stats    new_outputs/BA72/blockmix/tonight.md

Usage
-----
    python run_tonight_ba72.py            # everything
    python run_tonight_ba72.py --stats-only
"""

from __future__ import annotations

import json
import logging
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

log = logging.getLogger("tonight")

DRAWS = tuple(range(8))
PARALLEL = 3
PHASES = (("A3p", "B3p", "D3p"), ("E3p", "F3p"), ("B4", "D4"), ("E4", "F4"))
COMPARISONS = {
    "Experiment 1: per-photo sun in training (3-tilt world)": (
        ("B3p", "A3p", "blocking hurts"), ("D3p", "B3p", "detected removal helps"),
        ("F3p", "B3p", "fitted 3-tilt modelling helps"), ("E3p", "B3p", "true 3-tilt modelling helps"),
        ("D3p", "A3p", "detected removal vs clean"), ("F3p", "A3p", "fitted modelling vs clean"),
        ("F3p", "E3p", "fitted vs true neighbours"),
        ("A3p", "A3", "per-photo vs fixed sun: clean"), ("B3p", "B3", "per-photo vs fixed sun: as-is"),
        ("D3p", "D3", "per-photo vs fixed sun: removal"), ("F3p", "F3", "per-photo vs fixed sun: fitted")),
    "Experiment 2: 1-2 neighbours aimed at other targets (fit still assumes tilts), per-photo sun": (
        ("B4", "A3p", "blocking hurts"), ("D4", "B4", "detected removal helps"),
        ("F4", "B4", "fitted tilts (wrong model) help"), ("E4", "B4", "true poses help"),
        ("D4", "A3p", "detected removal vs clean"), ("F4", "A3p", "fitted tilts vs clean"),
        ("F4", "E4", "fitted tilts vs true poses"), ("F4", "D4", "fitted tilts vs removal")),
}


def prep() -> None:
    from artist.util import get_device  # noqa: F401  (device set up by the renderers)

    import blockmix_aim_ba72 as aim
    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    import gen_study_dataset as gsd
    from blocking_detection_flux_ladder import LadderRenderer

    t0 = time.time()
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    for d in DRAWS:
        if not (bm.root(d) / "sunvar_clean" / "detector_scores.json").exists():
            bm.score(d, "sunvar_clean", r)
    log.info(f"prep 1 done ({(time.time() - t0) / 60:.1f} min)")
    for d in DRAWS:
        try:
            aim.prepare(d)
        except Exception:
            log.exception(f"s{d}: robustness world preparation failed")
    log.info(f"prep 2 done ({(time.time() - t0) / 60:.1f} min)")


def run_arm(arm: str, draw: int) -> int:
    import blockmix_train as bt
    if (bt.run_dir(arm, draw) / "results.json").exists():
        return 0
    log_path = bt.OUT_ROOT / f"s{draw}" / f"{arm}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as fh:
        code = subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "run", arm, str(draw)],
                               stdout=fh, stderr=subprocess.STDOUT, cwd=str(_here))
    log.info(f"  {arm} s{draw} exit {code} ({(time.time() - t0) / 60:.1f} min)")
    return code


def train() -> None:
    import blockmix_ba72 as bm
    ready4 = [d for d in DRAWS if (bm.root(d) / "sunaim" / "blocker_spec4_fitted.json").exists()]
    for phase in PHASES:
        draws = ready4 if phase[0].endswith("4") else DRAWS
        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(lambda job: run_arm(*job), [(a, d) for d in draws for a in phase]))


def stats() -> None:
    from scipy import stats as st

    import blockmix_train as bt
    res = {}
    for path in sorted(bt.OUT_ROOT.glob("s*/*/results.json")):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    lines = ["# BA72, night of 2026-09-29: per-photo sun in training + neighbours outside the fit's model", "",
             "Value = median pointing error at the target over the 20 held-out clean samples [mrad]; paired over",
             "draws (one number per arm and draw). Difference = first arm minus second arm.", ""]
    arms = ("A3", "B3", "D3", "E3", "F3", "A3p", "B3p", "D3p", "E3p", "F3p", "B4", "D4", "E4", "F4")
    shown = [a for a in arms if a in res]
    lines += ["| draw | " + " | ".join(shown) + " |", "|---|" + "---|" * len(shown)]
    for d in DRAWS:
        lines.append(f"| {d} | " + " | ".join(f"{res[a][d]:.3f}" if d in res[a] else "-" for a in shown) + " |")
    lines += ["", "Arms: " + "; ".join(f"{a} = {bt.ARM_LABELS[a]}" for a in shown), ""]
    for title, comps in COMPARISONS.items():
        lines += [f"## {title}", "", "| comparison | draws | mean difference [mrad] | 95 % CI | paired t p | "
                  "Wilcoxon p | first arm lower in |", "|---|---|---|---|---|---|---|"]
        for a, b, name in comps:
            ds = sorted(set(res.get(a, {})) & set(res.get(b, {})))
            if len(ds) < 2:
                continue
            diff = np.array([res[a][d] - res[b][d] for d in ds])
            t = st.ttest_rel([res[a][d] for d in ds], [res[b][d] for d in ds])
            half = st.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            w = st.wilcoxon(diff).pvalue if len(diff) >= 5 and np.any(diff != 0) else float("nan")
            lines.append(f"| {name} ({a} vs {b}) | {len(ds)} | {diff.mean():+.3f} | [{diff.mean() - half:+.3f}, "
                         f"{diff.mean() + half:+.3f}] | {t.pvalue:.4f} | {w:.4f} | {int((diff < 0).sum())}/{len(diff)} |")
        lines.append("")
    import blockmix_ba72 as bm
    det = []
    for d in DRAWS:
        p = bm.root(d) / "sunaim" / "pipeline" / "records.json"
        if p.exists():
            recs = json.loads(p.read_text())
            det += [abs(x["fit_pct"] - x["true_pct"]) for x in recs if x["truly_blocked"]]
    if det:
        lines += [f"Experiment 2, fitted blocked % vs truth on flagged blocked photos: median error "
                  f"{np.median(det):.1f} points (n = {len(det)}).", ""]
    out = bt.RESULTS / "tonight.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    from artist.util import set_logger_config
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "sunblock", "blockmix"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if "--stats-only" not in sys.argv:
        prep()
        train()
    stats()


if __name__ == "__main__":
    main()
