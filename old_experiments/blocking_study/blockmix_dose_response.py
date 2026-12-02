"""Dose-response: how large a share of blocked training samples does it take before pointing gets worse? (BA72)

Shares 10-90 % of the 49 train samples blocked and used as-is (arm S<p>, Stage 1 + Stage 2 centroid,
blocking off), 8 draws each; 0 % = arm A and 50 % = arm B of the blockmix experiment (already trained).
The blocked sets are NESTED (10 % inside 20 % inside ... 90 %), so between shares only the share changes:
  - order: the 24 samples of the 50 % design in a fixed random order, then the other eligible samples
    (max blocking >= 15 %, 23 more) in a fixed random order
  - levels: the 24 keep their 50 %-design level; the extra samples get a level uniform in [10 %, their max]
    (same rule), rendered once per draw by bisecting the neighbour tilt (TrueWorld of that draw)
F90: at 90 %, the fitted-neighbour modelling arm (detector with the draw's own limit from the 50 % design,
tilt fitted per flagged sample, Stage 2 with blocking on, Stage 1 from S90).

Output: new_outputs/BA72/blockmix/dose_response.md and dose_response.png

Usage
-----
    python blockmix_dose_response.py                # everything (resumes)
    python blockmix_dose_response.py --analysis-only
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

log = logging.getLogger("dose")

DRAWS = tuple(range(8))
SHARES = (10, 20, 30, 40, 60, 70, 80, 90)
N_TRAIN = 49
ORDER_SEED = 101
LEVEL_SEED = 202
PARALLEL = 3
PLAN = "ba72_blockmix_plan_dose.json"


def n_blocked(share: int) -> int:
    return int(round(share / 100 * N_TRAIN))


def build_plan() -> dict:
    """Nested order of blocked samples + levels for the samples beyond the 50 % design (draw-0 scans)."""
    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    from artist.util import get_device
    path = gen._ROOT / "datasets" / "synthetic" / PLAN
    if path.exists():
        return json.loads(path.read_text())
    base = json.loads((gen._ROOT / "datasets" / "synthetic" / "ba72_blockmix_plan.json").read_text())
    picked = {x["train_index"]: x for x in base["blocked"]}
    world = bm.TrueWorld(0, get_device())
    s, e = world.boundaries["train"]
    extra = []
    for k in range(e - s):
        if k in picked or not world.blockers(s + k):
            continue
        scan = {float(t): world.render(s + k, float(t))[1] * 100 for t in np.linspace(1.0, 0.0, bm.N_COARSE)}
        if max(scan.values()) >= bm.ELIGIBLE_MIN_PCT:
            extra.append({"train_index": k, "pool_index": s + k, "max_pct": max(scan.values()),
                          "coarse": {str(t): v for t, v in scan.items()}})
        log.info(f"  scan train#{k:02d} max {max(scan.values()):.1f}%")
    rng = np.random.default_rng(LEVEL_SEED)
    for x in extra:
        x["target_pct"] = float(rng.uniform(bm.LEVEL_MIN_PCT, x["max_pct"]))
    order_rng = np.random.default_rng(ORDER_SEED)
    first = [int(k) for k in order_rng.permutation(sorted(picked))]
    second = [int(extra[i]["train_index"]) for i in order_rng.permutation(len(extra))]
    plan = {"order": first + second, "n_design50": len(first), "extra": extra,
            "shares": {str(p): n_blocked(p) for p in SHARES}}
    if n_blocked(max(SHARES)) > len(plan["order"]):
        raise RuntimeError(f"only {len(plan['order'])} blockable samples for {n_blocked(max(SHARES))}")
    path.write_text(json.dumps(plan, indent=1))
    log.info(f"dose plan: {len(first)} design samples + {len(extra)} extra eligible")
    return plan


def prepare_draw(d: int, plan: dict, r) -> None:
    import blockmix_ba72 as bm
    from artist.util import get_device
    free = bm.root(d) / "defl_free" / "dataset" / "train" / bm.HID
    design = bm.root(d) / "mix50" / "dataset" / "train" / bm.HID
    report50 = {x["train_index"]: x for x in
                json.loads((bm.root(d) / "mix50" / "blocking_report.json").read_text())["samples"]}
    cache = bm.root(d) / "dose_extra"
    need = [x for x in plan["extra"] if x["train_index"] in plan["order"][:n_blocked(max(SHARES))]]
    rendered = json.loads((cache / "report.json").read_text()) if (cache / "report.json").exists() else {}
    todo = [x for x in need if str(x["train_index"]) not in rendered]
    if todo:
        world = bm.TrueWorld(d, get_device())
        cache.mkdir(parents=True, exist_ok=True)
        for x in todo:
            dst = cache / f"{x['train_index']:04d}"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(free / f"{x['train_index']:04d}", dst)
            coarse = {float(t): v for t, v in x["coarse"].items()}
            tilt, flux, bf, cen = bm._reach_level(world, x["pool_index"], x["target_pct"], coarse)
            bm._save_sample(dst, flux, cen)
            rendered[str(x["train_index"])] = {"train_index": x["train_index"], "target_pct": x["target_pct"],
                                               "max_pct": x["max_pct"], "blocked_pct": bf * 100, "tilt": tilt}
            log.info(f"  s{d} extra train#{x['train_index']:02d} target {x['target_pct']:.1f}% got {bf * 100:.1f}%")
        (cache / "report.json").write_text(json.dumps(rendered, indent=1))
    for p in SHARES:
        variant = bm.root(d) / f"mixn{p}"
        if (variant / "blocking_report.json").exists():
            continue
        if variant.exists():
            shutil.rmtree(variant)
        shutil.copytree(bm.root(d) / "defl_free" / "dataset", variant / "dataset")
        samples = []
        for k in plan["order"][:n_blocked(p)]:
            src = design / f"{k:04d}" if k in report50 else cache / f"{k:04d}"
            for f in ("flux_image.png", "calibration_properties.json"):
                shutil.copy(src / f, variant / "dataset" / "train" / bm.HID / f"{k:04d}" / f)
            samples.append(report50[k] if k in report50 else rendered[str(k)])
        (variant / "blocking_report.json").write_text(json.dumps(
            {"share_pct": p, "n_blocked": len(samples),
             "blocked_pct_mean": float(np.mean([x["blocked_pct"] for x in samples])), "samples": samples}, indent=1))
    # F90: detector + fitted neighbour tilts on the 90 % set
    bm.SHARE_PCT = "n90"
    if not (bm.root(d) / "mixn90" / "blocker_spec_fitted.json").exists():
        limit = json.loads((bm.root(d) / "mix50" / "detector.json").read_text())["summary"]["z_limit"]
        if not (bm.root(d) / "mixn90" / "detector.json").exists():
            records = bm.score(d, "mixn90", r)
            for x in records:
                x["flagged"] = bool(x["z_max"] > limit)
            n_b = sum(x["truly_blocked"] for x in records)
            summary = {"n_train": len(records), "n_truly_blocked": n_b,
                       "caught": sum(x["flagged"] and x["truly_blocked"] for x in records),
                       "false_alarms": sum(x["flagged"] and not x["truly_blocked"] for x in records),
                       "z_limit": limit, "limit_from": "mix50/detector.json of the same draw"}
            (bm.root(d) / "mixn90" / "detector.json").write_text(json.dumps({"summary": summary, "samples": records},
                                                                             indent=2))
            log.info(f"DETECTOR 90 % draw {d}: {summary}")
        bm.fit_spec(d, r)
    bm.SHARE_PCT = 50


def run_arm(arm: str, draw: int) -> int:
    import blockmix_train as bt
    log_path = bt.OUT_ROOT / f"s{draw}" / f"{arm}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if (bt.run_dir(arm, draw) / "results.json").exists():
        return 0
    t0 = time.time()
    with open(log_path, "w") as fh:
        code = subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "run", arm, str(draw)],
                               stdout=fh, stderr=subprocess.STDOUT, cwd=str(_here))
    log.info(f"  {arm} s{draw} exit {code} ({(time.time() - t0) / 60:.1f} min)")
    return code


def analyse() -> None:
    from scipy import stats as st

    import blockmix_ba72 as bm
    import blockmix_train as bt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = {}
    for path in sorted(bt.OUT_ROOT.glob("s*/*/results.json")):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    arm_of = {0: "A", 50: "B", **{p: f"S{p}" for p in SHARES}}
    rows, lines = [], ["# BA72 dose-response: share of blocked training samples vs pointing error", "",
                       "Per draw: median pointing error at the target over the 20 held-out clean samples [mrad]; "
                       "excess = arm minus A (0 %) of the same draw. Blocked sets nested; 50 % = arm B.", "",
                       "| share blocked | n blocked | mean blocked level | draws | pointing error | excess vs clean | "
                       "95 % CI | paired t p | worse than clean in |", "|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(arm_of):
        a = arm_of[p]
        if a not in res:
            continue
        ds = sorted(set(res[a]) & set(res["A"]))
        vals = np.array([res[a][d] for d in ds])
        ex = np.array([res[a][d] - res["A"][d] for d in ds])
        lvl = []
        for d in ds:
            rep = bm.root(d) / ("mix50" if p == 50 else f"mixn{p}") / "blocking_report.json"
            if p and rep.exists():
                lvl.append(np.mean([x["blocked_pct"] for x in json.loads(rep.read_text())["samples"]]))
        if p == 0 or len(ex) < 2:
            ci, pv = (0.0, 0.0), float("nan")
        else:
            half = st.t.ppf(0.975, len(ex) - 1) * ex.std(ddof=1) / np.sqrt(len(ex))
            ci, pv = (ex.mean() - half, ex.mean() + half), st.ttest_rel(vals, [res["A"][d] for d in ds]).pvalue
        rows.append((p, vals.mean(), ex.mean(), ci, pv, len(ds)))
        lines.append(f"| {p} % | {n_blocked(p) if p not in (0, 50) else (0 if p == 0 else 24)} | "
                     f"{np.mean(lvl) if lvl else 0:.1f} % | {len(ds)} | {vals.mean():.3f} | {ex.mean():+.3f} "
                     f"({100 * ex.mean() / np.mean([res['A'][d] for d in ds]):+.0f} %) | "
                     f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {pv:.4f} | {int((ex > 0).sum())}/{len(ex)} |")
    if "F90" in res:
        ds = sorted(set(res["F90"]) & set(res.get("S90", {})) & set(res["A"]))
        if len(ds) >= 2:
            f, s90, a0 = (np.array([res[k][d] for d in ds]) for k in ("F90", "S90", "A"))
            lines += ["", "## 90 %: fitted-neighbour modelling (F90)", "",
                      "| comparison | draws | mean difference [mrad] | paired t p | first lower in |", "|---|---|---|---|---|",
                      f"| F90 vs S90 (as-is) | {len(ds)} | {np.mean(f - s90):+.3f} | {st.ttest_rel(f, s90).pvalue:.4f} | "
                      f"{int((f < s90).sum())}/{len(ds)} |",
                      f"| F90 vs A (clean) | {len(ds)} | {np.mean(f - a0):+.3f} | {st.ttest_rel(f, a0).pvalue:.4f} | "
                      f"{int((f < a0).sum())}/{len(ds)} |"]
    out = bt.RESULTS / "dose_response.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ps = [r[0] for r in rows]
    ex = np.array([r[2] for r in rows])
    lo = np.array([r[3][0] for r in rows])
    hi = np.array([r[3][1] for r in rows])
    ax.fill_between(ps, lo, hi, color="#D55E00", alpha=0.18, label="95 % CI over draws")
    ax.plot(ps, ex, "o-", color="#D55E00", lw=2, label="blocked samples used as-is")
    for p in ps:
        a = arm_of[p]
        for d, v in res.get(a, {}).items():
            if d in res["A"]:
                ax.plot(p, v - res["A"][d], ".", color="#D55E00", alpha=0.35)
    if "F90" in res:
        fx = [res["F90"][d] - res["A"][d] for d in res["F90"] if d in res["A"]]
        ax.errorbar(90, np.mean(fx), yerr=np.std(fx, ddof=1) / np.sqrt(len(fx)) * 2, fmt="s", color="#56B4E9",
                    ms=8, capsize=4, label="90 %, blocking modelled (fitted neighbours)")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("share of training samples blocked [%]")
    ax.set_ylabel("extra pointing error vs clean training [mrad]")
    ax.set_title("BA72: how much blocking does it take to hurt calibration? (8 draws)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(bt.RESULTS / "dose_response.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-only", action="store_true")
    args = ap.parse_args()
    from artist.util import set_logger_config
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not args.analysis_only:
        import gen_kr_dataset as gen
        import gen_study_dataset as gsd
        from blocking_detection_flux_ladder import LadderRenderer
        t0 = time.time()
        plan = build_plan()
        r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
        for d in DRAWS:
            prepare_draw(d, plan, r)
        log.info(f"datasets ready ({(time.time() - t0) / 60:.1f} min); training")
        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(lambda job: run_arm(*job), [(f"S{p}", d) for p in SHARES for d in DRAWS]))
        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(lambda job: run_arm(*job), [("F90", d) for d in DRAWS]))
    analyse()


if __name__ == "__main__":
    main()
