"""Blocked-sample experiment in the 3-tilt world (BA72): the full pipeline end to end, then retraining.

The first blockmix experiment (blockmix_ba72.py / blockmix_train.py) used one fixed sun size and one
tilt shared by all neighbours. Here the data come from the harder world of sunblock_pipeline_ba72.py:
sun size random 3-4 mrad per photo, each real blocker (AZ70, AZ71, BA71) with its own random tilt,
the same 24 of 49 train photos blocked (50 %). Val/test stay clean (copied from defl_free).

Per draw, under datasets/synthetic/ba72_blockmix_s<draw>/:
  sunvar/           blocked photos as-is (+ truth.json, detector_scores.json)          -> arm B3
  sunvar_clean/     the same photos, same sun, rendered without blocking                -> arm A3
  sunvar_detected/  sunvar minus the photos the detector flags                          -> arm D3
  sunvar/blocker_spec3_true.json    true 3 tilts per blocked photo                      -> arm E3
  sunvar/blocker_spec3_fitted.json  3 tilts fitted per flagged photo (step 3)           -> arm F3

Pipeline (no ground truth): sun size by variance -> detector (flag limit = this draw's blockmix
limit, calibrated on the other draws' clean sets) -> 3-tilt fit on flagged photos only.
Training: blockmix_train.py (fixed calibrated sun 3.36 mrad in every arm; E3/F3 reuse D3's Stage 1).

Usage
-----
    python blockmix3_ba72.py 0            # prepare + train draw 0
    python blockmix3_ba72.py 1 2 --prepare-only
    python blockmix3_ba72.py --stats-only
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
import torch

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

log = logging.getLogger("blockmix3")

REMOVAL_ARMS = ("A3", "B3", "D3")
MODELLING_ARMS = ("E3", "F3")
PARALLEL = 3
COMPARISONS = (("B3", "A3", "blocking hurts (B3 vs A3)"),
               ("D3", "B3", "detected removal helps (D3 vs B3)"),
               ("F3", "B3", "fitted 3-tilt modelling helps (F3 vs B3)"),
               ("E3", "B3", "true 3-tilt modelling helps (E3 vs B3)"),
               ("D3", "A3", "detected removal vs clean (D3 vs A3)"),
               ("F3", "A3", "fitted modelling vs clean (F3 vs A3)"),
               ("F3", "E3", "fitted vs true neighbours (F3 vs E3)"))


def configure(draw: int):
    """Point sunblock_pipeline_ba72 at one draw (draw 0 = the existing pipeline run, unchanged)."""
    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    import sunblock_pipeline_ba72 as sp
    sp.DRAW = draw
    if draw != 0:
        sp.SUN_SEED, sp.TILT_SEED = 2024 + 1000 * draw, 7 + 1000 * draw
        sp.OUT = bm.root(draw) / "sunvar" / "pipeline"
    else:
        sp.OUT = gen._ROOT / "new_outputs" / "BA72" / "sunblock_pipeline"
        sp.Z_LIMIT = 7.576
    if draw != 0:
        sp.Z_LIMIT = json.loads((bm.root(draw) / bm.mix() / "detector.json").read_text())["summary"]["z_limit"]
    sp.OUT.mkdir(parents=True, exist_ok=True)
    return sp


def _copy_without(src: pathlib.Path, dst: pathlib.Path, remove: set[int]) -> int:
    import blockmix_ba72 as bm
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("train"))
    (dst / "train" / bm.HID).mkdir(parents=True)
    k = 0
    for d in sorted((src / "train" / bm.HID).iterdir()):
        if int(d.name) not in remove:
            shutil.copytree(d, dst / "train" / bm.HID / f"{k:04d}")
            k += 1
    return k


def prepare(draw: int) -> None:
    from artist.util import get_device

    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    import gen_study_dataset as gsd
    from blockmix_ba72 import _spec_json
    from blocking_detection_flux_ladder import LadderRenderer
    from blocking_utils import blocker_rotation_facing_direction, sample_key

    device = get_device()
    sp = configure(draw)
    base = bm.root(draw)
    t0 = time.time()
    if not (sp.data_dir() / "truth.json").exists():
        sp.generate(device)
        log.info(f"s{draw}: sunvar dataset generated ({(time.time() - t0) / 60:.1f} min)")
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    if not (sp.data_dir() / "detector_scores.json").exists():
        sp.estimate(r)
        log.info(f"s{draw}: sun size + detector done ({(time.time() - t0) / 60:.1f} min)")
    scores = json.loads((sp.data_dir() / "detector_scores.json").read_text())
    truth = json.loads((sp.data_dir() / "truth.json").read_text())
    flagged = {x["train_index"] for x in scores if x["z_max"] > sp.Z_LIMIT}
    blocked = {t["train_index"] for t in truth if t["blocked"]}
    log.info(f"s{draw}: limit {sp.Z_LIMIT:.2f}; caught {len(flagged & blocked)}/{len(blocked)}, "
             f"false alarms {len(flagged - blocked)}/{len(truth) - len(blocked)}")
    rec_path = sp.OUT / "records.json"
    if not rec_path.exists():
        sp.fit(r, only=flagged)
        log.info(f"s{draw}: 3-tilt fit on {len(flagged)} flagged photos done ({(time.time() - t0) / 60:.1f} min)")
    records = {x["train_index"]: x for x in json.loads(rec_path.read_text())}

    world = sp.SunVarWorld(draw, device)
    s0 = world.boundaries["train"][0]
    clean = base / "sunvar_clean" / "dataset"
    if not (base / "sunvar_clean" / "done").exists():  # clean twin: same photos and sun, no blocking
        if clean.parent.exists():
            shutil.rmtree(clean.parent)
        shutil.copytree(sp.data_dir() / "dataset", clean)
        for t in truth:
            if t["blocked"]:
                world.set_sun(t["sun_mrad"])
                flux, _, cen = world.render_tilts(s0 + t["train_index"], None)
                bm._save_sample(clean / "train" / bm.HID / f"{t['train_index']:04d}", flux, cen)
        (base / "sunvar_clean" / "done").write_text("")
    kept = _copy_without(sp.data_dir() / "dataset", base / "sunvar_detected" / "dataset", flagged)
    (base / "sunvar_detected" / "removed.json").write_text(json.dumps(sorted(flagged)))
    log.info(f"s{draw}: sunvar_detected keeps {kept} train photos")

    name_row = {n: j for j, n in enumerate(world.hg.names)}
    spec, rows_out = {}, []  # true: each real blocker at its own generated tilt
    for t in truth:
        if not t["blocked"]:
            continue
        i = s0 + t["train_index"]
        los = world.spots[i, :3].detach().cpu() - world.hel_pos
        spec[sample_key(world.rays[i])] = {name_row[n]: blocker_rotation_facing_direction(los, tilt)
                                           for n, tilt in t["tilts"].items()}
        rows_out.append({"train_index": t["train_index"], "tilts": t["tilts"], "blocked_pct": t["blocked_pct"]})
    (sp.data_dir() / "blocker_spec3_true.json").write_text(
        json.dumps(_spec_json(spec, {"samples": rows_out}), indent=1))

    spec, rows_out = {}, []  # fitted: flagged photos whose fit beat "no blocking"
    for k in sorted(flagged):
        rec = records[k]
        if not rec["fit_tilts"]:
            continue
        cal = json.loads((sp.data_dir() / "dataset" / "train" / bm.HID / f"{k:04d}" /
                          "calibration_properties.json").read_text())
        los = torch.tensor(cal["focal_spot_enu"][:3], dtype=torch.float) - world.hel_pos
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float)
        spec[sample_key(sun)] = {name_row[n]: blocker_rotation_facing_direction(los, tilt)
                                 for n, tilt in rec["fit_tilts"].items()}
        rows_out.append({"train_index": k, "fit_tilts": rec["fit_tilts"], "fit_pct": rec["fit_pct"],
                         "true_pct": rec["true_pct"]})
    (sp.data_dir() / "blocker_spec3_fitted.json").write_text(
        json.dumps(_spec_json(spec, {"samples": rows_out}), indent=1))
    log.info(f"s{draw}: specs written (true {len(blocked)}, fitted {len(spec)}); "
             f"prepared in {(time.time() - t0) / 60:.1f} min")


def run_arm(arm: str, draw: int) -> int:
    import blockmix_train as bt
    log_path = bt.OUT_ROOT / f"s{draw}" / f"{arm}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as fh:
        code = subprocess.call([sys.executable, str(_here / "blockmix_train.py"), "run", arm, str(draw)],
                               stdout=fh, stderr=subprocess.STDOUT, cwd=str(_here))
    log.info(f"  {arm} s{draw} exit {code} ({(time.time() - t0) / 60:.1f} min)")
    return code


def train(draws: list[int]) -> None:
    with ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(lambda job: run_arm(*job), [(a, d) for d in draws for a in REMOVAL_ARMS]))
    with ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(lambda job: run_arm(*job), [(a, d) for d in draws for a in MODELLING_ARMS]))


def stats() -> None:
    import blockmix_train as bt
    res = {}
    for path in sorted(bt.OUT_ROOT.glob("s*/*3/results.json")):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    arms = [a for a in (*REMOVAL_ARMS, *MODELLING_ARMS) if a in res]
    draws = sorted({d for v in res.values() for d in v})
    lines = ["# BA72 blockmix, 3-tilt world (sun 3-4 mrad per photo, each neighbour its own tilt, 50 % blocked)", "",
             "Value = median pointing error at the target over the 20 held-out clean samples [mrad].", "",
             "| draw | " + " | ".join(bt.ARM_LABELS[a] for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for d in draws:
        lines.append(f"| {d} | " + " | ".join(f"{res[a][d]:.3f}" if d in res[a] else "-" for a in arms) + " |")
    if len(draws) >= 2:
        from scipy import stats as st
        lines += ["", "| comparison | draws | mean difference [mrad] | 95 % CI | paired t p | Wilcoxon p | "
                  "first arm lower in |", "|---|---|---|---|---|---|---|"]
        for a, b, name in COMPARISONS:
            ds = sorted(set(res.get(a, {})) & set(res.get(b, {})))
            if len(ds) < 2:
                continue
            diff = np.array([res[a][d] - res[b][d] for d in ds])
            t = st.ttest_rel([res[a][d] for d in ds], [res[b][d] for d in ds])
            half = st.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            w = st.wilcoxon(diff).pvalue if len(diff) >= 5 else float("nan")
            lines.append(f"| {name} | {len(ds)} | {diff.mean():+.3f} | [{diff.mean() - half:+.3f}, "
                         f"{diff.mean() + half:+.3f}] | {t.pvalue:.4f} | {w:.4f} | {int((diff < 0).sum())}/{len(diff)} |")
    out = bt.RESULTS / "blockmix3.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("draws", nargs="*", type=int)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()
    from artist.util import set_logger_config
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "sunblock", "blockmix"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not args.stats_only:
        ready = []
        for d in args.draws:
            try:
                prepare(d)
                ready.append(d)
            except Exception:  # one failing draw must not stop the night's run
                log.exception(f"s{d}: preparation failed, skipped")
        if not args.prepare_only:
            train(ready)
    stats()


if __name__ == "__main__":
    main()
