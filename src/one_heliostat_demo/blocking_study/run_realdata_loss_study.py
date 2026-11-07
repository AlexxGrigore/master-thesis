"""Two-stage KR on REAL PAINT data with each Stage-2 loss, under controlled model error.

The synthetic companion (`run_kr_loss_study.py`) can score a loss against the true reflection axis,
because theta* is known. Real data has no truth, so the primary metric here is the direction error:
the angle between the beam the trained kinematics reflects at the recorded motor position and the
direction to the observed centroid. It uses the kinematic normal only, with no image comparison, so
it does not favour the loss that happens to be trained on image agreement.

Conditions (the dataset is fixed, being real; only the model changes):

    R0  ideal surface,    no blocking modelled
    R1  deflectometry,    no blocking modelled
    R2  deflectometry,    blocking modelled, neighbours aimed at the receiver

Scenarios come from `scenarios/neighbourhoods_trim/`, which carry only the neighbours measured to
block (`new_outputs/realdata_blocking_prestudy/`). AE32 keeps none, so its R2 equals its R1 by
construction and is not run.

Stage 1 is the forward-aim point model and never ray-traces, so it runs ONCE per heliostat and
every condition and loss starts from that same checkpoint: Stage-2 differences are the loss alone.

Usage
-----
    python run_realdata_loss_study.py stage1 BA72
    python run_realdata_loss_study.py stage2 BA72 --condition R2 --loss projection
    python run_realdata_loss_study.py aggregate
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.util import get_device, set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
import train as tr  # noqa: E402
from be25_centroid_scatter_no_blocking import calibrated_sunshape_std_mrad  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
OUT_ROOT = _ROOT / "outputs" / "new_mapping_function" / "kr_realdata_loss_study"
SCENARIO_ROOT = _ROOT / "scenarios" / "neighbourhoods_trim"
BENCHMARK = "benchmark_split-balanced_train-50_validation-20"
HELIOSTATS = ("AA23", "AE32", "AF46", "AI38", "AO29", "AY37", "BA72", "BC60", "BE25", "BE37")
NO_BLOCKING = ("AE32",)     # nothing in front of it ever blocks, so R2 would reproduce R1
LOSSES = ("focal_spot", "contour", "pixel", "projection")
# condition -> (model surface, blocking modelled)
CONDITIONS = {"R0": ("ideal", False), "R1": ("real", False), "R2": ("real", True)}
SURFACE_POINTS = 25
TRAIN_RAYS = 10
DISPLAY_RAYS = 10
STAGE1_EPOCHS = 100
STAGE2_EPOCHS = 100
PREPROC_SIGMA = 4.5
PREPROC_ROUNDS = 2


def scenario_path(hid: str, surface: str) -> pathlib.Path:
    return SCENARIO_ROOT / hid / ("scenario.h5" if surface == "real" else "scenario_ideal_matched.h5")


def stage1_dir(hid: str) -> pathlib.Path:
    return OUT_ROOT / hid / "stage1"


def stage2_dir(hid: str, condition: str, loss: str) -> pathlib.Path:
    return OUT_ROOT / hid / f"stage2_{condition}_{loss}"


def base_cfg(blocking: bool) -> None:
    base = pathlib.Path(cfg.PAINT_DIR)
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True          # honour the benchmark's own 50/20/20, no re-pooling
    cfg.BENCHMARK_NAME = BENCHMARK
    cfg.BENCHMARK_CSV = base / "splits" / f"{BENCHMARK}.csv"
    cfg.CALIBRATION_DIR = base / BENCHMARK / "calibration_properties"
    cfg.REAL_FLUX_DIR = base / BENCHMARK / "flux_image"
    cfg.CENTROID_METHOD = "UTIS"
    cfg.TARGET_FILTER = None
    cfg.AUTO_MOTOR_OFFSET = False       # identical for every loss, so it cannot skew the comparison
    cfg.SURFACE_POINTS_PER_FACET = SURFACE_POINTS
    cfg.TRAIN_RAYS = TRAIN_RAYS
    cfg.DISPLAY_RAYS = DISPLAY_RAYS
    cfg.STAGE1_EPOCHS = STAGE1_EPOCHS
    cfg.STAGE2_EPOCHS = STAGE2_EPOCHS
    cfg.PREDICTED_FLUX_BLUR_SIGMA = PREPROC_SIGMA
    cfg.PREDICTED_FLUX_DENOISE_ROUNDS = PREPROC_ROUNDS
    cfg.BLOCKER_TARGET_NAME = "receiver"
    cfg.MINI_BATCH_SIZE = 1 if blocking else 25


def run_stage1(hid: str, device) -> dict:
    out = stage1_dir(hid)
    if (out / "stage1_checkpoint.pt").exists():
        log.info(f"[SKIP] stage1 {hid} already done")
        return {"skipped": True}
    base_cfg(blocking=False)            # Stage 1 never ray-traces
    t0 = time.time()
    res = tr.run(heliostat_id=hid, dataset_dir=out, output_dir=out, cfg=cfg, device=device,
                 skip_stage2=True, make_plots=False,
                 scenario_path=scenario_path(hid, "real"),
                 sunshape_std_mrad=calibrated_sunshape_std_mrad(hid))
    res["minutes"] = (time.time() - t0) / 60.0
    (out / "stage1_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"{hid} stage1: {res['minutes']:.1f} min")
    return res


def run_stage2(hid: str, condition: str, loss: str, device) -> dict:
    out = stage2_dir(hid, condition, loss)
    if (out / "stage2_summary.json").exists():
        log.info(f"[SKIP] stage2 {hid}/{condition}/{loss} already done")
        return {"skipped": True}
    if condition == "R2" and hid in NO_BLOCKING:
        raise ValueError(f"{hid}: no measured blockers, R2 is R1 by construction")
    surface, blocking = CONDITIONS[condition]
    ckpt = stage1_dir(hid) / "stage1_checkpoint.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} missing -- run stage1 for {hid} first")
    base_cfg(blocking=blocking)
    cfg.STAGE2_LOSS = loss
    t0 = time.time()
    res = tr.run(heliostat_id=hid, dataset_dir=out, output_dir=out, cfg=cfg, device=device,
                 skip_stage2=False, make_plots=False, stage1_checkpoint=ckpt,
                 scenario_path=scenario_path(hid, surface), blocking=blocking,
                 sunshape_std_mrad=calibrated_sunshape_std_mrad(hid))
    res["minutes"] = (time.time() - t0) / 60.0
    res["condition"], res["loss"], res["heliostat"] = condition, loss, hid
    (out / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"{hid}/{condition}/{loss}: {res['minutes']:.1f} min")
    return res


def aggregate() -> None:
    rows = []
    for hid in HELIOSTATS:
        for c in CONDITIONS:
            for loss in LOSSES:
                p = stage2_dir(hid, c, loss) / "stage2_summary.json"
                if p.exists():
                    rows.append(json.loads(p.read_text()))
    if not rows:
        log.warning("no results yet")
        return
    out = _ROOT / "new_outputs" / "kr_realdata_loss_study"
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw_results.json").write_text(json.dumps(rows, indent=2, default=str))
    log.info(f"{len(rows)} stage-2 results -> {out / 'raw_results.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("stage1", "stage2", "aggregate"))
    ap.add_argument("heliostat", nargs="?")
    ap.add_argument("--condition", choices=sorted(CONDITIONS))
    ap.add_argument("--loss", choices=LOSSES)
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.epochs:
        global STAGE1_EPOCHS, STAGE2_EPOCHS
        STAGE1_EPOCHS = STAGE2_EPOCHS = args.epochs
    device = get_device()
    if args.action == "aggregate":
        aggregate()
    elif args.action == "stage1":
        run_stage1(args.heliostat, device)
    else:
        run_stage2(args.heliostat, args.condition, args.loss, device)


if __name__ == "__main__":
    main()
