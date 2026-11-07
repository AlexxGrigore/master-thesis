"""Two-stage KR training with each Stage-2 loss, under controlled model error (M0-M4).

Companion to `loss_axis_bias.py`. That one measures each loss's bias by starting AT the true
parameters; this one runs the real pipeline end to end (Stage 1 forward-aim, then Stage 2 on one
image loss) from the nominal kinematics, so it answers "which loss reconstructs best in practice".

Conditions (datasets from `gen_kr_dataset.py`, all with the same theta*):

    M0  dataset defl_block  model: deflectometry + blocking      correct model
    M1  dataset defl_block  model: ideal surface + blocking      surface error
    M2  dataset defl_block  model: deflectometry, no blocking    missing blocking
    M3  dataset defl_free   model: deflectometry, no blocking    correct, no blocking anywhere
    M4  dataset ideal_free  model: ideal surface, no blocking    idealized floor

Stage 1 never ray-traces, so it is run ONCE per (heliostat, dataset variant) and every condition
and loss sharing that dataset starts from the same checkpoint: Stage-2 differences are the loss
alone. Passive neighbours are aimed at the receiver, matching the datasets.

Image preprocessing (measured and predicted alike): peak-normalize, 2 bilinear up/down rounds,
Gaussian sigma 4.5, peak-normalize -- the level that matches real PAINT image roughness
(new_outputs/real_image_noise/PREPROC_MATCH.md).

Usage
-----
    python run_kr_loss_study.py stage1 BA72 --variant defl_block
    python run_kr_loss_study.py stage2 BA72 --condition M0 --loss focal_spot
    python run_kr_loss_study.py aggregate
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
from gen_kr_dataset import DATASET_ROOT, SCENARIO_ROOT  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
OUT_ROOT = _ROOT / "outputs" / "new_mapping_function" / "kr_loss_study"
HELIOSTATS = ("AA23", "AE32", "AF46", "AI38", "AO29", "AY37", "BA72", "BC60", "BE25", "BE37")
# 30 more heliostats, projection vs focal_spot on M0-M2 only, to settle whether the tie between
# them is real (10 heliostats gave a 0.003 mrad difference, p 0.43).
EXTRA_HELIOSTATS = ("AC34", "AC39", "AD30", "AD45", "AE25", "AG37", "AH32", "AK25", "AK29", "AL36", "AM55", "AO36", "AP31", "AP44", "AQ26", "AY36", "AY43", "AY56", "AY68", "BA28", "BB72", "BC63", "BD34", "BD39", "BE30", "BF26", "BF37", "BG56", "BG65", "BH49")
ALL_HELIOSTATS = HELIOSTATS + EXTRA_HELIOSTATS
LOSSES = ("focal_spot", "contour", "pixel", "projection")
# condition -> (dataset variant, model surface, blocking in the training model)
CONDITIONS = {
    "M0": ("defl_block", "real", True),
    "M1": ("defl_block", "ideal", True),
    "M2": ("defl_block", "real", False),
    "M3": ("defl_free", "real", False),
    "M4": ("ideal_free", "ideal", False),
}
SURFACE_POINTS = 25
TRAIN_RAYS = 10
STAGE1_EPOCHS = 100
STAGE2_EPOCHS = 100
DISPLAY_RAYS = 10          # evaluation traces every test sample in ONE batch, so 50 rays peaked
                           # at ~6 GB per process and 10 parallel runs panicked the machine
PREPROC_SIGMA = 4.5
PREPROC_ROUNDS = 2


def scenario_path(hid: str, surface: str) -> pathlib.Path:
    return SCENARIO_ROOT / hid / ("scenario.h5" if surface == "real" else "scenario_ideal_matched.h5")


def dataset_dir(variant: str) -> pathlib.Path:
    return DATASET_ROOT / variant / "dataset"


def stage1_dir(hid: str, variant: str) -> pathlib.Path:
    return OUT_ROOT / hid / f"stage1_{variant}"


def stage2_dir(hid: str, condition: str, loss: str) -> pathlib.Path:
    return OUT_ROOT / hid / f"stage2_{condition}_{loss}"


def base_cfg(blocking: bool) -> None:
    cfg.DATA_MODE = "synthetic"
    cfg.USE_FIXED_SPLIT = True          # honour the dataset's own train/val/test split
    cfg.SURFACE_POINTS_PER_FACET = SURFACE_POINTS
    cfg.TRAIN_RAYS = TRAIN_RAYS
    cfg.DISPLAY_RAYS = DISPLAY_RAYS
    cfg.STAGE1_EPOCHS = STAGE1_EPOCHS
    cfg.STAGE2_EPOCHS = STAGE2_EPOCHS
    cfg.PREDICTED_FLUX_BLUR_SIGMA = PREPROC_SIGMA
    cfg.PREDICTED_FLUX_DENOISE_ROUNDS = PREPROC_ROUNDS
    cfg.BLOCKER_TARGET_NAME = "receiver"
    cfg.MINI_BATCH_SIZE = 1 if blocking else 25


def run_stage1(hid: str, variant: str, device) -> dict:
    if (stage1_dir(hid, variant) / "stage1_checkpoint.pt").exists():
        log.info(f"[SKIP] stage1 {hid}/{variant} already done")
        return {"skipped": True}
    _, surface, _ = next(v for k, v in CONDITIONS.items() if v[0] == variant)
    base_cfg(blocking=False)            # Stage 1 never ray-traces
    out = stage1_dir(hid, variant)
    t0 = time.time()
    res = tr.run(
        heliostat_id=hid, dataset_dir=dataset_dir(variant), output_dir=out, cfg=cfg, device=device,
        skip_stage2=True, make_plots=False,
        scenario_path=scenario_path(hid, "real" if variant != "ideal_free" else "ideal"),
        sunshape_std_mrad=calibrated_sunshape_std_mrad(hid),
    )
    res["minutes"] = (time.time() - t0) / 60.0
    (out / "stage1_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"{hid}/{variant} stage1: {res['minutes']:.1f} min")
    return res


def run_stage2(hid: str, condition: str, loss: str, device) -> dict:
    if (stage2_dir(hid, condition, loss) / "stage2_summary.json").exists():
        log.info(f"[SKIP] stage2 {hid}/{condition}/{loss} already done")
        return {"skipped": True}
    variant, surface, blocking = CONDITIONS[condition]
    ckpt = stage1_dir(hid, variant) / "stage1_checkpoint.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} missing -- run stage1 for {hid}/{variant} first")
    base_cfg(blocking=blocking)
    cfg.STAGE2_LOSS = loss
    out = stage2_dir(hid, condition, loss)
    t0 = time.time()
    res = tr.run(
        heliostat_id=hid, dataset_dir=dataset_dir(variant), output_dir=out, cfg=cfg, device=device,
        skip_stage2=False, make_plots=False, stage1_checkpoint=ckpt,
        scenario_path=scenario_path(hid, surface), blocking=blocking,
        sunshape_std_mrad=calibrated_sunshape_std_mrad(hid),
    )
    res["minutes"] = (time.time() - t0) / 60.0
    res["condition"], res["loss"], res["heliostat"] = condition, loss, hid
    (out / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"{hid}/{condition}/{loss}: {res['minutes']:.1f} min")
    return res


def aggregate() -> None:
    rows = []
    for hid in ALL_HELIOSTATS:
        for c in CONDITIONS:
            for loss in LOSSES:
                p = stage2_dir(hid, c, loss) / "stage2_summary.json"
                if p.exists():
                    rows.append(json.loads(p.read_text()))
    if not rows:
        log.warning("no results yet")
        return
    out = _ROOT / "new_outputs" / "kr_loss_study"
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw_results.json").write_text(json.dumps(rows, indent=2, default=str))
    log.info(f"{len(rows)} stage-2 results -> {out / 'raw_results.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("stage1", "stage2", "aggregate"))
    ap.add_argument("heliostat", nargs="?")
    ap.add_argument("--variant", choices=("defl_block", "defl_free", "ideal_free"))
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
        run_stage1(args.heliostat, args.variant, device)
    else:
        run_stage2(args.heliostat, args.condition, args.loss, device)


if __name__ == "__main__":
    main()
