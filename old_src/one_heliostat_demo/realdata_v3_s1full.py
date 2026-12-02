"""Stage 1 with the Stage-2 parameter set on real data (with or without the geometric initialisation).

Identical to realdata_v3.py Stage 1 (forward-aim loss, soft L1, 100 epochs, mini-batch 25, joint-tilt LR 1e-3,
actuator a_i/b_i LR x20), except that the actuator offsets c_i and radii d_i are also optimised (at BASE_LR,
as in Stage 2). Translations and the heliostat position stay frozen, as in Stage 2 ("no_position").
With S1FULL_NOGEO=1 the geometric initialisation is skipped as in realdata_v3_nogeo.py.

Usage:  python realdata_v3_s1full.py AY39            S1FULL_NOGEO=1 python realdata_v3_s1full.py AY39
"""

from __future__ import annotations

import os
import pathlib
import sys

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_here / "single_heliostat"))

NOGEO = bool(os.environ.get("S1FULL_NOGEO"))
EPOCHS = int(os.environ.get("S1FULL_EPOCHS", "100"))
OUT_DIR = ROOT / "outputs" / "new_mapping_function" / (("realdata_v3_s1full_nogeo" if NOGEO else "realdata_v3_s1full") + ("" if EPOCHS == 100 else f"_{EPOCHS}"))


def _build_s1_optimizer_fullset(kinematic, cfg):
    import torch

    import train as tr
    opt = torch.optim.Adam(
        [
            {"params": kinematic.translation_deviation_parameters,     "lr": 0.0},
            {"params": kinematic.rotation_deviation_parameters,        "lr": cfg.S1_ORIENTATION_LR},
            {"params": kinematic.actuators.optimizable_parameters,     "lr": tr._actuator_lr(cfg)},
            {"params": kinematic.actuators.non_optimizable_parameters, "lr": cfg.BASE_LR},   # c_i, d_i: now free
            {"params": kinematic._base_position_deviation,             "lr": 0.0},
        ],
        lr=cfg.BASE_LR,
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=getattr(cfg, "STAGE1_PLATEAU_FACTOR", 0.5),
        patience=getattr(cfg, "STAGE1_PLATEAU_PATIENCE", 5),
        threshold=getattr(cfg, "STAGE1_PLATEAU_THRESHOLD", 1e-4), cooldown=3, min_lr=1e-8)
    return opt, sched


def run(hid: str) -> None:
    import torch

    import config as cfg
    import train as tr
    out = OUT_DIR / hid
    out.mkdir(parents=True, exist_ok=True)
    cfg.DATA_MODE = "real"
    cfg.SURFACE_POINTS_PER_FACET = 25
    cfg.TRAIN_RAYS = 10
    cfg.STAGE1_EPOCHS = EPOCHS
    cfg.MINI_BATCH_SIZE = 25
    cfg.ACTUATOR_STROKE_LR_MULT = 20.0
    tr._build_s1_optimizer = _build_s1_optimizer_fullset
    if NOGEO:
        tr._geometric_init = lambda *args, **kwargs: None
    res = tr.run(heliostat_id=hid, dataset_dir=cfg.SYNTHETIC_DATASET_DIR, output_dir=out, cfg=cfg,
                 device=torch.device("cpu"), skip_stage2=True, make_plots=False)
    print(f"{hid} ({'no init' if NOGEO else 'with init'}, stage-2 parameter set): stage 1 direction median "
          f"{res['after_stage1']['direction_mrad_median']:.2f} mrad")


if __name__ == "__main__":
    run(sys.argv[1])
