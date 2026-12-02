"""Re-train BA72 on synthetic data with per-epoch trail capture, for the convergence GIF.

The loss-study runs split Stage 1 and Stage 2 into separate processes and disable plotting, so no
single run holds both stages' trajectories. This one runs the two stages back to back on the M0
dataset (correct model: measured mirror shape, blocking in the data and in the model) with
STAGE1_TRAIL_PLOTS on and PLOT_EVERY 1, dumping one record per epoch of both stages.

Usage
-----
    python run_ba72_gif_training.py           # -> outputs/new_mapping_function/ba72_gif/
"""
from __future__ import annotations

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
import run_kr_loss_study as study  # noqa: E402
import train as tr  # noqa: E402

log = logging.getLogger("ba72_gif")

HELIOSTAT = "BA72"
CONDITION = "M0"                 # correct model, so the GIF shows the pipeline at its best
OUT = study.OUT_ROOT.parent / "ba72_gif"


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    variant, surface, blocking = study.CONDITIONS[CONDITION]
    study.base_cfg(blocking=blocking)
    cfg.STAGE2_LOSS = "focal_spot"
    cfg.PLOT_EVERY = 1              # one trail snapshot per epoch, both stages
    cfg.STAGE1_TRAIL_PLOTS = True   # Stage 1 normally skips the ray-traced capture
    cfg.DUMP_TRAIL_FRAMES = True

    t0 = time.time()
    res = tr.run(
        heliostat_id=HELIOSTAT,
        dataset_dir=study.dataset_dir(variant),
        output_dir=OUT,
        cfg=cfg,
        device=get_device(),
        skip_stage2=False,
        make_plots=True,            # the dump lives in the plotting block
        scenario_path=study.scenario_path(HELIOSTAT, surface),
        blocking=blocking,
        sunshape_std_mrad=study.calibrated_sunshape_std_mrad(HELIOSTAT),
    )
    log.info(f"done in {(time.time() - t0) / 60:.1f} min; "
             f"frames at {OUT / 'plots' / 'trail_frames.pt'}")
    log.info(f"final: {res.get('after_stage2')}")


if __name__ == "__main__":
    main()
