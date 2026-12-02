"""Regenerate BA72's sample-0 flux GIFs at one frame per epoch, ~10s each.

Reuses the cached Stage-1 checkpoint (no need to redo Stage 1) and reruns
Stage 2 for centroid/contour/projection(pure) with PLOT_EVERY=1 so the trail
captures every epoch instead of every 10th. Writes to a separate output dir
so the established blocked_*_orientation results are untouched.

Usage
-----
    python gif_per_epoch_ba72.py centroid
    python gif_per_epoch_ba72.py contour
    python gif_per_epoch_ba72.py projection
"""

from __future__ import annotations

import sys

import torch

from paired_centroid_study import DATA, OUT, SCENARIO, configuration, experiment
import train as training

LOSS_TYPE = sys.argv[1]
assert LOSS_TYPE in ("centroid", "contour", "projection")
loss_type = "focal_spot" if LOSS_TYPE == "centroid" else LOSS_TYPE

cfg = configuration(orientation_only=True, loss_type=loss_type)
cfg.PLOT_EVERY = 1
if LOSS_TYPE == "projection":
    cfg.PROJECTION_CDF_WEIGHT = 1.0

torch.set_num_threads(1)
result = training.run(
    experiment.HELIOSTAT,
    DATA / "blocked",
    OUT / "gif_per_epoch" / LOSS_TYPE,
    cfg,
    torch.device("cpu"),
    skip_stage2=False,
    stage1_checkpoint=OUT / "stage1" / "stage1_checkpoint.pt",
    scenario_path=SCENARIO,
    blocking=False,
    make_plots=True,
)
print(f"Done: {LOSS_TYPE}")
