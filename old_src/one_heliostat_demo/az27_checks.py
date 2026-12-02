"""Two checks on AZ27 without the geometric initialisation (real data, realdata_v3 settings otherwise).

  s1const : Stage 1 from the ideal heliostat, 1000 epochs, constant learning rate (plateau decay disabled)
  s2      : Stage 2 (realdata_v3 v3 settings) starting from realdata_v3_nogeo_500/AZ27's Stage-1 checkpoint
Output: outputs/new_mapping_function/az27_checks/<mode>/
"""
import pathlib
import sys

import torch

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_here / "single_heliostat"))
import config as cfg  # noqa: E402
import train as tr  # noqa: E402

MODE = sys.argv[1]
NF = ROOT / "outputs" / "new_mapping_function"
OUT = NF / "az27_checks" / MODE
cfg.DATA_MODE = "real"
cfg.SURFACE_POINTS_PER_FACET = 25
cfg.TRAIN_RAYS = 10
tr._geometric_init = lambda *args, **kwargs: None   # no initialisation in both checks
if MODE == "s1const":
    cfg.STAGE1_EPOCHS = 1000
    cfg.MINI_BATCH_SIZE = 25
    cfg.ACTUATOR_STROKE_LR_MULT = 20.0
    cfg.STAGE1_PLATEAU_FACTOR = 1.0                 # >= 1 disables the plateau decay (constant LR)
    res = tr.run(heliostat_id="AZ27", dataset_dir=cfg.SYNTHETIC_DATASET_DIR, output_dir=OUT, cfg=cfg,
                 device=torch.device("cpu"), skip_stage2=True, make_plots=False)
    print("AZ27 s1 constant LR 1000 ep:", round(res["after_stage1"]["direction_mrad_median"], 2))
else:
    cfg.STAGE2_EPOCHS = 500
    cfg.STAGE2_LOSS = "focal_spot"
    cfg.STAGE2_REDUCTION = "soft_l1"
    cfg.STAGE2_SCHEDULE = "cosine"
    cfg.STAGE2_COSINE_MIN_FACTOR = 0.1
    cfg.STAGE2_BEST_MIN_EPOCH = 50
    cfg.STAGE2_PARAM_SET = "no_position"
    cfg.MINI_BATCH_SIZE = 1
    cfg.ACTUATOR_STROKE_LR_MULT = 1.0
    res = tr.run(heliostat_id="AZ27", dataset_dir=cfg.SYNTHETIC_DATASET_DIR, output_dir=OUT, cfg=cfg,
                 device=torch.device("cpu"), skip_stage2=False,
                 stage1_checkpoint=NF / "realdata_v3_nogeo_500" / "AZ27" / "stage1_checkpoint.pt", make_plots=False)
    print("AZ27 s2 from no-init s1:", round(res["after_stage1"]["direction_mrad_median"], 2), "->",
          round(res["after_stage2"]["direction_mrad_median"], 2))
