"""The paper's calibration (geometric init, Stage 1, Stage 2 v3) on the real data of the 41
heliostats DLR reports, on the PAINT benchmark DLR used (balanced, train 100 / validation 50),
so the DLR comparison is on the same test photos.

Stage 1 = the blocking study's: geometric init, forward-aim loss, soft L1, 100 epochs,
mini-batch 25, actuator LR x20 (blockmix_train.common_cfg(stage=1)).

Stage-2 settings = blocking_study/hr_v2_ba72.py "v3": focal-spot (centroid) loss, soft L1,
500 epochs, cosine decay to 0.1x, best validation epoch from epoch 50, batch size 1,
translations and heliostat position frozen. Default sun size, no blocking modelled.

Usage:
  python realdata_v3.py AA23            # one heliostat (Stage 1, then Stage 2)
  python realdata_v3.py --aggregate     # collect results.json -> summary.csv
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys
import time

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_here / "single_heliostat"))

OUT_DIR = ROOT / "outputs" / "new_mapping_function" / "realdata_v3"
STANDARD = ROOT / "outputs" / "new_mapping_function" / "standard_results" / "standard_results.csv"


def run(hid: str) -> None:
    import torch

    import config as cfg
    import train as tr

    out = OUT_DIR / hid
    if (out / "results.json").exists():
        print(f"[SKIP] {hid}")
        return
    out.mkdir(parents=True, exist_ok=True)
    s1 = out / "stage1"
    cfg.DATA_MODE = "real"
    cfg.SURFACE_POINTS_PER_FACET = 25
    cfg.TRAIN_RAYS = 10
    t0 = time.time()
    if not (s1 / "stage1_checkpoint.pt").exists():
        s1.mkdir(parents=True, exist_ok=True)
        cfg.STAGE1_EPOCHS = 100
        cfg.MINI_BATCH_SIZE = 25
        cfg.ACTUATOR_STROKE_LR_MULT = 20.0
        tr.run(heliostat_id=hid, dataset_dir=cfg.SYNTHETIC_DATASET_DIR, output_dir=s1, cfg=cfg,
               device=torch.device("cpu"), skip_stage2=True, make_plots=False)
    cfg.STAGE2_EPOCHS = 500
    cfg.STAGE2_LOSS = "focal_spot"
    cfg.STAGE2_REDUCTION = "soft_l1"
    cfg.STAGE2_SCHEDULE = "cosine"
    cfg.STAGE2_COSINE_MIN_FACTOR = 0.1
    cfg.STAGE2_BEST_MIN_EPOCH = 50
    cfg.STAGE2_PARAM_SET = "no_position"
    cfg.MINI_BATCH_SIZE = 1
    cfg.ACTUATOR_STROKE_LR_MULT = 1.0
    res = tr.run(heliostat_id=hid, dataset_dir=cfg.SYNTHETIC_DATASET_DIR, output_dir=out, cfg=cfg,
                 device=torch.device("cpu"), skip_stage2=False,
                 stage1_checkpoint=s1 / "stage1_checkpoint.pt", make_plots=False)
    print(f"{hid}: {(time.time() - t0) / 60:.1f} min, direction median "
          f"{res['after_stage1']['direction_mrad_median']:.2f} -> "
          f"{res['after_stage2']['direction_mrad_median']:.2f} mrad")


def aggregate() -> None:
    import pandas as pd

    std = pd.read_csv(STANDARD).set_index("heliostat")
    rows = []
    for p in sorted(OUT_DIR.glob("*/results.json")):
        r = json.loads(p.read_text())
        h = r["heliostat_id"]
        rows.append({"heliostat": h, "n_test": r["n_test"],
                     **{f"s1_{k}": r["after_stage1"][k] for k in
                        ("direction_mrad_median", "direction_mrad_mean", "centroid_mrad_median", "centroid_mrad_mean")},
                     **{f"s2_{k}": r["after_stage2"][k] for k in
                        ("direction_mrad_median", "direction_mrad_mean", "centroid_mrad_median", "centroid_mrad_mean")},
                     "dlr_direction_mrad_median": std.loc[h, "mathias_direction_mrad_median"],
                     "dlr_direction_mrad_mean": std.loc[h, "mathias_direction_mrad_mean"],
                     "data_fault": bool(std.loc[h, "data_fault"])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "summary.csv", index=False)
    c = df[~df.data_fault]
    print(f"{len(df)} heliostats done, {len(c)} without data faults")
    for col in ("dlr_direction_mrad_median", "s1_direction_mrad_median", "s2_direction_mrad_median"):
        print(f"  {col}: field median {c[col].median():.2f}, field mean {c[col].mean():.2f}")
    print(f"  stage 2 better than DLR on {(c.s2_direction_mrad_median < c.dlr_direction_mrad_median).sum()}/{len(c)}")
    print(f"  stage 2 better than stage 1 on {(c.s2_direction_mrad_median < c.s1_direction_mrad_median).sum()}/{len(c)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    if sys.argv[1] == "--aggregate":
        aggregate()
    else:
        run(sys.argv[1])
