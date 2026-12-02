"""Direction error right after the geometric initialisation (real data, before Stage 1 trains).

Same setup as realdata_v3.py Stage 1, but with the Stage-1 learning rates set to 0 and one epoch, so the
evaluated kinematics are exactly the geometric initialisation (which keeps its own GEOMETRIC_INIT_LR).

Usage:  python realdata_v3_initonly.py AA23    |    python realdata_v3_initonly.py --aggregate
"""
from __future__ import annotations

import json
import pathlib
import sys

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_here / "single_heliostat"))
OUT_DIR = ROOT / "outputs" / "new_mapping_function" / "realdata_v3_initonly"
NF = ROOT / "outputs" / "new_mapping_function"


def run(hid: str) -> None:
    import torch

    import config as cfg
    import train as tr
    out = OUT_DIR / hid
    if (out / "results.json").exists():
        return
    cfg.DATA_MODE = "real"
    cfg.SURFACE_POINTS_PER_FACET = 25
    cfg.TRAIN_RAYS = 10
    cfg.STAGE1_EPOCHS = 1
    cfg.MINI_BATCH_SIZE = 25
    cfg.ACTUATOR_STROKE_LR_MULT = 20.0
    cfg.BASE_LR = 0.0
    cfg.S1_ORIENTATION_LR = 0.0
    res = tr.run(heliostat_id=hid, dataset_dir=cfg.SYNTHETIC_DATASET_DIR, output_dir=out, cfg=cfg,
                 device=torch.device("cpu"), skip_stage2=True, make_plots=False)
    print(f"{hid}: before {res['pre_training']['direction_mrad_median']:.1f}, "
          f"after init {res['after_stage1']['direction_mrad_median']:.2f} mrad")


def aggregate() -> None:
    import csv

    import numpy as np
    faults = {r["heliostat"] for r in csv.DictReader(open(NF / "realdata_v3" / "summary.csv")) if r["data_fault"] == "True"}
    rows = []
    for p in sorted(OUT_DIR.glob("*/results.json")):
        h = p.parent.name
        if h in faults or h == "AC25":
            continue
        r = json.loads(p.read_text())
        s1 = json.loads((NF / "realdata_v3" / h / "stage1" / "results.json").read_text())["after_stage1"]
        s2 = json.loads((NF / "realdata_v3" / h / "results.json").read_text())["after_stage2"]
        rows.append({"heliostat": h, "before": r["pre_training"]["direction_mrad_median"],
                     "after_init": r["after_stage1"]["direction_mrad_median"],
                     "after_stage1": s1["direction_mrad_median"], "after_stage2": s2["direction_mrad_median"]})
    with open(OUT_DIR / "initonly_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in ("before", "after_init", "after_stage1", "after_stage2"):
        v = np.array([r[k] for r in rows])
        print(f"{k:13s} median {np.median(v):7.2f}  IQR {np.percentile(v, 25):7.2f}-{np.percentile(v, 75):7.2f}  max {v.max():7.1f}")
    print("largest offsets:")
    for r in sorted(rows, key=lambda r: -r["before"])[:6]:
        print(f"  {r['heliostat']}: {r['before']:.0f} -> init {r['after_init']:.1f} -> s1 {r['after_stage1']:.2f} "
              f"-> s2 {r['after_stage2']:.2f}")


if __name__ == "__main__":
    aggregate() if sys.argv[1] == "--aggregate" else run(sys.argv[1])
