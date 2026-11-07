"""Ablation of the geometric initialisation on real data: realdata_v3's Stage 1 without the initialisation.

Everything is identical to realdata_v3.py Stage 1 (forward-aim loss, soft L1, 100 epochs, mini-batch 25,
actuator LR x20, orientation-only parameter set, joint-tilt LR 1e-3), except that the geometric
initialisation step itself is replaced by a no-op, so Stage 1 starts from the ideal kinematics.
cfg.GEOMETRIC_INIT stays True on purpose: in train.py it also selects the Stage-1 learning rates and the
frozen parameters, which must not change in this comparison.

Usage:
  python realdata_v3_nogeo.py AA23          # one heliostat (Stage 1 only)
  python realdata_v3_nogeo.py --aggregate   # with vs without the initialisation -> nogeo_summary.csv
  NOGEO_EPOCHS=500 python realdata_v3_nogeo.py AA23   # longer Stage 1 -> realdata_v3_nogeo_500/
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(_here / "single_heliostat"))

EPOCHS = int(os.environ.get("NOGEO_EPOCHS", "100"))
OUT_DIR = ROOT / "outputs" / "new_mapping_function" / ("realdata_v3_nogeo" if EPOCHS == 100 else f"realdata_v3_nogeo_{EPOCHS}")
WITH_INIT = ROOT / "outputs" / "new_mapping_function" / "realdata_v3"
NOT_CONVERGED_MRAD = 10.0


def run(hid: str) -> None:
    import torch

    import config as cfg
    import train as tr

    out = OUT_DIR / hid
    if (out / "results.json").exists():
        print(f"[SKIP] {hid}")
        return
    out.mkdir(parents=True, exist_ok=True)
    cfg.DATA_MODE = "real"
    cfg.SURFACE_POINTS_PER_FACET = 25
    cfg.TRAIN_RAYS = 10
    cfg.STAGE1_EPOCHS = EPOCHS
    cfg.MINI_BATCH_SIZE = 25
    cfg.ACTUATOR_STROKE_LR_MULT = 20.0
    assert cfg.GEOMETRIC_INIT and cfg.GEOMETRIC_INIT_ORIENTATION_ONLY
    tr._geometric_init = lambda *args, **kwargs: None   # the only change: no initialisation
    res = tr.run(heliostat_id=hid, dataset_dir=cfg.SYNTHETIC_DATASET_DIR, output_dir=out, cfg=cfg,
                 device=torch.device("cpu"), skip_stage2=True, make_plots=False)
    print(f"{hid}: stage 1 without init, direction median {res['after_stage1']['direction_mrad_median']:.2f} mrad")


def aggregate() -> None:
    import csv

    import numpy as np

    faults = {r["heliostat"] for r in csv.DictReader(open(WITH_INIT / "summary.csv")) if r["data_fault"] == "True"}
    rows = []
    for p in sorted(OUT_DIR.glob("*/results.json")):
        h = p.parent.name
        if h in faults or h == "AC25":
            continue
        no = json.loads(p.read_text())["after_stage1"]["direction_mrad_median"]
        w = json.loads((WITH_INIT / h / "stage1" / "results.json").read_text())["after_stage1"]["direction_mrad_median"]
        pre = json.loads(p.read_text())["pre_training"]["direction_mrad_median"]
        rows.append({"heliostat": h, "pre_mrad": pre, "with_init_mrad": w, "without_init_mrad": no})
    with open(OUT_DIR / "nogeo_summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    w = np.array([r["with_init_mrad"] for r in rows])
    no = np.array([r["without_init_mrad"] for r in rows])
    print(f"{len(rows)} heliostats")
    print(f"  with init:    median {np.median(w):.2f}, not converged (> {NOT_CONVERGED_MRAD} mrad) {(w > NOT_CONVERGED_MRAD).sum()}")
    print(f"  without init: median {np.median(no):.2f}, not converged (> {NOT_CONVERGED_MRAD} mrad) {(no > NOT_CONVERGED_MRAD).sum()}")
    for r in rows:
        if r["without_init_mrad"] > NOT_CONVERGED_MRAD:
            print(f"    {r['heliostat']}: before {r['pre_mrad']:.0f}, without init {r['without_init_mrad']:.1f}, "
                  f"with init {r['with_init_mrad']:.2f} mrad")


if __name__ == "__main__":
    if sys.argv[1] == "--aggregate":
        aggregate()
    else:
        run(sys.argv[1])
