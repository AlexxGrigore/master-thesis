"""AA23, no blocking, real mirror: Stage 1 forward aim, then five Stage-2 losses, scored on the
TRUE reflection axis.

Data: `datasets/synthetic/aa23_study/defl_free` (real deflectometry mirror, no neighbours,
50-20-20 real sun positions, aimed at AA23's real centroids, random theta*). The training model
matches it: real surface, blocking off.

Split roles (SWAP_VAL_TEST = True, as always): the dataset's `val` folder is the held-out TEST set
(ARTIST's splitter puts the hard samples there); its `test` folder is only used for the scheduler
and best-epoch selection. The true-axis evaluation below therefore scores the `val` folder.

Stage 1 runs once; every Stage-2 loss starts from that checkpoint:

    centroid          focal_spot
    contour           Wortberg upper contour
    pixel             sum-normalized whole-image MSE
    projection        current projection loss: cumulative profiles only (CDF weight 1.0),
                      plus its standard 0.1 forward-aim anchor
    projection_pixel  the same with the pixel term back in (CDF weight 0.7, pixel 0.3)

Base-position training clamp left at the standard +-5 cm, although theta* has 9.6 / 6.5 cm
components (a deliberate choice for this run).

Usage
-----
    python run_aa23_noblocking_study.py train [ID]      # stage 1 + the five stage 2 runs (resumes)
    python run_aa23_noblocking_study.py evaluate [ID]   # true-axis eval -> new_outputs/<ID>/...
    python run_aa23_noblocking_study.py all [ID]        # ID defaults to AA23; AA30 also run
    python run_aa23_noblocking_study.py all AA23 centre # the centre-aimed dataset, own folders
    python run_aa23_noblocking_study.py all AA23 centre lr_quarter   # optimization variants:
    python run_aa23_noblocking_study.py all AA23 centre lr_act       #   see EXPERIMENTS
    python run_aa23_noblocking_study.py all AA23 centre s1_full

Needs `gen_study_dataset.py <ID> --variants defl_free` first.
"""
from __future__ import annotations

import json
import logging
import pathlib
import sys
import time

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.util import get_device, set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import run_kr_loss_study as study  # noqa: E402
import train as tr  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402
from heliostat_context import load_neighbourhood_scenario  # noqa: E402
from kr_loss_analysis import angle_mrad, hit_points, load_ckpt, rays_for  # noqa: E402

log = logging.getLogger("aa23_study")

HELIOSTAT = sys.argv[2] if len(sys.argv) > 2 else "AA23"
TAG = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else ""  # dataset, e.g. "centre"
# Optimization variant (4th argument). Stage-1 checkpoint reused from the default run unless the
# variant changes Stage 1.
#   default    the pipeline's defaults
#   lr_quarter every Stage-2 learning rate x 1/4
#   lr_act     Stage 2 only: actuator group (a_i, b_i) at BASE_LR instead of BASE_LR x 20
#              (that x20 is meant for the stroke b_i, but a_i shares the group: ~2 mrad/step)
#   s1_full    Stage 1 also trains translations, base position, offsets, pivot radii
#   lr_act_300 lr_act with 300 Stage-2 epochs instead of 100
#   lr_act_pc  lr_act, and the centroid target c_gt taken from the PREPROCESSED measured image
#              (CENTROID_TARGET_FROM_PREPROCESSED) in both stages, so its own Stage 1. Stage-2
#              epochs from the 5th argument (default 300); outputs in ..._lr_act_pc_e<epochs>.
# Env STUDY_LOSSES=centroid,pixel restricts the Stage-2 runs to those losses.
# Env STUDY_VARIANT=defl_block trains on the BLOCKED data (neighbours in the images) while the
# model keeps blocking off: a model-mismatch run, outputs under ..._blockdata...
VARIANT = __import__("os").environ.get("STUDY_VARIANT", "defl_free")
if VARIANT not in ("defl_free", "defl_block"):
    raise SystemExit(f"unknown STUDY_VARIANT {VARIANT!r}")
# Env STUDY_MODEL_BLOCKING=1 (with defl_block): Stage 2 ray-traces WITH blocking, i.e. the correct
# model; outputs under ..._blockmodel..., Stage 1 (no ray tracing) shared with ..._blockdata...
MODEL_BLOCKING = __import__("os").environ.get("STUDY_MODEL_BLOCKING", "0") == "1"
if MODEL_BLOCKING and VARIANT != "defl_block":
    raise SystemExit("STUDY_MODEL_BLOCKING=1 needs STUDY_VARIANT=defl_block")
EXPERIMENT = sys.argv[4] if len(sys.argv) > 4 else "default"
EXPERIMENTS = ("default", "lr_quarter", "lr_act", "s1_full", "lr_act_300", "lr_act_pc")
S2_EPOCHS = int(sys.argv[5]) if len(sys.argv) > 5 else 300      # lr_act_pc only
if EXPERIMENT not in EXPERIMENTS:
    raise SystemExit(f"unknown experiment {EXPERIMENT!r}, one of {EXPERIMENTS}")
_VSFX = "_blockdata" if VARIANT == "defl_block" else ""          # Stage 1 folder
_VSFX_OUT = "_blockmodel" if MODEL_BLOCKING else _VSFX            # Stage 2 folders
_EXP = "" if EXPERIMENT == "default" else f"_{EXPERIMENT}"
_TSFX = f"_{TAG}" if TAG else ""
_SFX = _TSFX + _VSFX_OUT + _EXP
_BASE_SFX = _TSFX + _VSFX
if EXPERIMENT == "lr_act_pc":            # Stage 1 shared by every epoch budget of this variant
    _BASE_SFX = _TSFX + _VSFX + _EXP
    _SFX = f"{_SFX}_e{S2_EPOCHS}"
ROOT = dataset_root(HELIOSTAT, TAG)
DATASET = ROOT / VARIANT / "dataset"
OUT_ROOT = study.OUT_ROOT.parent / f"{HELIOSTAT.lower()}_noblocking_study{_SFX}"
_OWN_STAGE1 = EXPERIMENT in ("default", "s1_full", "lr_act_pc")
S1_ROOT = OUT_ROOT if EXPERIMENT in ("default", "s1_full") and not MODEL_BLOCKING else \
    study.OUT_ROOT.parent / f"{HELIOSTAT.lower()}_noblocking_study{_BASE_SFX}"
RESULTS = gen._ROOT / "new_outputs" / HELIOSTAT / f"noblocking_loss_study{_SFX}"
HELD_OUT_FOLDER = "val"         # the final test set under SWAP_VAL_TEST = True

# name -> (STAGE2_LOSS, config overrides)
STAGE2 = {
    "centroid": ("focal_spot", {}),
    "contour": ("contour", {}),
    "pixel": ("pixel", {}),
    "projection": ("projection", {"PROJECTION_CDF_WEIGHT": 1.0}),
    "projection_pixel": ("projection", {"PROJECTION_CDF_WEIGHT": 0.7}),
}
LABELS = {"pre": "before training", "stage1": "alignment only (Stage 1)", "centroid": "centroid",
          "contour": "upper contour", "pixel": "pixel", "projection": "projection",
          "projection_pixel": "projection + pixel"}


_DEFAULT_BASE_LR = cfg.BASE_LR
_DEFAULT_ACT_MULT = cfg.ACTUATOR_STROKE_LR_MULT


def common_cfg(stage: int) -> None:
    study.base_cfg(blocking=MODEL_BLOCKING and stage == 2)
    cfg.SWAP_VAL_TEST = True
    cfg.PROJECTION_CDF_WEIGHT = 1.0      # reset before any override
    cfg.BASE_LR = _DEFAULT_BASE_LR
    cfg.ACTUATOR_STROKE_LR_MULT = _DEFAULT_ACT_MULT
    cfg.GEOMETRIC_INIT_ORIENTATION_ONLY = True
    cfg.CENTROID_TARGET_FROM_PREPROCESSED = EXPERIMENT == "lr_act_pc"
    if stage == 1 and EXPERIMENT == "s1_full":
        cfg.GEOMETRIC_INIT_ORIENTATION_ONLY = False
    if stage == 2 and EXPERIMENT == "lr_quarter":
        cfg.BASE_LR = _DEFAULT_BASE_LR / 4        # every group scales with BASE_LR
    if stage == 2 and EXPERIMENT in ("lr_act", "lr_act_300", "lr_act_pc"):
        cfg.ACTUATOR_STROKE_LR_MULT = 1.0
    if stage == 2 and EXPERIMENT == "lr_act_pc":
        cfg.STAGE2_EPOCHS = S2_EPOCHS
    if stage == 2 and EXPERIMENT == "lr_act_300":
        cfg.STAGE2_EPOCHS = 300


def scenario_path() -> pathlib.Path:
    return gen.SCENARIO_ROOT / HELIOSTAT / "scenario.h5"


def train(device) -> None:
    s1 = S1_ROOT / "stage1"
    ckpt = s1 / "stage1_checkpoint.pt"
    if not ckpt.exists():
        if not _OWN_STAGE1:
            raise SystemExit(f"{ckpt} missing: run the default experiment first")
        common_cfg(1)
        t0 = time.time()
        res = tr.run(heliostat_id=HELIOSTAT, dataset_dir=DATASET, output_dir=s1, cfg=cfg,
                     device=device, skip_stage2=True, make_plots=False,
                     scenario_path=scenario_path(),
                     sunshape_std_mrad=study.calibrated_sunshape_std_mrad(HELIOSTAT))
        res["minutes"] = (time.time() - t0) / 60
        (s1 / "stage1_summary.json").write_text(json.dumps(res, indent=2, default=str))
        log.info(f"stage 1 done in {res['minutes']:.1f} min")
    only = [x for x in __import__("os").environ.get("STUDY_LOSSES", "").split(",") if x]
    for name, (loss, overrides) in STAGE2.items():
        if only and name not in only:
            continue
        out = OUT_ROOT / f"stage2_{name}"
        if (out / "stage2_summary.json").exists():
            log.info(f"[SKIP] {name}")
            continue
        common_cfg(2)
        cfg.STAGE2_LOSS = loss
        for k, v in overrides.items():
            setattr(cfg, k, v)
        t0 = time.time()
        res = tr.run(heliostat_id=HELIOSTAT, dataset_dir=DATASET, output_dir=out, cfg=cfg,
                     device=device, skip_stage2=False, make_plots=False, stage1_checkpoint=ckpt,
                     scenario_path=scenario_path(), blocking=MODEL_BLOCKING,
                     sunshape_std_mrad=study.calibrated_sunshape_std_mrad(HELIOSTAT))
        res["minutes"] = (time.time() - t0) / 60
        res["stage2_name"], res["stage2_loss"], res["overrides"] = name, loss, overrides
        res["experiment"], res["stage1_checkpoint"] = EXPERIMENT, str(ckpt)
        (out / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))
        log.info(f"stage 2 {name} done in {res['minutes']:.1f} min")


@torch.no_grad()
def evaluate(device) -> None:
    scenario = load_neighbourhood_scenario(HELIOSTAT, "real", device, surface_points_per_facet=2)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    hel_idx = hg.names.index(HELIOSTAT)
    nominal = {
        "t": kin.translation_deviation_parameters.detach().clone(),
        "r": kin.rotation_deviation_parameters.detach().clone(),
        "a": kin.actuators.optimizable_parameters.detach().clone(),
        "o": kin.actuators.non_optimizable_parameters.detach().clone(),
    }

    def reset():
        kin.translation_deviation_parameters.data.copy_(nominal["t"])
        kin.rotation_deviation_parameters.data.copy_(nominal["r"])
        kin.actuators.optimizable_parameters.data.copy_(nominal["a"])
        kin.actuators.non_optimizable_parameters.data.copy_(nominal["o"])

    samples = [json.loads((d / "calibration_properties.json").read_text())
               for d in sorted((DATASET / HELD_OUT_FOLDER / HELIOSTAT).glob("[0-9]*"))]
    pert = gen.load_perturbations(ROOT, HELIOSTAT)          # stored theta*, never redrawn
    reset()
    base_true = gen.apply_perturbation(kin, pert, hel_idx, device)
    r_true, o_true = rays_for(kin, hg, hel_idx, samples, base_true, device)
    hit_true = hit_points(scenario, samples, r_true, o_true, device)

    def score(ckpt: pathlib.Path | None) -> dict:
        reset()
        base = load_ckpt(kin, ckpt, device) if ckpt else torch.zeros_like(base_true)
        r, o = rays_for(kin, hg, hel_idx, samples, base, device)
        hit = hit_points(scenario, samples, r, o, device)
        d = angle_mrad(r, r_true).cpu().numpy()
        h = ((hit - hit_true).norm(dim=-1) * 100).cpu().numpy()
        return {"axis_dir_mrad": d.tolist(), "axis_hit_cm": h.tolist()}

    rows = {"pre": score(None), "stage1": score(S1_ROOT / "stage1" / "stage1_checkpoint.pt")}
    for name in STAGE2:
        ck = OUT_ROOT / f"stage2_{name}" / "stage2_checkpoint.pt"
        if ck.exists():
            rows[name] = score(ck)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(
        {"heliostat": HELIOSTAT, "held_out_folder": HELD_OUT_FOLDER, "n_test": len(samples),
         "methods": rows}, indent=1))

    def st(v):
        v = np.asarray(v)
        return f"{np.median(v):.2f} | {v.mean():.2f} | {v.max():.2f}"

    lines = [
        f"# {HELIOSTAT}, {'blocking in the data AND the model' if MODEL_BLOCKING else 'blocking in the data, NOT in the model' if VARIANT == 'defl_block' else 'no blocking'}, real mirror: Stage-2 loss comparison",
        "",
        f"Data `datasets/synthetic/{HELIOSTAT.lower()}_study/{VARIANT}` (random theta*, real sun "
        f"positions, aimed at {HELIOSTAT}'s real centroids). Model: real surface, {'WITH' if MODEL_BLOCKING else 'no'} blocking. Stage 1 forward aim once, "
        f"every Stage-2 loss from that checkpoint, 100 + 100 epochs. Scored on the held-out "
        f"`{HELD_OUT_FOLDER}` folder ({len(samples)} samples; SWAP_VAL_TEST = True, so the "
        f"dataset's `test` folder was only used for best-epoch selection).",
        "",
        "True reflection axis error: angle between the reflected central ray of the learned "
        "kinematics and of theta* [mrad], and the distance between where the two rays hit the "
        "target [cm]. Generated by `src/one_heliostat_demo/blocking_study/"
        "run_aa23_noblocking_study.py evaluate`.",
        "",
        "| method | direction: median | mean | max [mrad] | hit on target: median | mean | max [cm] |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in rows.items():
        lines.append(f"| {LABELS[k]} | {st(v['axis_dir_mrad'])} | {st(v['axis_hit_cm'])} |")
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-(len(rows) + 2):]))


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    action = sys.argv[1] if len(sys.argv) > 1 else "all"
    device = get_device()
    if action in ("train", "all"):
        train(device)
    if action in ("evaluate", "all"):
        evaluate(device)


if __name__ == "__main__":
    main()
