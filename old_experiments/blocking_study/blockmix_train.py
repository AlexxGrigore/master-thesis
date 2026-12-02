"""Blocked-sample removal experiment, step 1: training arms and evaluation (BA72).

Arms (datasets from ``blockmix_ba72.py``; every arm trains with blocking OFF):

    A        defl_free        all clean
    B / B20  mix50 / mix20    24 (50 %) / 10 (20 %) of 49 train samples blocked, used as-is
    C / C20  ..._oracle       truly blocked train samples removed
    D / D20  ..._detected     train samples flagged by the detector removed
    E        mix50            all 49 samples; Stage 2 WITH blocking, the true neighbour tilt per
                              blocked sample (others unblocked); Stage 1 from arm C
    F        mix50            same with the tilt FITTED per detector-flagged sample; Stage 1 from D

Training = the converged AA30 settings of ``run_aa23_noblocking_study.py`` (experiment
``lr_act_pc``): Stage 1 forward aim, then Stage 2 centroid (focal_spot) for 300 epochs, actuator
group at BASE_LR in Stage 2, centroid target from the preprocessed image in both stages,
SWAP_VAL_TEST (the dataset's ``test`` folder selects the best epoch, ``val`` is held out). Each
arm trains its own Stage 1 (its training data differ).

Evaluation on the held-out ``val`` folder (identical and clean in every arm), true reflection axis
vs theta*. Headline = pointing error at the target: distance between the learned and the true
ray's hit points divided by that sample's slant range [mrad]. Secondary = angle between the two
reflected rays [mrad] (misses the direction/origin trade-off the centroid loss makes).

Usage
-----
    python blockmix_train.py run <arm> <draw>     # train + evaluate one arm/draw (resumes)
    python blockmix_train.py evaluate             # re-score all trained arms/draws, then aggregate
    python blockmix_train.py aggregate            # table + plot over all arms/draws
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
from blockmix_ba72 import HID, root  # noqa: E402
from heliostat_context import load_neighbourhood_scenario  # noqa: E402
from kr_loss_analysis import angle_mrad, hit_points, load_ckpt, rays_for  # noqa: E402

log = logging.getLogger("blockmix_train")

# key -> dataset variant; keys without a number are the 50 % share (the first run)
ARMS = {"A": "defl_free",
        "B20": "mix20", "C20": "mix20_oracle", "D20": "mix20_detected", "E20": "mix20", "F20": "mix20",
        "B": "mix50", "C": "mix50_oracle", "D": "mix50_detected", "E": "mix50", "F": "mix50",
        # dose-response (blockmix_dose_response.py): nested shares of blocked train samples, used as-is;
        # the 50 % point is arm B (same 24 samples). F90 = fitted-neighbour modelling at 90 %.
        **{f"S{p}": f"mixn{p}" for p in (10, 20, 30, 40, 60, 70, 80, 90)}, "F90": "mixn90",
        # 3-tilt world (blockmix3_ba72.py): sun 3-4 mrad per photo, each neighbour its own tilt
        "A3": "sunvar_clean", "B3": "sunvar", "D3": "sunvar_detected", "E3": "sunvar", "F3": "sunvar",
        # same, but Stage 2 renders every train photo with its own step-1 sun size (per-photo sun)
        "A3p": "sunvar_clean", "B3p": "sunvar", "D3p": "sunvar_detected", "E3p": "sunvar", "F3p": "sunvar",
        # robustness world (blockmix_aim_ba72.py): 1-2 neighbours aimed at other targets; per-photo sun
        "B4": "sunaim", "D4": "sunaim_detected", "E4": "sunaim", "F4": "sunaim"}
# per-photo-sun arms and where their Stage 1 comes from (Stage 1 does not ray-trace: the sun plays no role)
PER_PHOTO_SUN = {"A3p": "A3", "B3p": "B3", "D3p": "D3", "E3p": None, "F3p": None,
                 "B4": "B4", "D4": "D4", "E4": None, "F4": None}
ARM_LABELS = {"A": "A clean",
              "B20": "B 20 % blocked, as-is", "C20": "C 20 %, oracle removal", "D20": "D 20 %, detected removal",
              "B": "B 50 % blocked, as-is", "C": "C 50 %, oracle removal", "D": "D 50 %, detected removal",
              "E": "E 50 %, true neighbours", "F": "F 50 %, fitted neighbours",
              "E20": "E 20 %, true neighbours", "F20": "F 20 %, fitted neighbours",
              **{f"S{p}": f"S {p} % blocked (nested), as-is" for p in (10, 20, 30, 40, 60, 70, 80, 90)},
              "F90": "F 90 %, fitted neighbours (Stage 1 of S90)",
              "A3": "A3 clean (sun 3-4)", "B3": "B3 50 % blocked, 3 tilts, as-is", "D3": "D3 detected removal",
              "E3": "E3 true 3-tilt neighbours", "F3": "F3 fitted 3-tilt neighbours",
              "A3p": "A3p clean, per-photo sun", "B3p": "B3p as-is, per-photo sun", "D3p": "D3p detected removal, "
              "per-photo sun", "E3p": "E3p true tilts, per-photo sun", "F3p": "F3p fitted tilts, per-photo sun",
              "B4": "B4 aimed-elsewhere, as-is", "D4": "D4 detected removal", "E4": "E4 true poses",
              "F4": "F4 fitted tilts (wrong pose model)"}
# Modelling arms: all 49 train samples, Stage 2 WITH blocking, neighbours placed per sample from a
# spec file (blockmix_ba72.py spec); Stage 1 (no ray tracing) reused from the removal arm.
MODELLING = {"E": ("C", "blocker_spec_true.json"), "F": ("D", "blocker_spec_fitted.json"),
             "E20": ("C20", "blocker_spec_true.json"), "F20": ("D20", "blocker_spec_fitted.json"),
             # at 90 % removal would leave ~5 samples, too few for Stage 1: reuse the as-is arm's Stage 1
             "F90": ("S90", "blocker_spec_fitted.json"),
             # 3-tilt world: both modelling arms reuse the detected-removal Stage 1
             "E3": ("D3", "blocker_spec3_true.json"), "F3": ("D3", "blocker_spec3_fitted.json"),
             "E3p": ("D3", "blocker_spec3_true.json"), "F3p": ("D3", "blocker_spec3_fitted.json"),
             "E4": ("D4", "blocker_spec4_true.json"), "F4": ("D4", "blocker_spec4_fitted.json")}
STAGE2_EPOCHS = 300
HELD_OUT_FOLDER = "val"
from blockmix_ba72 import ROOT_TAG  # noqa: E402

import os  # noqa: E402

# Training outputs may live in their own family (BLOCKMIX_OUT_TAG) while the datasets stay in ROOT_TAG's.
OUT_TAG = os.environ.get("BLOCKMIX_OUT_TAG", ROOT_TAG)
OUT_ROOT = gen._ROOT / "outputs" / "new_mapping_function" / OUT_TAG
RESULTS = gen._ROOT / "new_outputs" / HID / ("blockmix" if OUT_TAG == "ba72_blockmix" else OUT_TAG)
# Optional Stage-2 settings of this output family: {stage2_epochs, schedule, cosine_min_factor, best_min_epoch}
_TRAINING = OUT_ROOT / "training.json"
TRAINING = json.loads(_TRAINING.read_text()) if _TRAINING.exists() else {}
# Optional arm registry for other dataset families: {arm: {variant, label, spec, stage1_from, per_photo_sun}}
_REGISTRY = OUT_ROOT / "arms.json"
if _REGISTRY.exists():
    for _arm, _c in json.loads(_REGISTRY.read_text()).items():
        ARMS[_arm] = _c["variant"]
        ARM_LABELS[_arm] = _c.get("label", _arm)
        if _c.get("spec"):
            MODELLING[_arm] = (_c["stage1_from"], _c["spec"])
        if _c.get("per_photo_sun"):
            PER_PHOTO_SUN[_arm] = None if _c.get("spec") else _c.get("stage1_from")
_DEFAULT_ACT_MULT = cfg.ACTUATOR_STROKE_LR_MULT


def run_dir(arm: str, draw: int) -> pathlib.Path:
    return OUT_ROOT / f"s{draw}" / arm


def common_cfg(stage: int, blocking: bool = False) -> None:
    study.base_cfg(blocking=blocking)  # blocking=True: one sample per mini-batch (ARTIST blocking)
    cfg.SWAP_VAL_TEST = True
    cfg.GEOMETRIC_INIT_ORIENTATION_ONLY = True
    cfg.CENTROID_TARGET_FROM_PREPROCESSED = True
    cfg.ACTUATOR_STROKE_LR_MULT = 1.0 if stage == 2 else _DEFAULT_ACT_MULT
    if stage == 2:
        cfg.STAGE2_EPOCHS = TRAINING.get("stage2_epochs", STAGE2_EPOCHS)
        cfg.STAGE2_LOSS = "focal_spot"
        cfg.STAGE2_SCHEDULE = TRAINING.get("schedule", "plateau")
        cfg.STAGE2_COSINE_MIN_FACTOR = TRAINING.get("cosine_min_factor", 0.1)
        cfg.STAGE2_BEST_MIN_EPOCH = TRAINING.get("best_min_epoch", 1)
        cfg.STAGE2_PARAM_SET = TRAINING.get("stage2_param_set", cfg.STAGE2_PARAM_SET)
        if "mini_batch_size" in TRAINING:  # the same for every arm (modelling arms need 1 for ARTIST blocking)
            if blocking and TRAINING["mini_batch_size"] != 1:
                raise SystemExit("blocking (modelling) arms only run with mini_batch_size 1")
            cfg.MINI_BATCH_SIZE = TRAINING["mini_batch_size"]


def stage1_checkpoint(arm: str, draw: int) -> pathlib.Path:
    src = MODELLING[arm][0] if arm in MODELLING else (PER_PHOTO_SUN.get(arm) or arm)
    return run_dir(src, draw) / "stage1" / "stage1_checkpoint.pt"


def install_blocker_spec(arm: str, draw: int) -> int:
    """Put the per-sample blocker orientations of a modelling arm where train.py's blocking code looks."""
    import importlib
    spec_file = root(draw) / ARMS[arm].split("_")[0] / MODELLING[arm][1]
    raw = json.loads(spec_file.read_text())["per_sample"]
    table = {key: {int(row): torch.tensor(rot, dtype=torch.float32) for row, rot in rows.items()}
             for key, rows in raw.items()}
    aims = {key: {int(row): torch.tensor(p, dtype=torch.float32) for row, p in rows.items()}
            for key, rows in json.loads(spec_file.read_text()).get("per_sample_aims", {}).items()}
    for name in ("one_heliostat_demo.blocking_study.blocking_utils", "blocking_utils"):
        mod = importlib.import_module(name)
        mod.PER_SAMPLE_BLOCKERS = table
        mod.PER_SAMPLE_AIMS = aims or None
    return len(table)


def sun_table(arm: str, draw: int) -> dict[str, float]:
    """Per-photo sun size (step-1 estimate on that dataset's own photos), keyed by sun direction."""
    from blocking_utils import sample_key
    variant = ARMS[arm]
    own = root(draw) / variant / "sun_table.json"
    if own.exists():  # written by the dataset builder (all photo-bearing splits)
        return {k: float(v) for k, v in json.loads(own.read_text()).items()}
    source = variant if variant == "sunvar_clean" else variant.split("_")[0]  # removal keeps the photos
    scores = json.loads((root(draw) / source / "detector_scores.json").read_text())
    table = {}
    for x in scores:
        cal = json.loads((root(draw) / source / "dataset" / "train" / HID / f"{x['train_index']:04d}" /
                          "calibration_properties.json").read_text())
        table[sample_key(torch.tensor(cal["incident_ray_direction"]))] = float(x["sun_fit_mrad"])
    return table


def train(arm: str, draw: int, device) -> None:
    dataset = root(draw) / ARMS[arm] / "dataset"
    scenario_path = gen.SCENARIO_ROOT / HID / "scenario.h5"
    sunshape = study.calibrated_sunshape_std_mrad(HID)
    s1 = run_dir(arm, draw) / "stage1"
    ckpt = stage1_checkpoint(arm, draw)
    if arm in MODELLING and not ckpt.exists():
        raise SystemExit(f"{arm}: needs the Stage-1 checkpoint of arm {MODELLING[arm][0]} ({ckpt})")
    if not ckpt.exists():
        common_cfg(1)
        t0 = time.time()
        res = tr.run(heliostat_id=HID, dataset_dir=dataset, output_dir=s1, cfg=cfg, device=device,
                     skip_stage2=True, make_plots=False, scenario_path=scenario_path, sunshape_std_mrad=sunshape)
        res["minutes"] = (time.time() - t0) / 60
        (s1 / "stage1_summary.json").write_text(json.dumps(res, indent=2, default=str))
        log.info(f"[{arm} s{draw}] stage 1 done in {res['minutes']:.1f} min")
    out = run_dir(arm, draw) / "stage2_centroid"
    if (out / "stage2_summary.json").exists():
        log.info(f"[{arm} s{draw}] stage 2 already done")
        return
    modelling = arm in MODELLING
    common_cfg(2, blocking=modelling)
    cfg.PER_SAMPLE_SUN_MRAD = sun_table(arm, draw) if arm in PER_PHOTO_SUN else None
    if cfg.PER_SAMPLE_SUN_MRAD:
        log.info(f"[{arm} s{draw}] per-photo sun for {len(cfg.PER_SAMPLE_SUN_MRAD)} train photos")
    if modelling:
        log.info(f"[{arm} s{draw}] blocking modelled for {install_blocker_spec(arm, draw)} train samples")
    t0 = time.time()
    res = tr.run(heliostat_id=HID, dataset_dir=dataset, output_dir=out, cfg=cfg, device=device,
                 skip_stage2=False, make_plots=False, stage1_checkpoint=ckpt, scenario_path=scenario_path,
                 blocking=modelling, sunshape_std_mrad=sunshape)
    res["minutes"] = (time.time() - t0) / 60
    res["arm"], res["draw"], res["dataset"] = arm, draw, str(dataset)
    (out / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"[{arm} s{draw}] stage 2 done in {res['minutes']:.1f} min")


@torch.no_grad()
def evaluate(arm: str, draw: int, device) -> dict:
    scenario = load_neighbourhood_scenario(HID, "real", device, surface_points_per_facet=2)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    hel_idx = hg.names.index(HID)
    nominal = [t.detach().clone() for t in (kin.translation_deviation_parameters, kin.rotation_deviation_parameters,
                                            kin.actuators.optimizable_parameters,
                                            kin.actuators.non_optimizable_parameters)]

    def reset() -> None:
        for t, v in zip((kin.translation_deviation_parameters, kin.rotation_deviation_parameters,
                         kin.actuators.optimizable_parameters, kin.actuators.non_optimizable_parameters), nominal):
            t.data.copy_(v)

    dataset = root(draw) / ARMS[arm] / "dataset"
    samples = [json.loads((d / "calibration_properties.json").read_text())
               for d in sorted((dataset / HELD_OUT_FOLDER / HID).glob("[0-9]*"))]
    pert = gen.load_perturbations(root(draw), HID)
    reset()
    base_true = gen.apply_perturbation(kin, pert, hel_idx, device)
    r_true, o_true = rays_for(kin, hg, hel_idx, samples, base_true, device)
    hit_true = hit_points(scenario, samples, r_true, o_true, device)
    slant_m = (hit_true - o_true).norm(dim=-1)  # per test sample: true beam origin -> true hit point

    def score(ckpt: pathlib.Path | None) -> dict:
        reset()
        base = load_ckpt(kin, ckpt, device) if ckpt else torch.zeros_like(base_true)
        r, o = rays_for(kin, hg, hel_idx, samples, base, device)
        hit = hit_points(scenario, samples, r, o, device)
        miss_m = (hit - hit_true).norm(dim=-1)
        return {"axis_dir_mrad": angle_mrad(r, r_true).cpu().numpy().tolist(),
                "axis_hit_cm": (miss_m * 100).cpu().numpy().tolist(),
                "axis_hit_mrad": (miss_m / slant_m * 1000).cpu().numpy().tolist()}

    n_train = len(list((dataset / "train" / HID).glob("[0-9]*")))
    rows = {"stage1": score(stage1_checkpoint(arm, draw)),
            "stage2": score(run_dir(arm, draw) / "stage2_centroid" / "stage2_checkpoint.pt")}
    result = {"arm": arm, "draw": draw, "dataset": ARMS[arm], "n_train": n_train, "n_test": len(samples),
              "slant_m": slant_m.cpu().numpy().tolist(), "methods": rows}
    (run_dir(arm, draw) / "results.json").write_text(json.dumps(result, indent=1))
    log.info(f"[{arm} s{draw}] n_train {n_train}: stage2 hit median "
             f"{np.median(rows['stage2']['axis_hit_mrad']):.3f} mrad ({np.median(rows['stage2']['axis_hit_cm']):.2f} cm), "
             f"direction median {np.median(rows['stage2']['axis_dir_mrad']):.3f} mrad")
    return result


def aggregate() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {}
    for path in sorted(OUT_ROOT.glob("s*/*/results.json")):
        r = json.loads(path.read_text())
        results.setdefault(r["arm"], {})[r["draw"]] = r
    arms = [a for a in ARMS if a in results and not a.startswith("S") and a != "F90"
            and not a.endswith(("3", "p", "4"))]  # dose, 3-tilt and robustness arms: own reports
    draws = sorted({d for a in arms for d in results[a]})
    RESULTS.mkdir(parents=True, exist_ok=True)

    def med(a: str, d: int, stage: str, key: str) -> float:
        return float(np.median(results[a][d]["methods"][stage][key]))

    lines = [f"# {HID}: does removing blocked training samples help? (Stage 1 + Stage 2 centroid, blocking off)", "",
             "True reflection axis vs theta* on the held-out `val` folder (20 samples, clean in every arm).",
             "Headline: pointing error = distance between where the learned and the true reflected central ray",
             "hit the target, divided by that sample's slant range (true beam origin -> true hit, ~238 m) [mrad].",
             "Secondary: angle between the learned and true reflected rays [mrad].",
             "Per draw: median over the 20 test samples, shown as hit [mrad] (direction [mrad]).", "",
             "| arm | train samples | " + " | ".join(f"draw {d}" for d in draws) + " | mean over draws |",
             "|---|---|" + "---|" * (len(draws) + 1)]
    for stage in ("stage2", "stage1"):
        for a in arms:
            cells = [f"{med(a, d, stage, 'axis_hit_mrad'):.3f} ({med(a, d, stage, 'axis_dir_mrad'):.3f})"
                     if d in results[a] else "-" for d in draws]
            mean_dir = np.mean([med(a, d, stage, "axis_dir_mrad") for d in draws if d in results[a]])
            mean_hit = np.mean([med(a, d, stage, "axis_hit_mrad") for d in draws if d in results[a]])
            n = "/".join(str(results[a][d]["n_train"]) for d in draws if d in results[a])
            lines.append(f"| {ARM_LABELS[a]}{' (Stage 1 only)' if stage == 'stage1' else ''} | {n} | "
                         + " | ".join(cells) + f" | {mean_hit:.3f} ({mean_dir:.3f}) |")
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = {"A": "#009E73", "B": "#D55E00", "C": "#0072B2", "D": "#CC79A7", "E": "#E69F00", "F": "#56B4E9",
              "S": "#999999"}
    fig.set_size_inches(max(12, 2.2 * len(arms) + 3), 4.8)
    for ax, key, label in ((axes[0], "axis_hit_mrad", "pointing error at the target [mrad]\n(hit miss / slant range)"),
                           (axes[1], "axis_dir_mrad", "secondary: reflected-ray direction error [mrad]")):
        for x, a in enumerate(arms):
            vals = [med(a, d, "stage2", key) for d in draws if d in results[a]]
            ax.bar(x, np.mean(vals), color=colors[a[0]], alpha=0.35 if a[1:] else 0.6, width=0.6,
                   hatch="//" if a[1:] else None, edgecolor=colors[a[0]])
            ax.scatter([x] * len(vals), vals, color=colors[a[0]], edgecolor="black", lw=0.5, zorder=3, s=45)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([ARM_LABELS[a].replace(", ", ",\n") for a in arms], fontsize=8)
        ax.set_ylabel(label + "\nmedian over test samples; dot = draw, bar = mean", fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"{HID}: 20 % (hatched) or 50 % of the 49 training samples blocked at 10 % up to their maximum; "
                 "Stage 1 + Stage 2 centroid, blocking off", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RESULTS / "blockmix_arms.png", dpi=140)
    log.info(f"wrote {RESULTS}")


MAX_PARALLEL_RUNS = 3  # at most this many training processes at once (laptop heat), whoever starts them
_SLOT_DIR = OUT_ROOT / ".slots"


def _acquire_slot():
    """Block until one of MAX_PARALLEL_RUNS slot locks is free; the lock is released when the process exits."""
    import fcntl
    _SLOT_DIR.mkdir(parents=True, exist_ok=True)
    waited = False
    while True:
        for k in range(MAX_PARALLEL_RUNS):
            fh = open(_SLOT_DIR / f"slot{k}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if waited:
                    log.info(f"got training slot {k}")
                return fh
            except OSError:
                fh.close()
        if not waited:
            log.info(f"all {MAX_PARALLEL_RUNS} training slots busy, waiting")
            waited = True
        time.sleep(20)


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    action = sys.argv[1]
    if action == "run":
        arm, draw = sys.argv[2], int(sys.argv[3])
        _slot = _acquire_slot()  # noqa: F841  (held until this process exits)
        device = get_device()
        train(arm, draw, device)
        evaluate(arm, draw, device)
    elif action == "evaluate":  # re-score existing checkpoints, no training
        device = get_device()
        for d in (0, 1, 2):
            for a in ARMS:
                if (run_dir(a, d) / "stage2_centroid" / "stage2_checkpoint.pt").exists():
                    evaluate(a, d, device)
        aggregate()
    elif action == "aggregate":
        aggregate()
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
