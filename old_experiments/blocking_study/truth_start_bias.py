"""Where does each Stage-2 loss's minimum sit when the model misses the blocking?

Every loss is started AT theta* (the true kinematics) on the blocked data (`defl_block`) with the
training model that has NO blocking, and trained with the study's settings (lr_act_pc: actuator
group at BASE_LR, centroid target from the preprocessed image). A loss whose minimum is at the
truth stays there; a loss biased by the unmodelled blocking drifts away. The drift is scored like
the study: true reflection axis on the held-out `val` folder.

Usage
-----
    python truth_start_bias.py AO36 [epochs]   # -> new_outputs/AO36/truth_start_bias/TRUTH_START.md
    python truth_start_bias.py AA30 300 defl_free   # correct model (no blocking anywhere)
                                                    # -> new_outputs/AA30/truth_start_bias_defl_free/
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time

import numpy as np
import torch

HID = sys.argv[1] if len(sys.argv) > 1 else "AO36"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
VARIANT = sys.argv[3] if len(sys.argv) > 3 else "defl_block"     # defl_free = correct model
_LOSSES_ARG = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else None   # e.g. pixel,contour
os.environ["STUDY_VARIANT"] = VARIANT
os.environ.pop("STUDY_MODEL_BLOCKING", None)
sys.argv = [sys.argv[0], "evaluate", HID, "-", "lr_act_pc", str(EPOCHS)]
import run_aa23_noblocking_study as st  # noqa: E402

log = logging.getLogger("truth_start")
_V = "" if VARIANT == "defl_block" else f"_{VARIANT}"
OUT = st.gen._ROOT / "outputs" / "new_mapping_function" / f"{HID.lower()}_truth_start_bias{_V}"
RES = st.gen._ROOT / "new_outputs" / HID / f"truth_start_bias{_V}"
LOSSES = _LOSSES_ARG or ("centroid", "pixel", "projection", "contour")


def theta_star_checkpoint(device):
    """The Stage-1 checkpoint layout, filled with theta*."""
    import h5py
    from artist.scenario.scenario import Scenario
    with h5py.File(st.scenario_path()) as fh:
        sc = Scenario.load_scenario_from_hdf5(scenario_file=fh, device=device,
                                              number_of_surface_points_per_facet=torch.tensor([2, 2]))
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(HID)
    base = st.gen.apply_perturbation(kin, st.gen.load_perturbations(st.ROOT, HID), i, device)
    ck = {"heliostat_id": HID,
          "translation": kin.translation_deviation_parameters.detach().clone(),
          "rotation": kin.rotation_deviation_parameters.detach().clone(),
          "act_angle": kin.actuators.optimizable_parameters.detach().clone(),
          "act_offset": kin.actuators.non_optimizable_parameters.detach().clone(),
          "base_pos": base.detach().clone()}
    template = torch.load(st.S1_ROOT / "stage1" / "stage1_checkpoint.pt", map_location=device)
    for k in ("translation", "rotation", "act_angle", "act_offset", "base_pos"):
        assert ck[k].shape == template[k].shape, (k, ck[k].shape, template[k].shape)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "theta_star_checkpoint.pt"
    torch.save(ck, p)
    return p


def run(name: str, start, device) -> None:
    out = OUT / name
    if (out / "stage2_summary.json").exists():
        log.info(f"[SKIP] {name}")
        return
    loss, overrides = st.STAGE2[name]
    st.common_cfg(2)
    st.cfg.STAGE2_LOSS = loss
    for k, v in overrides.items():
        setattr(st.cfg, k, v)
    t0 = time.time()
    res = st.tr.run(heliostat_id=HID, dataset_dir=st.DATASET, output_dir=out, cfg=st.cfg,
                    device=device, skip_stage2=False, make_plots=False, stage1_checkpoint=start,
                    scenario_path=st.scenario_path(), blocking=False,
                    sunshape_std_mrad=st.study.calibrated_sunshape_std_mrad(HID))
    res["minutes"] = (time.time() - t0) / 60
    (out / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"{name} from theta* done in {res['minutes']:.1f} min")


@torch.no_grad()
def score(device, cks: dict) -> dict:
    """True-axis error on the held-out folder, the study's evaluate() computation."""
    sc = st.load_neighbourhood_scenario(HID, "real", device, surface_points_per_facet=2)
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(HID)
    params = (kin.translation_deviation_parameters, kin.rotation_deviation_parameters,
              kin.actuators.optimizable_parameters, kin.actuators.non_optimizable_parameters)
    nom = [t.detach().clone() for t in params]

    def reset():
        for dst, src in zip(params, nom):
            dst.data.copy_(src)

    samples = [json.loads((d / "calibration_properties.json").read_text())
               for d in sorted((st.DATASET / st.HELD_OUT_FOLDER / HID).glob("[0-9]*"))]
    reset()
    b_true = st.gen.apply_perturbation(kin, st.gen.load_perturbations(st.ROOT, HID), i, device)
    r_true, _ = st.rays_for(kin, hg, i, samples, b_true, device)
    out = {}
    for name, ck in cks.items():
        reset()
        b = st.load_ckpt(kin, ck, device)
        r, _ = st.rays_for(kin, hg, i, samples, b, device)
        out[name] = st.angle_mrad(r, r_true).cpu().numpy()
    return out


def main() -> None:
    st.set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    device = st.get_device()
    truth = theta_star_checkpoint(device)
    for name in LOSSES:
        run(name, truth, device)
    cks = {"theta* (sanity)": truth, **{n: OUT / n / "stage2_checkpoint.pt" for n in LOSSES}}
    errs = score(device, cks)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "results.json").write_text(json.dumps({k: v.tolist() for k, v in errs.items()}, indent=1))
    what = ("blocking in the data but not the model" if VARIANT == "defl_block"
            else "no blocking anywhere (correct model)")
    lines = [f"# {HID}: drift from the truth, {what}", "",
             f"Stage 2 started AT theta* on `{st.DATASET.relative_to(st.gen._ROOT)}`, model without "
             f"blocking, {EPOCHS} epochs, study settings (lr_act_pc). True-axis error on the held-out "
             f"`val` folder [mrad]: 0 would mean the loss's minimum is at the truth. Generated by "
             "`truth_start_bias.py`.", "",
             "| loss | median | mean | max |", "|---|---|---|---|"]
    for k, v in errs.items():
        lines.append(f"| {k} | {np.median(v):.2f} | {v.mean():.2f} | {v.max():.2f} |")
    (RES / "TRUTH_START.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-(len(errs) + 2):]))


if __name__ == "__main__":
    main()
