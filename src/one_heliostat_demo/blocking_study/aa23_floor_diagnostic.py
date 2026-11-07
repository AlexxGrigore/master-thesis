"""Why does AA23 (no blocking, synthetic) stall near 1.8 mrad true-axis error after Stage 2?

After Stage 2 the centroid residual on the selection split is still ~0.78 mrad, while the data's own
centroid-to-true-axis gap is only ~0.2 mrad, so the fit is not converged. Two runs separate the
candidate causes, both with the centroid loss and otherwise exactly the study's settings:

    truth_start   Stage 2 started AT theta*: if it stays near theta*, the loss minimum is at the
                  truth and the floor is an optimization problem, not a loss bias.
    long_400      Stage 2 from the study's Stage-1 checkpoint with 400 epochs instead of 100.

Both are scored like the study (held-out `val` folder, true reflection axis).

Usage
-----
    python aa23_floor_diagnostic.py      # -> new_outputs/AA23/noblocking_loss_study/FLOOR_DIAGNOSTIC.md
"""
from __future__ import annotations

import json
import logging
import sys
import time

import numpy as np
import torch

sys.argv = [sys.argv[0], "evaluate", "AA23"]      # module constants of the study runner
import run_aa23_noblocking_study as st  # noqa: E402

log = logging.getLogger("aa23_floor")
DIAG = st.OUT_ROOT / "diagnostic"


def theta_star_checkpoint(device):
    """The Stage-1 checkpoint layout, filled with theta* instead of learned values."""
    import h5py
    from artist.scenario.scenario import Scenario
    with h5py.File(st.scenario_path()) as fh:
        sc = Scenario.load_scenario_from_hdf5(scenario_file=fh, device=device,
                                              number_of_surface_points_per_facet=torch.tensor([2, 2]))
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(st.HELIOSTAT)
    base = st.gen.apply_perturbation(kin, st.gen.load_perturbations(st.ROOT, st.HELIOSTAT), i, device)
    ck = {"heliostat_id": st.HELIOSTAT,
          "translation": kin.translation_deviation_parameters.detach().clone(),
          "rotation": kin.rotation_deviation_parameters.detach().clone(),
          "act_angle": kin.actuators.optimizable_parameters.detach().clone(),
          "act_offset": kin.actuators.non_optimizable_parameters.detach().clone(),
          "base_pos": base.detach().clone()}
    template = torch.load(st.OUT_ROOT / "stage1" / "stage1_checkpoint.pt", map_location=device)
    for k in ("translation", "rotation", "act_angle", "act_offset", "base_pos"):
        assert ck[k].shape == template[k].shape, (k, ck[k].shape, template[k].shape)
    p = DIAG / "theta_star_checkpoint.pt"
    DIAG.mkdir(parents=True, exist_ok=True)
    torch.save(ck, p)
    return p


def run_stage2(name: str, start_ckpt, epochs: int, device) -> None:
    out = DIAG / name
    if (out / "stage2_summary.json").exists():
        log.info(f"[SKIP] {name}")
        return
    st.common_cfg(2)
    st.cfg.STAGE2_LOSS = "focal_spot"
    st.cfg.STAGE2_EPOCHS = epochs
    t0 = time.time()
    res = st.tr.run(heliostat_id=st.HELIOSTAT, dataset_dir=st.DATASET, output_dir=out, cfg=st.cfg,
                    device=device, skip_stage2=False, make_plots=False, stage1_checkpoint=start_ckpt,
                    scenario_path=st.scenario_path(), blocking=False,
                    sunshape_std_mrad=st.study.calibrated_sunshape_std_mrad(st.HELIOSTAT))
    res["minutes"] = (time.time() - t0) / 60
    (out / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"{name} done in {res['minutes']:.1f} min")


@torch.no_grad()
def score_all(device, cks: dict) -> dict:
    """True-axis error on the held-out folder, same computation as the study's evaluate()."""
    sc = st.load_neighbourhood_scenario(st.HELIOSTAT, "real", device, surface_points_per_facet=2)
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(st.HELIOSTAT)
    nom = [t.detach().clone() for t in (kin.translation_deviation_parameters,
                                         kin.rotation_deviation_parameters,
                                         kin.actuators.optimizable_parameters,
                                         kin.actuators.non_optimizable_parameters)]

    def reset():
        for dst, src in zip((kin.translation_deviation_parameters, kin.rotation_deviation_parameters,
                             kin.actuators.optimizable_parameters,
                             kin.actuators.non_optimizable_parameters), nom):
            dst.data.copy_(src)

    samples = [json.loads((d / "calibration_properties.json").read_text())
               for d in sorted((st.DATASET / st.HELD_OUT_FOLDER / st.HELIOSTAT).glob("[0-9]*"))]
    reset()
    b_true = st.gen.apply_perturbation(kin, st.gen.load_perturbations(st.ROOT, st.HELIOSTAT), i, device)
    r_true, o_true = st.rays_for(kin, hg, i, samples, b_true, device)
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
    run_stage2("truth_start", truth, 100, device)
    run_stage2("long_400", st.OUT_ROOT / "stage1" / "stage1_checkpoint.pt", 400, device)

    cks = {"theta* itself (sanity)": truth,
           "study: Stage 1": st.OUT_ROOT / "stage1" / "stage1_checkpoint.pt",
           "study: centroid, 100 ep": st.OUT_ROOT / "stage2_centroid" / "stage2_checkpoint.pt",
           "A: centroid from theta*, 100 ep": DIAG / "truth_start" / "stage2_checkpoint.pt",
           "B: centroid from Stage 1, 400 ep": DIAG / "long_400" / "stage2_checkpoint.pt"}
    errs = score_all(device, cks)

    def fit(name):
        p = {"study: Stage 1": st.OUT_ROOT / "stage1" / "stage1_summary.json",
             "study: centroid, 100 ep": st.OUT_ROOT / "stage2_centroid" / "stage2_summary.json",
             "A: centroid from theta*, 100 ep": DIAG / "truth_start" / "stage2_summary.json",
             "B: centroid from Stage 1, 400 ep": DIAG / "long_400" / "stage2_summary.json"}.get(name)
        if p is None:
            return "-"
        r = json.loads(p.read_text())
        a = r.get("after_stage2") or r.get("after_stage1")
        return f"{a['centroid_mrad_median']:.2f}"

    lines = ["# AA23 no-blocking: why Stage 2 stalls near 1.8 mrad (2026-09-22)", "",
             "Centroid loss, study settings otherwise. True-axis error on the held-out `val` folder "
             "(20 samples). 'fit' = centroid residual on the selection split after training, "
             "median [mrad]; a converged fit should sit near the data's own centroid-axis gap "
             "(~0.2 mrad) plus ray noise. Generated by `aa23_floor_diagnostic.py`.", "",
             "| run | true-axis error: median / mean / max [mrad] | fit [mrad] |", "|---|---|---|"]
    for k, v in errs.items():
        lines.append(f"| {k} | {np.median(v):.2f} / {v.mean():.2f} / {v.max():.2f} | {fit(k)} |")
    (st.RESULTS / "FLOOR_DIAGNOSTIC.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-(len(errs) + 2):]))


if __name__ == "__main__":
    main()
