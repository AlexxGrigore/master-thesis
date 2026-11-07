"""Two-stage (Cook's-distance style) outlier screen for real-data calibration samples.

Question
--------
For a given heliostat's training set, is any single calibration sample
inconsistent with the rest (bad motor reading, bad centroid extraction,
timestamp mismatch, ...)? This never fits a single sample in isolation --
every fit here is the STANDARD joint Stage-1 pipeline (train.py's `run()`,
reused as-is) trained on many samples at once, exactly like every other
result in this project.

Stage A (cheap, one run per heliostat)
---------------------------------------
Run the standard Stage-1 full-param joint pipeline (train.py `run()`,
skip_stage2=True) on the heliostat's full N-sample training set, with
config.py's own default bounds and default robust reduction (soft_l1) --
no local overrides. After convergence, load the saved stage1_checkpoint.pt
and compute the per-sample ForwardAimLoss residual (mrad) for all N training
samples under that one converged fit.

Candidates are flagged by residual > median + 2*MAD (median absolute
deviation) over the N per-sample residuals. The full sorted list is always
reported, not just the flagged subset, since there is no established
pass/fail threshold for this diagnostic.

Stage B (confirmatory, only for Stage-A candidates)
-----------------------------------------------------
For each flagged candidate sample i:
  1. baseline_avg = mean of the Stage-A per-sample residuals over every
     sample EXCEPT i (already computed in Stage A, no extra fit).
  2. Refit: run the SAME standard joint pipeline again with sample i excluded
     from the training set (`exclude_train_sample_index=i`, N-1 samples).
     After convergence, compute the per-sample residual for the same N-1
     samples under this refit and average them -> refit_avg.
  3. delta = baseline_avg - refit_avg. A large positive delta means removing
     i measurably improved the fit for everyone else -- confirmed suspect.
     A small/near-zero (or negative) delta means i was just individually
     hard to fit (e.g. rare geometry) without dragging the group fit down --
     downgraded to "just hard" in the final verdict.

Total cost is ~1 (Stage A) + a handful (Stage B refits) full joint fits per
heliostat, not N+1.

Usage
-----
    python loo_sample_consistency_check.py --heliostat-id BA72
    python loo_sample_consistency_check.py --heliostat-id AA23 \
        --output-dir /custom/output/dir
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent   # single_heliostat/
_src = _here.parent.parent                         # src/
_paint = _src.parent.parent / "PAINT"
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_here))
if _paint.exists():
    sys.path.insert(0, str(_paint))

from artist.util import get_device, set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
import train as tr  # noqa: E402
from artist_extensions.loss_functions_ext import ForwardAimLoss  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]  # master-thesis/
BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
PAINT_DIR = _ROOT / "datasets" / "paint"

_MAD_K = 2.0  # flagging rule: residual > median + _MAD_K * MAD


def _configure_cfg(heliostat_id: str) -> None:
    """Mutate the imported config module in-process (this run only) -- just
    enough to point DATA_MODE at the standard real-data fixed split, the same
    plumbing run_ba72_real_data_stage1.py / run_real_data_stage1.py use.
    Everything else (bounds, STAGE1_REDUCTION, STAGE1_EPOCHS, BASE_LR,
    GEOMETRIC_INIT*, OPTIMIZE_*) is left at config.py's own shipped defaults --
    this is meant to be an ordinary standard run of the existing pipeline."""
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = BENCHMARK_NAME
    cfg.BENCHMARK_CSV = PAINT_DIR / "splits" / f"{BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = PAINT_DIR / BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = PAINT_DIR / BENCHMARK_NAME / "flux_image"
    cfg.HELIOSTAT_ID = heliostat_id


def _resolve_scenario_path(heliostat_id: str) -> pathlib.Path:
    scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=heliostat_id))
    if scenario_path.exists():
        return scenario_path
    # Some heliostats (e.g. BA72) only have a multi-heliostat neighbourhood
    # scenario on disk. Stage 1 (ForwardAimLoss) never ray-traces or uses
    # blocking, so the neighbourhood scenario's studied row works identically.
    fallback = _ROOT / "scenarios" / "neighbourhoods" / heliostat_id / "scenario.h5"
    if fallback.exists():
        log.info(f"No single-heliostat scenario for {heliostat_id}; using {fallback}")
        return fallback
    raise FileNotFoundError(f"Neither {scenario_path} nor {fallback} exists for {heliostat_id}.")


def _calibration_filenames(heliostat_id: str) -> list[str] | None:
    """Best-effort per-sample source-file names for cross-referencing suspect
    samples against known data faults. Reporting aid only."""
    try:
        from utils.evaluation import build_heliostat_data_mapping
        mapping = build_heliostat_data_mapping(
            cfg.BENCHMARK_CSV, cfg.CALIBRATION_DIR, cfg.REAL_FLUX_DIR, "train",
        )
        hel_mapping = [(h, c, f) for h, c, f in mapping if h == heliostat_id]
        if not hel_mapping:
            return None
        return [c.name for c in hel_mapping[0][1]]
    except Exception as exc:  # pragma: no cover -- reporting aid only
        log.warning(f"Could not recover calibration filenames: {exc}")
        return None


def _per_sample_residuals_from_checkpoint(
    heliostat_id: str, scenario_path: pathlib.Path, ckpt_path: pathlib.Path,
    device: torch.device, exclude_index: int | None = None,
) -> np.ndarray:
    """Load a stage1_checkpoint.pt into a fresh kinematic instance and compute
    the per-sample ForwardAimLoss residual (mrad) for the FULL N-sample
    training set (independent of what that checkpoint's own fit was trained
    on -- Stage B evaluates a refit-without-i checkpoint on all N samples too,
    then the caller decides which entries to average)."""
    scenario, hg, hel_dist_m, hel_idx = tr._load_scenario(heliostat_id, cfg, device, scenario_path=scenario_path)
    kinematic = hg.kinematics
    n_hel = hg.number_of_heliostats

    train_data, _val, _test, _pool_rays = tr._load_fixed_split_real(
        heliostat_id, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel,
    )
    (train_flux, train_centroids, train_rays,
     train_motor_pos, train_active_mask, train_target_mask) = train_data
    N = train_flux.shape[0]
    if exclude_index is not None:
        assert 0 <= exclude_index < N

    # Same restore pattern train.py uses for stage1_checkpoint (.data.copy_,
    # not object reassignment, so the existing Parameter objects are kept
    # intact and only their values change).
    ckpt = torch.load(ckpt_path, map_location=device)
    kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
    kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
    kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
    kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
    base_pos = ckpt["base_pos"].to(device)

    fwd_loss = ForwardAimLoss()
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=train_active_mask, device=device)
        rep = base_pos.repeat_interleave(train_active_mask, dim=0)
        pad = torch.zeros(rep.shape[0], 1, device=device)
        kinematic.active_heliostat_positions = (
            kinematic.active_heliostat_positions + torch.cat([rep, pad], dim=1)
        )
        origins = kinematic.active_heliostat_positions[:, :3]
        mrad = fwd_loss(
            train_motor_pos, train_rays, train_centroids, origins, kinematic, device,
            return_mrad=True,
        ).cpu().numpy()
    assert mrad.shape[0] == N
    return mrad


def run(heliostat_id: str, output_dir: pathlib.Path, device: torch.device) -> dict:
    _configure_cfg(heliostat_id)
    scenario_path = _resolve_scenario_path(heliostat_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    dummy_dataset_dir = _ROOT / "datasets" / "synthetic" / "unused_real_mode"

    # ---------------------------------------------------------------- #
    # Stage A: one standard joint Stage-1 fit on all N training samples #
    # ---------------------------------------------------------------- #
    stage_a_dir = output_dir / "stage_a"
    log.info(f"{heliostat_id}: Stage A -- standard joint Stage-1 fit, all training samples")
    stage_a_results = tr.run(
        heliostat_id=heliostat_id, dataset_dir=dummy_dataset_dir, output_dir=stage_a_dir,
        cfg=cfg, device=device, skip_stage2=True, make_plots=False, scenario_path=scenario_path,
    )
    stage_a_ckpt = stage_a_dir / "stage1_checkpoint.pt"
    resid_a = _per_sample_residuals_from_checkpoint(
        heliostat_id, scenario_path, stage_a_ckpt, device,
    )
    N = len(resid_a)
    cal_names = _calibration_filenames(heliostat_id)
    if cal_names is not None and len(cal_names) != N:
        cal_names = None

    median_a = float(np.median(resid_a))
    mad_a = float(np.median(np.abs(resid_a - median_a)))
    flag_threshold = median_a + _MAD_K * mad_a
    candidates = [i for i in range(N) if resid_a[i] > flag_threshold]
    log.info(
        f"{heliostat_id}: Stage A done. N={N}  median={median_a:.3f} mrad  "
        f"MAD={mad_a:.3f} mrad  flag threshold (median+{_MAD_K}*MAD)={flag_threshold:.3f} mrad  "
        f"candidates={candidates}"
    )

    # ---------------------------------------------------------------- #
    # Stage B: confirmatory leave-one-out refit, ONLY for candidates    #
    # ---------------------------------------------------------------- #
    stage_b_results = {}
    for i in candidates:
        log.info(f"{heliostat_id}: Stage B -- refit excluding sample {i}")
        others = [j for j in range(N) if j != i]
        baseline_avg = float(np.mean(resid_a[others]))

        stage_b_dir = output_dir / "stage_b" / f"exclude_{i:03d}"
        tr.run(
            heliostat_id=heliostat_id, dataset_dir=dummy_dataset_dir, output_dir=stage_b_dir,
            cfg=cfg, device=device, skip_stage2=True, make_plots=False, scenario_path=scenario_path,
            exclude_train_sample_index=i,
        )
        stage_b_ckpt = stage_b_dir / "stage1_checkpoint.pt"
        resid_b_full = _per_sample_residuals_from_checkpoint(
            heliostat_id, scenario_path, stage_b_ckpt, device,
        )
        refit_avg = float(np.mean(resid_b_full[others]))
        delta = baseline_avg - refit_avg
        verdict = "confirmed_suspect" if delta > 0.05 * baseline_avg else "downgraded_just_hard"
        stage_b_results[i] = dict(
            sample_index=i,
            calibration_file=(cal_names[i] if cal_names else ""),
            stage_a_residual_mrad=float(resid_a[i]),
            baseline_avg_others_mrad=baseline_avg,
            refit_avg_others_mrad=refit_avg,
            delta_mrad=delta,
            verdict=verdict,
        )
        log.info(
            f"  sample {i}: stageA_resid={resid_a[i]:.3f}  baseline_avg={baseline_avg:.4f}  "
            f"refit_avg={refit_avg:.4f}  delta={delta:.4f}  verdict={verdict}"
        )

    # ---------------------------------------------------------------- #
    # Write outputs                                                     #
    # ---------------------------------------------------------------- #
    import csv
    per_sample_csv = output_dir / "stage_a_per_sample_residuals.csv"
    order = np.argsort(-resid_a)
    with open(per_sample_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank", "sample_index", "calibration_file", "residual_mrad",
                          "flagged_candidate"])
        for rank, i in enumerate(order):
            writer.writerow([
                rank, int(i), (cal_names[i] if cal_names else ""),
                float(resid_a[i]), i in candidates,
            ])

    summary = dict(
        heliostat_id=heliostat_id,
        n_samples=N,
        stage_a_median_mrad=median_a,
        stage_a_mad_mrad=mad_a,
        stage_a_mean_mrad=float(np.mean(resid_a)),
        stage_a_max_mrad=float(np.max(resid_a)),
        flag_rule=f"residual > median + {_MAD_K}*MAD",
        flag_threshold_mrad=flag_threshold,
        n_candidates=len(candidates),
        candidates=candidates,
        stage_b=list(stage_b_results.values()),
        n_confirmed_suspect=sum(
            1 for v in stage_b_results.values() if v["verdict"] == "confirmed_suspect"
        ),
        n_downgraded_just_hard=sum(
            1 for v in stage_b_results.values() if v["verdict"] == "downgraded_just_hard"
        ),
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heliostat-id", required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)

    # "two_stage" subfolder: this is Experiment 2 (Stage-A residual screen +
    # Stage-B confirmatory refit). Experiment 1 (per-sample-fit-from-shared-init,
    # per_sample_fit_shared_init_check.py) writes to a sibling
    # "per_sample_from_shared_init" subfolder -- the two never collide.
    output_dir = args.output_dir or (
        _ROOT / "outputs" / "new_mapping_function" / "loo_sample_consistency"
        / args.heliostat_id / "two_stage"
    )
    device = get_device()
    run(args.heliostat_id, output_dir, device)


if __name__ == "__main__":
    main()
