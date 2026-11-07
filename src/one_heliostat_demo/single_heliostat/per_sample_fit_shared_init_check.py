"""Per-sample consistency diagnostic for real-data calibration samples (Experiment 1).

This is the "per-sample-fit-from-shared-init" design: it runs alongside, and is
independent from, the two-stage Cook's-distance-style screen in
loo_sample_consistency_check.py (Experiment 2). The two experiments answer a
related but different question and write to separate output subfolders
(per_sample_from_shared_init/ here vs two_stage/ there) so neither overwrites
the other.

Question
--------
For a given heliostat's training set, is any single calibration sample
inconsistent with the rest (bad motor reading, bad centroid extraction,
timestamp mismatch, ...)? A sample that is fundamentally wrong cannot be
fit well even by a fully free kinematic model, while a good sample can.

Method
------
1. Load the heliostat's standard real-data Stage-1 training split (same path
   as run_ba72_real_data_stage1.py / run_real_data_stage1.py: PAINT benchmark
   ``benchmark_split-balanced_train-50_validation-20``, fixed split honored
   verbatim, DATA_MODE="real").
2. Compute the Kabsch/Wahba geometric-orientation init ONCE from the FULL
   training set (all N samples). This is a shared starting point for every
   per-sample fit below -- there is no per-sample leave-one-out step in the
   init (that would recompute the init N times; instead the init is fixed
   once and reused).
3. For each sample i independently: reset the kinematic model to the
   post-geometric-init state, then run the SAME Stage-1 optimizer loop
   train.py uses (Adam, per-group LRs, gradient clipping, ReduceLROnPlateau,
   full-parameter bounds, best-epoch-by-mrad restore) but with the training
   objective restricted to ONLY sample i's ForwardAimLoss residual.
4. Record the final mrad residual for sample i, whether any bound-clamped
   parameter ended pinned at its bound, and the epoch count run.
5. Tally: how many/what fraction of samples end with a high residual
   (reported as a distribution, no single hardcoded pass/fail threshold)
   and how many have a bound-pinned parameter.

A sample that a fully free model still cannot fit (high residual and/or a
parameter pinned at a wide bound) is flagged as suspect -- it is not excluded
from anything, only reported.

Bound regime for this script only (NOT config.py's default)
-------------------------------------------------------------
This script overrides the two ANGULAR full-parameter training bounds to
+-50 mrad (0.05 rad) for the per-sample fits:
    _BOUND_ROTATION_TRAIN_RAD        = 0.05   (config.py default: 0.5 rad)
    _BOUND_ACTUATOR_ANGLE_TRAIN_RAD  = 0.05   (config.py default: 0.5 rad)
This override is applied on the imported config MODULE OBJECT in this
process only (mutated after import, exactly like run_ba72_real_data_stage1.py
already does for BASE_LR/STAGE1_EPOCHS) -- config.py on disk is untouched, and
every other script that imports config.py is unaffected. All other bounds
(actuator stroke, offset, pivot radius, translation, base position) keep
config.py's own full-parameter defaults.

Usage
-----
    python per_sample_fit_shared_init_check.py --heliostat-id BA72
    python per_sample_fit_shared_init_check.py --heliostat-id AA23 \
        --output-dir /custom/output/dir
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import pathlib
import sys
import time

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent   # single_heliostat/
_src = _here.parent.parent                         # src/
_paint = _src.parent.parent / "PAINT"
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_here))
if _paint.exists():
    sys.path.insert(0, str(_paint))

from artist.util import get_device, indices, set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
import train as tr  # noqa: E402
from artist_extensions.loss_functions_ext import ForwardAimLoss, robust_reduce  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]  # master-thesis/
BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
PAINT_DIR = _ROOT / "datasets" / "paint"

# This script's local bound override -- see module docstring.
_LOCAL_BOUND_ROTATION_TRAIN_RAD = 0.05
_LOCAL_BOUND_ACTUATOR_ANGLE_TRAIN_RAD = 0.05

# Tolerance for flagging a parameter as "pinned at its bound": within this
# fraction of the bound's half-width of the clamp edge.
_PIN_REL_TOL = 0.02


def _configure_cfg(heliostat_id: str) -> None:
    """Mutate the imported config module in-process (this run only)."""
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = BENCHMARK_NAME
    cfg.BENCHMARK_CSV = PAINT_DIR / "splits" / f"{BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = PAINT_DIR / BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = PAINT_DIR / BENCHMARK_NAME / "flux_image"
    cfg.HELIOSTAT_ID = heliostat_id
    # Local-only angular bound override -- see module docstring. Everything
    # else (STAGE1_LOSS, STAGE1_REDUCTION, GEOMETRIC_INIT*, OPTIMIZE_*,
    # BASE_LR, STAGE1_EPOCHS, actuator/offset/pivot/translation/base bounds)
    # is left at config.py's own defaults, i.e. the standard Stage-1 regime.
    cfg._BOUND_ROTATION_TRAIN_RAD = _LOCAL_BOUND_ROTATION_TRAIN_RAD
    cfg._BOUND_ACTUATOR_ANGLE_TRAIN_RAD = _LOCAL_BOUND_ACTUATOR_ANGLE_TRAIN_RAD
    # STAGE1_EPOCHS: config.py's own default is 100, but the STANDARD Stage-1
    # baseline (src/standard_results/build_standard.py, sourced from
    # robust_loss_sweep.py) uses 500 -- that is "the standard Stage-1 regime"
    # this diagnostic is meant to reuse. Stage 1 never ray-traces, so 500
    # epochs x N per-sample fits is still cheap (seconds, not minutes).
    cfg.STAGE1_EPOCHS = 500


def _resolve_scenario_path(heliostat_id: str) -> pathlib.Path:
    scenario_path = pathlib.Path(cfg.SCENARIO_PATH_TEMPLATE.format(heliostat_id=heliostat_id))
    if scenario_path.exists():
        return scenario_path
    fallback = _ROOT / "scenarios" / "neighbourhoods" / heliostat_id / "scenario.h5"
    if fallback.exists():
        log.info(f"No single-heliostat scenario for {heliostat_id}; using {fallback}")
        return fallback
    raise FileNotFoundError(f"Neither {scenario_path} nor {fallback} exists for {heliostat_id}.")


def _calibration_filenames(heliostat_id: str) -> list[str] | None:
    """Best-effort per-sample source-file names, for cross-referencing suspect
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


def _make_apply_bounds(kinematic, cfg, init_angle, init_offset, init_translation,
                        init_stroke, init_pivot, opt_stroke: bool, opt_pivot: bool):
    """Reconstruction of train.py's `_apply_bounds` closure (~line 2165), so the
    per-sample fits use the IDENTICAL full-parameter bound regime (with this
    script's local angular-bound override picked up automatically via cfg,
    since these are read from cfg at call time, not hardcoded here)."""
    b_rot = getattr(cfg, "_BOUND_ROTATION_TRAIN_RAD", cfg._BOUND_ROTATION_RAD)
    b_angle = getattr(cfg, "_BOUND_ACTUATOR_ANGLE_TRAIN_RAD", cfg._BOUND_ACTUATOR_ANGLE_RAD)
    b_coff = getattr(cfg, "_BOUND_ACTUATOR_OFFSET_TRAIN_M", cfg._BOUND_ACTUATOR_OFFSET_M)
    b_pivot = getattr(cfg, "_BOUND_PIVOT_RADIUS_TRAIN_M", 0.02)
    b_transl = getattr(cfg, "_BOUND_TRANSLATION_TRAIN_M", cfg._BOUND_TRANSLATION_M)
    b_basep = getattr(cfg, "_BOUND_BASE_POSITION_TRAIN_M", cfg._BOUND_BASE_POSITION_M)

    def _apply_bounds():
        kinematic.translation_deviation_parameters.data.clamp_(
            init_translation - b_transl, init_translation + b_transl,
        )
        kinematic.rotation_deviation_parameters.data.clamp_(-b_rot, b_rot)
        kinematic.actuators.optimizable_parameters.data[
            :, indices.actuator_initial_angle, :
        ].clamp_(init_angle - b_angle, init_angle + b_angle)
        kinematic.actuators.non_optimizable_parameters.data[
            :, indices.actuator_offset, :
        ].clamp_(init_offset - b_coff, init_offset + b_coff)
        if opt_stroke:
            kinematic.actuators.optimizable_parameters.data[
                :, indices.actuator_initial_stroke_length, :
            ].clamp_(
                init_stroke - cfg._BOUND_ACTUATOR_STROKE_TRAIN_M,
                init_stroke + cfg._BOUND_ACTUATOR_STROKE_TRAIN_M,
            )
        if opt_pivot:
            kinematic.actuators.non_optimizable_parameters.data[
                :, indices.actuator_pivot_radius, :
            ].clamp_(init_pivot - b_pivot, init_pivot + b_pivot)
        if hasattr(kinematic, "_base_position_deviation"):
            kinematic._base_position_deviation.data.clamp_(-b_basep, b_basep)

    bounds = dict(
        rotation=b_rot, actuator_angle=b_angle, actuator_offset=b_coff,
        actuator_pivot=b_pivot, translation=b_transl, base_position=b_basep,
        actuator_stroke=getattr(cfg, "_BOUND_ACTUATOR_STROKE_TRAIN_M", None),
    )
    return _apply_bounds, bounds


def _check_pinned(kinematic, init_angle, init_offset, init_translation, init_stroke,
                   init_pivot, bounds, opt_stroke: bool, opt_pivot: bool) -> list[str]:
    """Which parameter groups ended within _PIN_REL_TOL of their clamp edge."""
    pinned = []

    def _near_edge(val, center, half_width, name):
        if half_width is None or half_width == 0:
            return
        dist = (val - center).abs()
        if (dist >= (1.0 - _PIN_REL_TOL) * half_width).any():
            pinned.append(name)

    _near_edge(kinematic.translation_deviation_parameters.data, init_translation,
               bounds["translation"], "translation")
    _near_edge(kinematic.rotation_deviation_parameters.data, 0.0,
               bounds["rotation"], "rotation")
    _near_edge(
        kinematic.actuators.optimizable_parameters.data[:, indices.actuator_initial_angle, :],
        init_angle, bounds["actuator_angle"], "actuator_angle",
    )
    _near_edge(
        kinematic.actuators.non_optimizable_parameters.data[:, indices.actuator_offset, :],
        init_offset, bounds["actuator_offset"], "actuator_offset",
    )
    if opt_stroke:
        _near_edge(
            kinematic.actuators.optimizable_parameters.data[
                :, indices.actuator_initial_stroke_length, :
            ], init_stroke, bounds["actuator_stroke"], "actuator_stroke",
        )
    if opt_pivot:
        _near_edge(
            kinematic.actuators.non_optimizable_parameters.data[:, indices.actuator_pivot_radius, :],
            init_pivot, bounds["actuator_pivot"], "actuator_pivot",
        )
    if hasattr(kinematic, "_base_position_deviation"):
        _near_edge(kinematic._base_position_deviation.data, 0.0,
                   bounds["base_position"], "base_position")
    return pinned


def run(heliostat_id: str, output_dir: pathlib.Path, device: torch.device) -> dict:
    _configure_cfg(heliostat_id)
    scenario_path = _resolve_scenario_path(heliostat_id)

    scenario, hg, hel_dist_m, hel_idx = tr._load_scenario(
        heliostat_id, cfg, device, scenario_path=scenario_path
    )
    kinematic = hg.kinematics
    n_hel = hg.number_of_heliostats

    train_data, _val, _test, _pool_rays = tr._load_fixed_split_real(
        heliostat_id, cfg, hg, scenario, device, hel_idx=hel_idx, n_hel=n_hel,
    )
    (train_flux, train_centroids, train_rays,
     train_motor_pos, train_active_mask, train_target_mask) = train_data
    N = train_flux.shape[0]
    log.info(f"{heliostat_id}: {N} training samples, dist-to-tower={hel_dist_m:.1f} m")

    cal_names = _calibration_filenames(heliostat_id)
    if cal_names is not None and len(cal_names) != N:
        log.warning(f"calibration filename count ({len(cal_names)}) != N ({N}); dropping names")
        cal_names = None

    # -- Setup: gradient hooks, base-position deviation, bound snapshots -----
    init_angle, init_offset, init_translation, init_stroke, init_pivot = \
        tr._setup_kinematic_for_training(kinematic, device, cfg)
    opt_stroke = bool(getattr(cfg, "OPTIMIZE_ACTUATOR_STROKE", False))
    opt_pivot = bool(getattr(cfg, "OPTIMIZE_PIVOT_RADIUS", False))
    apply_bounds, bounds = _make_apply_bounds(
        kinematic, cfg, init_angle, init_offset, init_translation, init_stroke,
        init_pivot, opt_stroke, opt_pivot,
    )
    log.info(f"Bounds in effect (this script): rotation=+-{bounds['rotation']*1000:.0f} mrad, "
             f"actuator_angle=+-{bounds['actuator_angle']*1000:.0f} mrad, "
             f"actuator_offset=+-{bounds['actuator_offset']*1000:.0f} mm, "
             f"actuator_stroke=+-{(bounds['actuator_stroke'] or 0)*1000:.0f} mm, "
             f"pivot=+-{bounds['actuator_pivot']*1000:.0f} mm, "
             f"translation=+-{bounds['translation']*1000:.0f} mm, "
             f"base_position=+-{bounds['base_position']*1000:.0f} mm")

    def _current_base_pos() -> torch.Tensor:
        return kinematic._base_position_deviation.detach()

    # -- Geometric init ONCE, from the FULL training set (no per-sample
    #    leave-one-out recomputation of this step). ---------------------------
    if (getattr(cfg, "GEOMETRIC_INIT", False)
            and getattr(cfg, "STAGE1_LOSS", "forward_aim") == "forward_aim"):
        tr._geometric_init(
            kinematic, hg, train_motor_pos, train_rays, train_centroids,
            train_active_mask, _current_base_pos(), cfg, device,
        )
        apply_bounds()
    else:
        raise RuntimeError(
            "This diagnostic assumes STAGE1_LOSS=='forward_aim' and GEOMETRIC_INIT=True "
            "(the project's standard Stage-1 regime); config.py has been changed."
        )

    # Shared post-geometric-init snapshot -- restored before every per-sample fit.
    shared_init = {
        "translation": kinematic.translation_deviation_parameters.data.clone(),
        "rotation": kinematic.rotation_deviation_parameters.data.clone(),
        "act_opt": kinematic.actuators.optimizable_parameters.data.clone(),
        "act_nonopt": kinematic.actuators.non_optimizable_parameters.data.clone(),
        "base_pos": kinematic._base_position_deviation.data.clone(),
    }

    fwd_loss = ForwardAimLoss()
    s1_reduction = getattr(cfg, "STAGE1_REDUCTION", "l2")
    s1_huber_delta = getattr(cfg, "STAGE1_HUBER_DELTA", 3.0)
    epochs = int(cfg.STAGE1_EPOCHS)
    active_mask_1 = tr._one_hot_active(hel_idx, 1, n_hel, device)

    results = []
    t0 = time.time()
    for i in range(N):
        m_i = train_motor_pos[i:i + 1]
        r_i = train_rays[i:i + 1]
        c_i = train_centroids[i:i + 1]

        # Reset to the shared geometric-init state.
        kinematic.translation_deviation_parameters.data.copy_(shared_init["translation"])
        kinematic.rotation_deviation_parameters.data.copy_(shared_init["rotation"])
        kinematic.actuators.optimizable_parameters.data.copy_(shared_init["act_opt"])
        kinematic.actuators.non_optimizable_parameters.data.copy_(shared_init["act_nonopt"])
        kinematic._base_position_deviation.data.copy_(shared_init["base_pos"])

        optimizer, scheduler = tr._build_s1_optimizer(kinematic, cfg)

        best_mrad = float("inf")
        best_params = None
        mrad_history = []
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad()
            hg.activate_heliostats(active_heliostats_mask=active_mask_1, device=device)
            bpd = kinematic._base_position_deviation
            rep = bpd.repeat_interleave(active_mask_1, dim=0)
            pad = torch.zeros(rep.shape[0], 1, device=device)
            kinematic.active_heliostat_positions = (
                kinematic.active_heliostat_positions + torch.cat([rep, pad], dim=1)
            )
            origins = kinematic.active_heliostat_positions[:, :3]

            lps = fwd_loss(m_i, r_i, c_i, origins, kinematic, device)
            loss = robust_reduce(lps, mode=s1_reduction, delta_mrad=s1_huber_delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [kinematic.translation_deviation_parameters,
                 kinematic.rotation_deviation_parameters,
                 kinematic.actuators.optimizable_parameters,
                 kinematic.actuators.non_optimizable_parameters,
                 kinematic._base_position_deviation],
                max_norm=1.0,
            )
            optimizer.step()
            apply_bounds()

            with torch.no_grad():
                mrad = fwd_loss(m_i, r_i, c_i, origins, kinematic, device,
                                 return_mrad=True).item()
            mrad_history.append(mrad)
            scheduler.step(loss.item())

            if mrad < best_mrad:
                best_mrad = mrad
                best_params = {
                    "translation": kinematic.translation_deviation_parameters.data.clone(),
                    "rotation": kinematic.rotation_deviation_parameters.data.clone(),
                    "act_opt": kinematic.actuators.optimizable_parameters.data.clone(),
                    "act_nonopt": kinematic.actuators.non_optimizable_parameters.data.clone(),
                    "base_pos": kinematic._base_position_deviation.data.clone(),
                }

        # Restore the best epoch for this sample before checking pins/residual.
        kinematic.translation_deviation_parameters.data.copy_(best_params["translation"])
        kinematic.rotation_deviation_parameters.data.copy_(best_params["rotation"])
        kinematic.actuators.optimizable_parameters.data.copy_(best_params["act_opt"])
        kinematic.actuators.non_optimizable_parameters.data.copy_(best_params["act_nonopt"])
        kinematic._base_position_deviation.data.copy_(best_params["base_pos"])

        pinned = _check_pinned(
            kinematic, init_angle, init_offset, init_translation, init_stroke,
            init_pivot, bounds, opt_stroke, opt_pivot,
        )

        results.append(dict(
            sample_index=i,
            calibration_file=(cal_names[i] if cal_names else ""),
            final_mrad=best_mrad,
            n_epochs_run=epochs,
            bound_pinned=bool(pinned),
            pinned_params="|".join(pinned),
        ))
        log.info(f"  [{i + 1}/{N}] final_mrad={best_mrad:.3f}  pinned={pinned or 'none'}")

    elapsed_min = (time.time() - t0) / 60.0
    log.info(f"{heliostat_id}: done, {N} per-sample fits in {elapsed_min:.1f} min")

    # -- Write outputs -----------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "per_sample_results.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    mrads = np.array([r["final_mrad"] for r in results])
    n_pinned = sum(r["bound_pinned"] for r in results)
    summary = dict(
        heliostat_id=heliostat_id,
        n_samples=N,
        hel_dist_m=hel_dist_m,
        stage1_epochs=epochs,
        bound_rotation_mrad=bounds["rotation"] * 1000,
        bound_actuator_angle_mrad=bounds["actuator_angle"] * 1000,
        n_bound_pinned=int(n_pinned),
        frac_bound_pinned=float(n_pinned) / N,
        final_mrad_min=float(mrads.min()),
        final_mrad_median=float(np.median(mrads)),
        final_mrad_mean=float(mrads.mean()),
        final_mrad_p90=float(np.percentile(mrads, 90)),
        final_mrad_max=float(mrads.max()),
        elapsed_min=elapsed_min,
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

    # "per_sample_from_shared_init" subfolder: this is Experiment 1. Experiment
    # 2 (loo_sample_consistency_check.py, Stage-A screen + Stage-B refit) writes
    # to a sibling "two_stage" subfolder -- the two never collide.
    output_dir = args.output_dir or (
        _ROOT / "outputs" / "new_mapping_function" / "loo_sample_consistency"
        / args.heliostat_id / "per_sample_from_shared_init"
    )
    device = get_device()
    run(args.heliostat_id, output_dir, device)


if __name__ == "__main__":
    main()
