"""AD39 -- FULL leave-one-out Stage-B refit, all 50 training samples.

Follow-up to loo_sample_consistency_check.py's two-stage screen. That
script only runs the expensive Stage-B refit for samples Stage A flags by
raw residual (median + 2*MAD) -- a cost-saving shortcut. The gap: a bad
sample the joint fit WARPS ITSELF AROUND can show a small own-residual
(so Stage A never flags it) while still dragging every other sample's fit
off -- classic high-leverage/low-residual point, invisible to a residual-only
screen. This script closes that gap: run the Stage-B refit-and-compare for
ALL N=50 samples, not just the 15 Stage-A flagged, and rank by delta
(baseline_avg_others - refit_avg_others) directly.

Reuses AD39's existing stage_a/ checkpoint and residuals
(outputs/new_mapping_function/loo_sample_consistency/AD39/two_stage/) and
the 15 stage_b/exclude_* refits already on disk from the prior run -- only
the remaining ~35 samples get a fresh refit.

Usage:
    python ad39_full_loo_check.py
"""

import csv
import json
import logging
import pathlib
import sys

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent.parent))
sys.path.insert(0, str(_here.parent))

import config as cfg  # noqa: E402
import train as tr  # noqa: E402
import loo_sample_consistency_check as loo  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

log = logging.getLogger(__name__)

HELIOSTAT_ID = "AD39"
_ROOT = _here.parents[2]
LOO_DIR = _ROOT / "outputs" / "new_mapping_function" / "loo_sample_consistency" / HELIOSTAT_ID / "two_stage"
STAGE_A_DIR = LOO_DIR / "stage_a"
STAGE_B_DIR = LOO_DIR / "stage_b"


def main() -> None:
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    device = get_device()
    loo._configure_cfg(HELIOSTAT_ID)
    scenario_path = loo._resolve_scenario_path(HELIOSTAT_ID)
    dummy_dataset_dir = _ROOT / "datasets" / "synthetic" / "unused_real_mode"

    stage_a_ckpt = STAGE_A_DIR / "stage1_checkpoint.pt"
    resid_a = loo._per_sample_residuals_from_checkpoint(
        HELIOSTAT_ID, scenario_path, stage_a_ckpt, device,
    )
    N = len(resid_a)
    cal_names = loo._calibration_filenames(HELIOSTAT_ID)
    if cal_names is not None and len(cal_names) != N:
        cal_names = None

    full_results = {}
    for i in range(N):
        others = [j for j in range(N) if j != i]
        baseline_avg = float(np.mean(resid_a[others]))

        stage_b_dir = STAGE_B_DIR / f"exclude_{i:03d}"
        ckpt_path = stage_b_dir / "stage1_checkpoint.pt"
        if not ckpt_path.exists():
            log.info(f"{HELIOSTAT_ID}: refit excluding sample {i} ({i+1}/{N})")
            tr.run(
                heliostat_id=HELIOSTAT_ID, dataset_dir=dummy_dataset_dir, output_dir=stage_b_dir,
                cfg=cfg, device=device, skip_stage2=True, make_plots=False,
                scenario_path=scenario_path, exclude_train_sample_index=i,
            )
        else:
            log.info(f"{HELIOSTAT_ID}: reusing existing refit for sample {i} ({i+1}/{N})")

        resid_b_full = loo._per_sample_residuals_from_checkpoint(
            HELIOSTAT_ID, scenario_path, ckpt_path, device,
        )
        refit_avg = float(np.mean(resid_b_full[others]))
        delta = baseline_avg - refit_avg
        # Also: did excluding it change how the EXCLUDED sample itself would
        # have fit (own residual under baseline vs. what a naive re-inclusion
        # would show) -- own_residual_baseline is the standard Stage-A number,
        # kept here for the leverage-vs-residual comparison.
        verdict = "confirmed_suspect" if delta > 0.05 * baseline_avg else "downgraded_just_hard"
        full_results[i] = dict(
            sample_index=i,
            calibration_file=(cal_names[i] if cal_names else ""),
            own_residual_baseline_mrad=float(resid_a[i]),
            baseline_avg_others_mrad=baseline_avg,
            refit_avg_others_mrad=refit_avg,
            delta_mrad=delta,
            verdict=verdict,
        )
        log.info(
            f"  sample {i}: own_resid={resid_a[i]:.3f}  baseline_avg={baseline_avg:.4f}  "
            f"refit_avg={refit_avg:.4f}  delta={delta:.4f}  verdict={verdict}"
        )

    ranked = sorted(full_results.values(), key=lambda r: -r["delta_mrad"])
    csv_path = LOO_DIR / "full_loo_all_samples.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank", "sample_index", "calibration_file", "own_residual_baseline_mrad",
                          "baseline_avg_others_mrad", "refit_avg_others_mrad", "delta_mrad", "verdict"])
        for rank, r in enumerate(ranked):
            writer.writerow([rank, r["sample_index"], r["calibration_file"],
                              r["own_residual_baseline_mrad"], r["baseline_avg_others_mrad"],
                              r["refit_avg_others_mrad"], r["delta_mrad"], r["verdict"]])

    n_confirmed = sum(1 for r in ranked if r["verdict"] == "confirmed_suspect")
    summary = dict(
        heliostat_id=HELIOSTAT_ID, n_samples=N,
        n_confirmed_suspect=n_confirmed,
        n_downgraded_just_hard=N - n_confirmed,
        top10_by_delta=ranked[:10],
    )
    (LOO_DIR / "full_loo_summary.json").write_text(json.dumps(summary, indent=2))
    log.info(json.dumps(summary, indent=2))
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {LOO_DIR / 'full_loo_summary.json'}")
    print(f"Confirmed suspect (full LOO, all {N} samples): {n_confirmed}")


if __name__ == "__main__":
    main()
