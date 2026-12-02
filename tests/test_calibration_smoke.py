"""A short end-to-end calibration of one real heliostat, to check that the whole setup works.

Needs the PAINT data and the scenario of the heliostat (``python -m
blocking_study.build_neighbourhood_scenario <id>``); skipped otherwise. The settings are tiny
(a few epochs, few rays), so the numbers say nothing about accuracy: the test checks that every
stage runs, the files are written, the errors are finite and Stage 1 beats the uncalibrated model.
"""

import argparse
import json
import math
import pathlib

import pytest

import config

HID = "BA72"
SCENARIO = pathlib.Path(config.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=HID))

pytestmark = [
    pytest.mark.data,
    pytest.mark.slow,
    pytest.mark.skipif(
        not (SCENARIO.exists() and config.BENCHMARK_CSV.exists() and config.CALIBRATION_DIR.exists()),
        reason="needs the benchmark data and the BA72 scenario",
    ),
]


def _config(loss: str):
    import run_calibration

    args = argparse.Namespace(
        stage1_epochs=20, stage2_epochs=4, surface_points=10, rays=5, patience=0, min_delta=0.1,
        smoke_test=True, seed=0,
    )
    cfg = run_calibration.build_config(args)
    cfg.STAGE1_EPOCHS, cfg.STAGE2_EPOCHS = 20, 4
    cfg.STAGE2_LOSS = loss
    cfg.STAGE2_BEST_MIN_EPOCH = 0
    return cfg


@pytest.mark.parametrize("loss", ["focal_spot", "projection", "contour"])
def test_calibration_runs_with_each_stage2_loss(loss, tmp_path):
    import run_calibration

    meta = run_calibration.calibrate(HID, tmp_path, _config(loss), SCENARIO)

    for name in ("run_meta.json", "results.json", "stage1_checkpoint.pt", "stage2_checkpoint.pt",
                 "kinematic_parameters.json", "epoch_log.csv"):
        assert (tmp_path / name).exists(), name
    assert json.loads((tmp_path / "run_meta.json").read_text())["heliostat_id"] == HID

    before = meta["test_before_training"]["direction_mrad_median"]
    after1 = meta["test_after_stage1"]["direction_mrad_median"]
    after2 = meta["test_after_stage2"]["direction_mrad_median"]
    assert all(math.isfinite(v) for v in (before, after1, after2))
    assert after1 < before, "Stage 1 should improve on the uncalibrated model"


def test_flat_neighbours_run_starts_from_the_stage1_checkpoint(tmp_path):
    import run_calibration

    first = tmp_path / "a"
    run_calibration.calibrate(HID, first, _config("focal_spot"), SCENARIO)
    blockers = json.loads((SCENARIO.parent / "blockers.json").read_text())["blockers"]
    second = tmp_path / "b"
    meta = run_calibration.calibrate(
        HID, second, _config("focal_spot"), SCENARIO,
        blocking=True, blocking_fixed_tilt=(blockers, 1.0),
        stage1_checkpoint=first / "stage1_checkpoint.pt",
    )
    assert math.isfinite(meta["test_after_stage2"]["direction_mrad_median"])
