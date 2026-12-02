"""Paths, defaults and the blocker screen's thresholds (no data needed)."""

import importlib
import pathlib

import config
from blocking_study import screen_field
from calibration import defaults


def test_roots_default_to_the_checkout(monkeypatch):
    for variable in ("THESIS_DATA_ROOT", "THESIS_OUTPUT_ROOT", "THESIS_SCENARIO_ROOT"):
        monkeypatch.delenv(variable, raising=False)
    cfg = importlib.reload(config)
    assert cfg.DATA_ROOT == cfg.REPO_ROOT / "datasets"
    assert cfg.OUTPUT_ROOT == cfg.REPO_ROOT / "outputs"
    assert cfg.SCENARIO_ROOT == cfg.REPO_ROOT / "scenarios"


def test_roots_follow_environment_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("THESIS_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("THESIS_OUTPUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setenv("THESIS_SCENARIO_ROOT", str(tmp_path / "scen"))
    cfg = importlib.reload(config)
    try:
        assert cfg.PAINT_DIR == tmp_path / "data" / "paint"
        assert cfg.output_dir("x") == tmp_path / "out" / "x"
        assert pathlib.Path(cfg.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id="BA72")) == (
            tmp_path / "scen" / "neighbourhoods" / "BA72" / "scenario.h5"
        )
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_benchmark_is_the_50_20_20_split():
    assert config.BENCHMARK_NAME == "benchmark_split-balanced_train-50_validation-20"
    assert config.BENCHMARK_CSV.name == config.BENCHMARK_NAME + ".csv"


def test_defaults_name_the_four_losses():
    assert defaults.STAGE1_LOSS == "forward_aim"
    assert defaults.STAGE2_LOSS in ("focal_spot", "projection", "contour")


def test_screen_thresholds():
    assert screen_field.DEFAULT_RULE == "flat"
    assert screen_field.MIN_PCT == {"flat": 5.0, "receiver": 1.0}
    assert screen_field.ELIGIBLE_MIN_PCT == 5.0


def test_eligible_counts_by_split():
    result = {
        "per_photo": [
            {"split": "train", "max_pct": 4.9},
            {"split": "train", "max_pct": 5.0},
            {"split": "validation", "max_pct": 30.0},
            {"split": "test", "max_pct": 0.0},
        ]
    }
    assert screen_field.eligible_counts(result) == {"train": 1, "validation": 1, "test": 0}
    assert screen_field.eligible_counts(result, min_pct=1.0)["train"] == 2
