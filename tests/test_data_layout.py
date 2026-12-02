"""The PAINT data on disk, in the layout ``python -m data.download`` produces.

Skipped when the data is not there; after downloading, these tests tell whether the setup is right.
"""

import csv
from collections import Counter

import pytest

import config

pytestmark = pytest.mark.data

needs_split = pytest.mark.skipif(not config.BENCHMARK_CSV.exists(), reason="benchmark split not downloaded")


@needs_split
def test_split_file_has_50_20_20_per_heliostat():
    counts: dict[str, Counter] = {}
    with open(config.BENCHMARK_CSV, newline="") as handle:
        for row in csv.DictReader(handle):
            counts.setdefault(row["HeliostatId"], Counter())[row["Split"]] += 1
    assert counts, "empty split file"
    for hid, c in counts.items():
        assert (c["train"], c["validation"], c["test"]) == (50, 20, 20), hid


@needs_split
def test_calibration_items_exist_for_every_split():
    for folder in (config.CALIBRATION_DIR, config.REAL_FLUX_DIR):
        for split in ("train", "validation", "test"):
            assert (folder / split).is_dir(), f"missing {folder / split}"
            assert next((folder / split).iterdir(), None) is not None, f"empty {folder / split}"


@pytest.mark.skipif(not config.HELIOSTATS_DIR.exists(), reason="heliostat files not downloaded")
def test_heliostat_properties_and_tower_file():
    assert (config.HELIOSTATS_DIR / "WRI1030197-tower-measurements.json").exists()
    folders = [p for p in config.HELIOSTATS_DIR.iterdir() if p.is_dir()]
    assert folders
    some = folders[0]
    assert (some / "Properties" / f"{some.name}-heliostat-properties.json").exists()


@needs_split
def test_study_set_is_a_subset_of_the_benchmark():
    from data import heliostats

    assert set(heliostats.study_heliostats()) <= heliostats.benchmark_heliostats()
