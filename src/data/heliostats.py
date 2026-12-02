"""Which heliostats the large-scale experiments cover, and whether their data is present.

The study set is every heliostat that

* appears in the 50/20/20 benchmark split (``config.BENCHMARK_CSV``),
* has a filled deflectometry surface file under ``config.HELIOSTATS_DIR``, and
* is not in ``config.EXCLUDED_HELIOSTATS``.

Usage (from ``src/``)::

    python -m data.heliostats                 # print count and ids
    python -m data.heliostats --check         # also verify scenarios and images
    python -m data.heliostats --write ids.txt # one id per line, for SLURM arrays
    python -m data.heliostats --blockable --write slurm/blockable.txt   # heliostats with blockable photos
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402


def benchmark_heliostats() -> set[str]:
    """Return heliostat ids that appear in the benchmark split CSV."""
    with open(paths.BENCHMARK_CSV, newline="") as handle:
        return {row["HeliostatId"] for row in csv.DictReader(handle)}


def deflectometry_heliostats() -> set[str]:
    """Return heliostat ids that have a filled deflectometry file on disk."""
    ids = set()
    for folder in paths.HELIOSTATS_DIR.iterdir():
        if next(folder.glob("Deflectometry/*-filled-*-deflectometry.h5"), None):
            ids.add(folder.name)
    return ids


def study_heliostats() -> list[str]:
    """Return the sorted ids of the heliostats used by the large-scale runs."""
    ids = benchmark_heliostats() & deflectometry_heliostats()
    return sorted(ids - set(paths.EXCLUDED_HELIOSTATS))


def blockable_heliostats() -> list[str]:
    """Return the ids with at least one blockable train photo, most blockable photos first.

    Reads the blocking screen (``config.SCREEN_DIR``, written by
    ``python -m blocking_study.screen_field``); a photo is blockable when its maximum blocked
    share reaches ``screen_field.ELIGIBLE_MIN_PCT``.
    """
    import json

    from blocking_study.screen_field import eligible_counts

    counts = {}
    for file in paths.SCREEN_DIR.glob("*.json"):
        n_train = eligible_counts(json.loads(file.read_text()))["train"]
        if n_train:
            counts[file.stem] = n_train
    return sorted(counts, key=lambda hid: (-counts[hid], hid))


def samples_per_split(heliostat_id: str) -> dict[str, int]:
    """Count calibration samples of one heliostat per split in the benchmark CSV."""
    counts = {"train": 0, "validation": 0, "test": 0}
    with open(paths.BENCHMARK_CSV, newline="") as handle:
        for row in csv.DictReader(handle):
            if row["HeliostatId"] == heliostat_id:
                counts[row["Split"]] += 1
    return counts


def check(heliostat_ids: list[str]) -> list[str]:
    """Return problems found for the given heliostats (empty list means all present)."""
    problems = []
    for hid in heliostat_ids:
        scenario = pathlib.Path(paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=hid))
        if not scenario.exists():
            problems.append(f"{hid}: missing scenario {scenario}")
    for split in ("train", "validation", "test"):
        folder = paths.CALIBRATION_DIR / split
        if not folder.exists():
            problems.append(f"missing calibration folder {folder}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify scenarios are present")
    parser.add_argument("--blockable", action="store_true",
                        help="list the heliostats with blockable train photos (needs the blocking screen)")
    parser.add_argument("--write", type=pathlib.Path, default=None, help="write one id per line")
    args = parser.parse_args()
    print(paths.describe())
    ids = blockable_heliostats() if args.blockable else study_heliostats()
    print(f"\n{len(ids)} heliostats in the {'blockable' if args.blockable else 'study'} set")
    print(" ".join(ids))
    if args.write:
        args.write.write_text("\n".join(ids) + "\n")
        print(f"\nwrote {args.write}")
    if args.check:
        problems = check(ids)
        print(f"\n{len(problems)} problems")
        for line in problems[:50]:
            print("  ", line)


if __name__ == "__main__":
    main()
