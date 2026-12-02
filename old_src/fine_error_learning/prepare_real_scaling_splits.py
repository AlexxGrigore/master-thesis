"""Create deterministic nested real-data FEL cohorts.

The fixed twelve-heliostat generalization set is excluded first.  The remaining
deflectometry heliostats are ordered with greedy farthest-point sampling over
their field East/North coordinates.  Prefixes of that order therefore form
nested, spatially representative 125-, 250-, and 360-heliostat training sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import h5py
import pandas as pd

from fine_error_learning.config import HELDOUT_IDS


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-csv", type=pathlib.Path, required=True)
    parser.add_argument("--scenario-root", type=pathlib.Path, required=True)
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    return parser.parse_args()


def _position(path: pathlib.Path, heliostat_id: str) -> tuple[float, float]:
    with h5py.File(path, "r") as handle:
        east, north = handle[f"heliostats/{heliostat_id}/position"][:2]
    return float(east), float(north)


def _farthest_point_order(
    positions: dict[str, tuple[float, float]],
) -> list[str]:
    """Return a deterministic greedy maximin traversal of field positions."""
    remaining = set(positions)
    center_e = sum(p[0] for p in positions.values()) / len(positions)
    center_n = sum(p[1] for p in positions.values()) / len(positions)
    first = min(
        remaining,
        key=lambda hid: (
            (positions[hid][0] - center_e) ** 2
            + (positions[hid][1] - center_n) ** 2,
            hid,
        ),
    )
    order = [first]
    remaining.remove(first)
    minimum_distance_squared = {
        hid: (positions[hid][0] - positions[first][0]) ** 2
        + (positions[hid][1] - positions[first][1]) ** 2
        for hid in remaining
    }
    while remaining:
        next_id = min(
            remaining,
            key=lambda hid: (-minimum_distance_squared[hid], hid),
        )
        order.append(next_id)
        remaining.remove(next_id)
        for hid in remaining:
            distance_squared = (
                (positions[hid][0] - positions[next_id][0]) ** 2
                + (positions[hid][1] - positions[next_id][1]) ** 2
            )
            minimum_distance_squared[hid] = min(
                minimum_distance_squared[hid], distance_squared
            )
    return order


def _availability(
    frame: pd.DataFrame, dataset_root: pathlib.Path, ids: list[str]
) -> dict[str, dict[str, int]]:
    selected = frame[frame["HeliostatId"].isin(ids)]
    result: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        rows = selected[selected["Split"] == split]
        complete = 0
        for measurement_id in rows["Id"]:
            calibration = (
                dataset_root
                / "calibration_properties"
                / split
                / f"{measurement_id}-calibration-properties.json"
            )
            flux = dataset_root / "flux_image" / split / f"{measurement_id}-flux.png"
            complete += int(calibration.is_file() and flux.is_file())
        result[split] = {"requested": len(rows), "complete_pairs": complete}
    return result


def main() -> None:
    args = _parse_args()
    frame = pd.read_csv(args.benchmark_csv)
    benchmark_ids = set(frame["HeliostatId"].unique())
    scenario_paths = {
        path.parent.name: path
        for path in args.scenario_root.glob("*/scenario.h5")
    }
    cohort = sorted(benchmark_ids & set(scenario_paths))
    heldout = list(HELDOUT_IDS)
    if not set(heldout) <= set(cohort):
        missing = sorted(set(heldout) - set(cohort))
        raise RuntimeError(f"Held-out heliostats missing from cohort: {missing}")
    train_ids = sorted(set(cohort) - set(heldout))
    if len(cohort) != 372 or len(train_ids) != 360:
        raise RuntimeError(
            f"Expected 372 total / 360 train, got {len(cohort)} / {len(train_ids)}"
        )

    positions = {
        hid: _position(scenario_paths[hid], hid)
        for hid in train_ids
    }
    order = _farthest_point_order(positions)
    subsets = {str(size): order[:size] for size in (125, 250, 360)}
    if not set(subsets["125"]) <= set(subsets["250"]) <= set(subsets["360"]):
        raise RuntimeError("Generated cohorts are not nested")

    payload = {
        "method": "greedy farthest-point prefixes over scenario East/North positions",
        "benchmark_csv": str(args.benchmark_csv),
        "scenario_root": str(args.scenario_root),
        "heldout_ids": heldout,
        "subsets": subsets,
        "availability": {
            size: _availability(frame, args.dataset_root, ids)
            for size, ids in subsets.items()
        },
        "heldout_availability": _availability(frame, args.dataset_root, heldout),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "real_deflectometry_scaling_splits.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    for size, ids in subsets.items():
        (args.output_dir / f"train_{size}.txt").write_text("\n".join(ids) + "\n")
    (args.output_dir / "heldout_12.txt").write_text("\n".join(heldout) + "\n")

    lines = [
        "# Real deflectometry scaling cohorts",
        "",
        f"Manifest SHA-256: `{payload['sha256']}`",
        "",
        "| cohort | heliostats | train pairs | validation pairs | test pairs |",
        "|---|---:|---:|---:|---:|",
    ]
    for size in ("125", "250", "360"):
        availability = payload["availability"][size]
        lines.append(
            f"| train-{size} | {size} | "
            f"{availability['train']['complete_pairs']}/{availability['train']['requested']} | "
            f"{availability['validation']['complete_pairs']}/{availability['validation']['requested']} | "
            f"{availability['test']['complete_pairs']}/{availability['test']['requested']} |"
        )
    availability = payload["heldout_availability"]
    lines.append(
        "| heldout-12 | 12 | "
        f"{availability['train']['complete_pairs']}/{availability['train']['requested']} | "
        f"{availability['validation']['complete_pairs']}/{availability['validation']['requested']} | "
        f"{availability['test']['complete_pairs']}/{availability['test']['requested']} |"
    )
    lines += [
        "",
        "The 125 set is a prefix of 250, which is a prefix of 360. The held-out "
        "heliostats are absent from every training set.",
    ]
    (args.output_dir / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
