"""Download the PAINT data the pipeline needs, in the layout ``config.py`` expects.

Subcommands (from ``src/``)::

    python -m data.download metadata            # calibration metadata of every heliostat
    python -m data.download benchmark           # the 50/20/20 split, calibration properties and flux images
    python -m data.download properties          # kinematic properties of every heliostat (for the scenarios)
    python -m data.download deflectometry --ids BA72 AM38    # measured mirror surfaces
    python -m data.download deflectometry --benchmark        # ... for every heliostat of the split

Everything lands under ``config.PAINT_DIR`` (``THESIS_DATA_ROOT/paint``)::

    metadata/calibration_metadata_all_heliostats.csv
    splits/benchmark_split-balanced_train-50_validation-20.csv
    benchmark_split-balanced_train-50_validation-20/{calibration_properties,flux_image}/<split>/
    heliostats/<id>/{Properties,Deflectometry}/
    heliostats/WRI1030197-tower-measurements.json

The flux images are the bulk of the download (the data used for the paper is about 11 GB in
total). Downloads resume after an interruption. The receiver geometry the scenarios need is
fetched with ``python -m data.download tower``.
"""

from __future__ import annotations

import argparse
import csv
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402

TRAIN_SIZE = 50
VALIDATION_SIZE = 20  # the rest of each heliostat's pool is the test set
METADATA_FILE = paths.PAINT_DIR / "metadata" / "calibration_metadata_all_heliostats.csv"

log = logging.getLogger("download")


def download_metadata() -> pathlib.Path:
    """Fetch the calibration metadata of every heliostat (needed to build the split)."""
    from paint.data import StacClient

    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if METADATA_FILE.exists():
        log.info(f"metadata present: {METADATA_FILE}")
        return METADATA_FILE
    StacClient(output_dir=METADATA_FILE.parent).get_heliostat_metadata(heliostats=None)
    return METADATA_FILE


def download_benchmark() -> None:
    """Build the balanced 50/20/20 split and download its calibration items."""
    import paint.util.paint_mappings as mappings
    from paint.data.dataset import PaintCalibrationDataset
    from paint.data.dataset_splits import DatasetSplitter

    metadata = download_metadata()
    splits_dir = paths.BENCHMARK_CSV.parent
    splits_dir.mkdir(parents=True, exist_ok=True)
    DatasetSplitter(input_file=metadata, output_dir=splits_dir, remove_unused_data=True).get_dataset_splits(
        split_type=mappings.BALANCED_SPLIT, training_size=TRAIN_SIZE, validation_size=VALIDATION_SIZE,
    )
    if not paths.BENCHMARK_CSV.exists():
        sys.exit(f"expected the split file {paths.BENCHMARK_CSV}; check the split sizes")
    for item_type in (mappings.CALIBRATION_PROPERTIES_KEY, mappings.CALIBRATION_FLUX_IMAGE_KEY):
        root = paths.PAINT_DIR / paths.BENCHMARK_NAME / item_type
        PaintCalibrationDataset.from_benchmark(
            benchmark_file=paths.BENCHMARK_CSV, root_dir=root, item_type=item_type,
            download=not root.exists(),
        )
        log.info(f"{item_type}: {root}")


def download_heliostat_files(collection: str, ids: list[str] | None) -> None:
    """Download the ``properties`` or ``deflectometry`` collection (``ids=None``: every heliostat)."""
    from paint.data import StacClient

    paths.HELIOSTATS_DIR.mkdir(parents=True, exist_ok=True)
    StacClient(output_dir=paths.HELIOSTATS_DIR).get_heliostat_data(heliostats=ids, collections=[collection])


def download_tower() -> None:
    """Fetch the tower measurements (receiver geometry) used to build scenarios."""
    from paint.data import StacClient

    paths.HELIOSTATS_DIR.mkdir(parents=True, exist_ok=True)
    StacClient(output_dir=paths.HELIOSTATS_DIR).get_tower_measurements()


def benchmark_ids() -> list[str]:
    """Return the heliostat ids of the benchmark split file."""
    with open(paths.BENCHMARK_CSV, newline="") as handle:
        return sorted({row["HeliostatId"] for row in csv.DictReader(handle)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("metadata")
    sub.add_parser("benchmark")
    sub.add_parser("properties")
    sub.add_parser("tower")
    defl = sub.add_parser("deflectometry")
    defl.add_argument("--ids", nargs="*", default=[])
    defl.add_argument("--benchmark", action="store_true", help="every heliostat of the split file")
    args = parser.parse_args()

    from paint.util import set_logger_config

    set_logger_config()
    if args.what == "metadata":
        download_metadata()
    elif args.what == "benchmark":
        download_benchmark()
    elif args.what == "properties":
        download_heliostat_files("properties", None)
    elif args.what == "tower":
        download_tower()
    else:
        ids = args.ids or (benchmark_ids() if args.benchmark else [])
        if not ids:
            sys.exit("give --ids or --benchmark")
        download_heliostat_files("deflectometry", ids)


if __name__ == "__main__":
    main()
