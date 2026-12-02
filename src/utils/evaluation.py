import json
import logging
import pathlib
from collections import defaultdict

import pandas as pd

log = logging.getLogger(__name__)


def build_heliostat_data_mapping(
    benchmark_csv: pathlib.Path,
    calibration_properties_dir: pathlib.Path,
    flux_image_dir: pathlib.Path,
    split: str = "train",
    deflectometry_only: bool = False,
    deflectometry_available_json: pathlib.Path | None = None,
) -> list[tuple[str, list[pathlib.Path], list[pathlib.Path]]]:
    """
    Build the heliostat_data_mapping from the benchmark CSV file.

    Parameters
    ----------
    benchmark_csv : pathlib.Path
        Path to the benchmark split CSV file.
    calibration_properties_dir : pathlib.Path
        Base directory containing calibration properties JSON files.
    flux_image_dir : pathlib.Path
        Base directory containing flux image PNG files.
    split : str
        Which split to use: "train", "validation", or "test".
    deflectometry_only : bool
        If True, only include heliostats that have deflectometry data available.
        Requires either a ``DeflectometryAvailable`` column in the CSV or a
        ``deflectometry_available_json`` mapping file. Defaults to False.
    deflectometry_available_json : pathlib.Path or None
        Path to a JSON file mapping heliostat IDs to booleans
        (``{"AA23": true, "AA24": false, ...}``). Used as a fallback when
        ``deflectometry_only=True`` and the CSV lacks a
        ``DeflectometryAvailable`` column.

    Returns
    -------
    list[tuple[str, list[pathlib.Path], list[pathlib.Path]]]
        List of tuples (heliostat_name, calibration_paths, flux_paths).
    """
    df = pd.read_csv(benchmark_csv)
    df_split = df[df["Split"] == split]

    if deflectometry_only:
        deflectometry_col = "DeflectometryAvailable"
        if deflectometry_col in df_split.columns:
            df_split = df_split[df_split[deflectometry_col].astype(bool)]
        elif deflectometry_available_json is not None:
            with open(deflectometry_available_json) as f:
                availability: dict[str, bool] = json.load(f)
            df_split = df_split[df_split["HeliostatId"].map(availability).fillna(False)]
        else:
            raise ValueError(
                f"deflectometry_only=True but column '{deflectometry_col}' not found in "
                f"benchmark CSV and no deflectometry_available_json was provided. "
                f"Available columns: {list(df_split.columns)}"
            )
        log.info(f"Filtered to heliostats with deflectometry data. Remaining samples: {len(df_split)}")

    log.info(f"Building heliostat_data_mapping for split '{split}'")
    log.info(f"Total samples in split: {len(df_split)}")

    heliostat_groups = defaultdict(list)
    for _, row in df_split.iterrows():
        measurement_id = row["Id"]
        heliostat_id = row["HeliostatId"]
        heliostat_groups[heliostat_id].append(measurement_id)

    log.info(f"Number of unique heliostats: {len(heliostat_groups)}")

    heliostat_data_mapping = []
    for heliostat_id, measurement_ids in sorted(heliostat_groups.items()):
        calibration_paths = []
        flux_paths = []

        for mid in measurement_ids:
            cal_path = calibration_properties_dir / split / f"{mid}-calibration-properties.json"
            flux_path = flux_image_dir / split / f"{mid}-flux.png"

            if cal_path.exists() and flux_path.exists():
                calibration_paths.append(cal_path)
                flux_paths.append(flux_path)

        if calibration_paths:
            heliostat_data_mapping.append((heliostat_id, calibration_paths, flux_paths))

    log.info(f"Built mapping for {len(heliostat_data_mapping)} heliostats")

    return heliostat_data_mapping
