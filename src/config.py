"""Central paths for the whole project.

Every script gets its file locations from here, so the same code runs unchanged on a
laptop and on a cluster. Nothing else in ``src/`` hard-codes an absolute path.

Layout
------
``REPO_ROOT``     the checkout (``master-thesis/``), resolved from this file.
``DATA_ROOT``     PAINT data and simulated datasets. ``$THESIS_DATA_ROOT``, default
                  ``REPO_ROOT/datasets``.
``OUTPUT_ROOT``   run outputs. ``$THESIS_OUTPUT_ROOT``, default ``REPO_ROOT/outputs``.
``SCENARIO_ROOT`` scenario HDF5 files. ``$THESIS_SCENARIO_ROOT``, default
                  ``REPO_ROOT/scenarios``.

Point the three variables at a large shared disk when the checkout lives on a small one
(a cluster home directory, say).
"""

from __future__ import annotations

import os
import pathlib

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------

SRC_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent


def _root(variable: str, default: pathlib.Path) -> pathlib.Path:
    value = os.environ.get(variable, "").strip()
    return pathlib.Path(value).expanduser() if value else default


DATA_ROOT = _root("THESIS_DATA_ROOT", REPO_ROOT / "datasets")
OUTPUT_ROOT = _root("THESIS_OUTPUT_ROOT", REPO_ROOT / "outputs")
SCENARIO_ROOT = _root("THESIS_SCENARIO_ROOT", REPO_ROOT / "scenarios")

# ---------------------------------------------------------------------------
# PAINT data
# ---------------------------------------------------------------------------

PAINT_DIR = DATA_ROOT / "paint"
HELIOSTATS_DIR = PAINT_DIR / "heliostats"  # <id>/Properties, <id>/Deflectometry

# The only benchmark the experiments use: 50 train / 20 validation / 20 test per
# heliostat.
BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
BENCHMARK_CSV = PAINT_DIR / "splits" / f"{BENCHMARK_NAME}.csv"
CALIBRATION_DIR = PAINT_DIR / BENCHMARK_NAME / "calibration_properties"
REAL_FLUX_DIR = PAINT_DIR / BENCHMARK_NAME / "flux_image"

# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

# Studied heliostat (measured deflectometry surface) plus its blocker candidates in one
# scenario; used by both calibration modes.
NEIGHBOURHOOD_DIR = SCENARIO_ROOT / "neighbourhoods"
NEIGHBOURHOOD_SCENARIO_TEMPLATE = str(
    NEIGHBOURHOOD_DIR / "{heliostat_id}" / "scenario.h5"
)

# ---------------------------------------------------------------------------
# Heliostat selection
# ---------------------------------------------------------------------------

# Heliostats left out of every experiment, with the reason. Empty on purpose: the
# large-scale runs cover every heliostat with deflectometry that is in the benchmark,
# including AC25 (DLR data faulty), AC33 and AW36 (recorded motors disagree with the
# measured spot). Their results are expected to be poor; keep them and flag them in the
# analysis rather than dropping them here.
EXCLUDED_HELIOSTATS: dict[str, str] = {}

# Field blocking screen (blocking_study/screen_field.py): one <id>.json per heliostat with
# its real blockers and every photo's maximum blocked share.
SCREEN_DIR = OUTPUT_ROOT / "blocking_screen"

# Simulated blocking study (run_simulated.py): datasets under DATA_ROOT, runs under OUTPUT_ROOT.
SIMULATED_DATA_DIR = DATA_ROOT / "simulated"
SIMULATED_OUTPUT_DIR = OUTPUT_ROOT / "simulated"
# Sun windows (data/sun_windows.py): photo -> 30-minute window and simulated true sun width.
# Built once from the PAINT metadata CSV; copy it along with the datasets.
SUN_WINDOWS_FILE = DATA_ROOT / "sun_windows.json"


def output_dir(*parts: str) -> pathlib.Path:
    """Return ``OUTPUT_ROOT/<parts...>`` (not created)."""
    return OUTPUT_ROOT.joinpath(*parts)


def describe() -> str:
    """Return a short multi-line summary of the resolved paths (for logs)."""
    return "\n".join(
        [
            f"repo root   : {REPO_ROOT}",
            f"data root   : {DATA_ROOT}",
            f"output root : {OUTPUT_ROOT}",
            f"benchmark   : {BENCHMARK_NAME}",
        ]
    )
