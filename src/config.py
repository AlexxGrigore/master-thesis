"""Central paths and environment detection for the whole project.

Every script gets its file locations from here, so the same code runs unchanged on
the laptop and on the TU Delft DAIC cluster. Nothing else in ``src/`` should hard-code
an absolute path or look at ``--daic``.

Environment selection
---------------------
1. ``THESIS_ENV=local`` or ``THESIS_ENV=daic`` in the environment forces a choice.
2. Otherwise the cluster is detected by the presence of its bulk-storage mount
   (``/tudelft.net/...``), which exists on DAIC compute and login nodes only.

Layout
------
``REPO_ROOT``   the checkout (``master-thesis/``); resolved from this file, so it is
                the clone directory on both machines.
``DATA_ROOT``   PAINT data. Local: ``REPO_ROOT/datasets``. DAIC: the umbrella share,
                because the home directory is small.
``OUTPUT_ROOT`` run outputs. Local: ``REPO_ROOT/outputs``. DAIC: umbrella share.
Scenarios live under ``REPO_ROOT/scenarios`` on both machines.
"""

from __future__ import annotations

import os
import pathlib

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

DAIC_UMBRELLA = pathlib.Path("/tudelft.net/staff-umbrella/StudentsCVlab/agrigore")


def _detect_env() -> str:
    forced = os.environ.get("THESIS_ENV", "").strip().lower()
    if forced in ("local", "daic"):
        return forced
    return "daic" if DAIC_UMBRELLA.exists() else "local"


ENV: str = _detect_env()
ON_DAIC: bool = ENV == "daic"

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------

SRC_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

DATA_ROOT = DAIC_UMBRELLA / "datasets" if ON_DAIC else REPO_ROOT / "datasets"
OUTPUT_ROOT = DAIC_UMBRELLA / "outputs" if ON_DAIC else REPO_ROOT / "outputs"
SCENARIO_ROOT = REPO_ROOT / "scenarios"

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

# ---------------------------------------------------------------------------
# Dependencies that live next to the repo
# ---------------------------------------------------------------------------

# On the laptop PAINT is an editable sibling clone; in the DAIC image it is installed.
_PAINT_CLONE = REPO_ROOT.parent / "PAINT"
PAINT_LIBRARY_DIR = _PAINT_CLONE if _PAINT_CLONE.exists() else None


# Field blocking screen (blocking_study/screen_field.py): one <id>.json per heliostat with
# its real blockers and every photo's maximum blocked share. Written on DAIC under
# OUTPUT_ROOT; the laptop keeps its copy under new_outputs/.
_SCREEN_DAIC = OUTPUT_ROOT / "blocking_screen"
_SCREEN_LOCAL = REPO_ROOT / "new_outputs" / "blocking_screen_all" / "json"
SCREEN_DIR = _SCREEN_DAIC if (ON_DAIC or not _SCREEN_LOCAL.exists()) else _SCREEN_LOCAL

# Simulated blocking study (run_simulated.py): datasets under DATA_ROOT, runs under OUTPUT_ROOT.
SIMULATED_DATA_DIR = DATA_ROOT / "simulated"
SIMULATED_OUTPUT_DIR = OUTPUT_ROOT / "simulated"
# Sun windows (data/sun_windows.py): photo -> 30-minute window and simulated true sun width.
# Built on the laptop (needs the PAINT metadata CSV), copied to DAIC with the datasets.
SUN_WINDOWS_FILE = DATA_ROOT / "sun_windows.json"


def output_dir(*parts: str) -> pathlib.Path:
    """Return ``OUTPUT_ROOT/<parts...>`` (not created)."""
    return OUTPUT_ROOT.joinpath(*parts)


def describe() -> str:
    """Return a short multi-line summary of the resolved paths (for logs)."""
    return "\n".join(
        [
            f"environment : {ENV}",
            f"repo root   : {REPO_ROOT}",
            f"data root   : {DATA_ROOT}",
            f"output root : {OUTPUT_ROOT}",
            f"benchmark   : {BENCHMARK_NAME}",
        ]
    )
