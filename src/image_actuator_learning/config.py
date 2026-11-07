"""Defaults for the 64-heliostat image-conditioned correction pilot."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = "benchmark_split-balanced_train-50_validation-20"
SEED = 7
TRAIN_HELIOSTATS = 64
TRAIN_SAMPLES = 50
EPOCHS = 30
OBSERVATIONS_PER_HELIOSTAT = 4
VALIDATION_SAMPLES = 20
SURFACE_POINTS = 25
RAYS = 10
ANGLE_BOUND_MRAD = 3.0
LEARNING_RATE = 1e-3
RESIDUAL_WEIGHT = 1e-2
PROJECTION_WEIGHT = 1.0  # Pure cumulative projections, no pixel mixture.
COHORT = Path(__file__).parent / "cohort.json"


def paths(root: Path) -> dict:
    """Return portable experiment paths rooted at the experiment repository."""
    dataset = root / "datasets/paint" / BENCHMARK
    return dict(
        REAL_DATA=True,
        REAL_BENCHMARK_CSV=root / "datasets/paint/splits" / f"{BENCHMARK}.csv",
        REAL_CALIBRATION_DIR=dataset / "calibration_properties",
        REAL_FLUX_DIR=dataset / "flux_image",
        STAGE1_CHECKPOINT_DIR=root
        / "outputs/full_field_1277/stage1_only_ideal_surfaces",
        SCENARIO_PATH_TEMPLATE=str(
            root
            / "scenarios/full_field_one_heliostat_scenarios/ideal/{heliostat_id}/scenario_ideal.h5"
        ),
        WARM_START="stage1",
        SURFACE_POINTS_PER_FACET=SURFACE_POINTS,
        PREDICTED_FLUX_BLUR_SIGMA=2.0,
        PAIRED_IMAGES=False,
    )
