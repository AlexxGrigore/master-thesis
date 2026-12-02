"""Default hyperparameters of the calibration (``calibration/train.py``).

The entry points (``run_calibration.py``, ``run_real.py``, ``run_simulated.py``) copy
these values into a config object and override what a given experiment needs, for
example the number of epochs and the data mode.
"""

import config as _paths

# ============================================================================
# Paths
# ============================================================================

SCENARIO_PATH_TEMPLATE = _paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE  # {heliostat_id} filled at run time
SYNTHETIC_DATASET_DIR = _paths.DATA_ROOT / "paint" / "synthetic" / "balanced_dataset" / "dataset"

BENCHMARK_NAME = _paths.BENCHMARK_NAME
PAINT_DIR = _paths.PAINT_DIR
BENCHMARK_CSV = _paths.BENCHMARK_CSV
CALIBRATION_DIR = _paths.CALIBRATION_DIR
REAL_FLUX_DIR = _paths.REAL_FLUX_DIR

# ============================================================================
# Data
# ============================================================================

# "real": PAINT calibration images; "synthetic": a simulated dataset (known truth)
DATA_MODE = "synthetic"
CENTROID_METHOD = "UTIS"  # centroid extraction of the PAINT parser (real data)
TARGET_FILTER = None  # keep only samples aimed at this target name (None: all)
# The PAINT split assigns VALIDATION_INDEX as the final evaluation set: True makes
# it the test set and uses TEST_INDEX for scheduling and early stopping.
SWAP_VAL_TEST = True
MIN_ACTIVE_PIXEL_PERCENT = 2.0  # drop photos whose spot covers fewer pixels (percent)

# ============================================================================
# Ray tracing
# ============================================================================

SURFACE_POINTS_PER_FACET = 25  # per facet side
TRAIN_RAYS = 10  # rays per surface point during Stage 2
DISPLAY_RAYS = 50  # rays per surface point for the evaluations
# Peak-normalise, then blur the predicted flux before every image loss (0: no blur).
PREDICTED_FLUX_BLUR_SIGMA = 0.0

# ============================================================================
# Schedule
# ============================================================================

STAGE1_EPOCHS = 100
STAGE2_EPOCHS = 100
MINI_BATCH_SIZE = 25  # Stage 2 samples per mini-batch (forced to 1 with blocking)
BASE_LR = 1e-4

# ReduceLROnPlateau on the validation loss
STAGE1_PLATEAU_FACTOR = 0.5
STAGE1_PLATEAU_PATIENCE = 8
STAGE1_PLATEAU_THRESHOLD = 1e-3
STAGE2_PLATEAU_FACTOR = 0.5
STAGE2_PLATEAU_PATIENCE = 10
STAGE2_PLATEAU_THRESHOLD = 1e-4

# ============================================================================
# Stage 1: forward-aim loss
# ============================================================================

STAGE1_LOSS = "forward_aim"
# How the per-sample residuals are aggregated: "l2" (mean of squares), "huber" or
# "soft_l1" (capped influence of a few bad calibration samples).
STAGE1_REDUCTION = "soft_l1"
STAGE1_HUBER_DELTA = 1.5  # mrad
# Best-epoch selection: mean alignment error ("mrad") or the objective itself.
STAGE1_SELECT_ON = "mrad"

# Geometric initialisation (calibration/geometric_init.py): Kabsch fit of the mount
# misorientation, then a short fit of the tilts and the two home angles.
GEOMETRIC_INIT = True
GEOMETRIC_INIT_EPOCHS = 200
GEOMETRIC_INIT_LR = 3e-3
# Stage 1 refines the orientation parameters and the stroke only (translation, base
# position, offset and pivot stay fixed); Stage 2 opens the rest.
GEOMETRIC_INIT_ORIENTATION_ONLY = True
S1_ORIENTATION_LR = 1e-3

# ============================================================================
# Stage 2: ray-traced loss
# ============================================================================

# "focal_spot" (centroid), "projection" or "contour" (upper contour)
STAGE2_LOSS = "focal_spot"
# Which parameters Stage 2 may move: "all", or "orientation_only" (the Stage 1 set).
STAGE2_PARAM_SET = "all"

# Centroid loss: robust reduction of the squared miss distance; the Huber delta is in
# mrad and converted to metres with each heliostat's distance to the target.
STAGE2_REDUCTION = "soft_l1"
STAGE2_HUBER_DELTA_MRAD = 3.0
STAGE2_TRIM_FRACTION = 0.25

# Upper-contour loss (Wortberg 2025): soft-threshold contour extraction, then a weighted
# sum of coarse (distance field), fine (Dice) and gravity (centre of mass) terms.
CONTOUR_TAU = 0.58  # soft-threshold centre on [0, 1] flux
CONTOUR_ETA = 70.0  # sigmoid sharpness
CONTOUR_SMOOTHING_ROUNDS = 2  # bilinear up/down denoising passes
CONTOUR_GAUSS_SIGMA = 3.0
CONTOUR_GAUSS_KSIZE = 13
CONTOUR_BETA = 1e-4  # weight of the coarse term
CONTOUR_GAMMA = 0.3  # weight of the gravity term (metres)
CONTOUR_COARSE_SCALE = 1.0
CONTOUR_GRAVITY_SCALE = 1.0
CONTOUR_BAND_SIGMA = 0.0
# Guardrail: while the validation centroid error exceeds max(MIN_MRAD, FACTOR x its
# post-Stage-1 value), train on the forward-aim loss until it recovers.
CONTOUR_GUARDRAIL_FACTOR = 3.0
CONTOUR_GUARDRAIL_MIN_MRAD = 2.0
CONTOUR_EMPTY_FLUX_EPS = 1e-6  # predicted flux below this sum counts as empty (all losses)
CONTOUR_REDUCTION = "l2"
CONTOUR_REDUCTION_DELTA_STD = 1.5

# Projection loss: cumulative projections at several scales plus a weak forward-aim anchor
PROJECTION_SCALES = (16, 32, 64)
PROJECTION_SCALE_WEIGHTS = (0.5, 0.3, 0.2)
PROJECTION_CDF_WEIGHT = 1.0  # 1.0: projections only, no pixel pyramid
PROJECTION_CDF_DELTA = 0.02
PROJECTION_PIXEL_DELTA = 0.02
PROJECTION_FORWARD_AIM_WEIGHT = 0.1
PROJECTION_REDUCTION = "l2"
PROJECTION_REDUCTION_DELTA_STD = 1.5

# ============================================================================
# Parameters that are calibrated
# ============================================================================

OPTIMIZE_ACTUATOR_OFFSET = True  # c_i
OPTIMIZE_ACTUATOR_STROKE = True  # b_i
OPTIMIZE_PIVOT_RADIUS = True  # r_i
ACTUATOR_STROKE_LR_MULT = 20.0  # b_i must travel millimetres, so it gets a larger step

# Bounds around the loaded initial values (the clamp is centred on them, not on zero)
_BOUND_TRANSLATION_TRAIN_M = 0.05
_BOUND_ROTATION_TRAIN_RAD = 0.5
_BOUND_ACTUATOR_ANGLE_TRAIN_RAD = 0.5
_BOUND_ACTUATOR_STROKE_TRAIN_M = 0.05
_BOUND_ACTUATOR_OFFSET_TRAIN_M = 0.02
_BOUND_PIVOT_RADIUS_TRAIN_M = 0.02
_BOUND_BASE_POSITION_TRAIN_M = 0.05

# Bounds of the random perturbations of simulated data (Wortberg 2025, Table 5.3);
# the training code falls back to them when a TRAIN bound is absent.
_BOUND_TRANSLATION_M = 0.05
_BOUND_ROTATION_RAD = 0.005
_BOUND_ACTUATOR_ANGLE_RAD = 0.005
_BOUND_ACTUATOR_OFFSET_M = 0.005
_BOUND_BASE_POSITION_M = 0.05
