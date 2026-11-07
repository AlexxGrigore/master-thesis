"""
Configuration for the fine_error_learning experiment.

One shared transformer model predicts a 24-D kinematic correction Δθ per
heliostat from a set of calibration measurements (flux images + scalars),
on top of a frozen stage-1 warm start θ_KR. Training is end-to-end through
the ARTIST ray tracer with the stage-2 focal-spot centroid loss.

Quick-start
-----------
    python fine_error_learning/main.py                 # full run (config defaults)
    python fine_error_learning/main.py --smoke-test    # tiny local sanity check
"""

import pathlib

# ============================================================================
# Paths
# ============================================================================

BASE_DIR = pathlib.Path(__file__).resolve().parents[2]  # master-thesis/

# Single-heliostat scenarios (one per heliostat, created by create_scenarios.py).
SCENARIO_PATH_TEMPLATE = str(
    BASE_DIR
    / "scenarios"
    / "one_heliostat_scenarios"
    / "{heliostat_id}"
    / "scenario.h5"
)

# Synthetic calibration data: {train,val,test}/<HID>/<NNNN>/{flux_image.png,
# calibration_properties.json}. Ground truth in perturbations.json next to them.
# This is the balanced_dataset the stage-1 checkpoints below were trained on
# (perturbations.json matches the run's all_perturbations.json exactly).
SYNTHETIC_DATA_DIR = (
    BASE_DIR / "datasets" / "synthetic" / "balanced_dataset" / "dataset"
)

# Real PAINT fixed-split mode.  These values are populated by main.py's
# --real-benchmark option; keeping them explicit prevents a real-data run from
# silently falling back to the synthetic parser.
REAL_DATA = False
REAL_BENCHMARK_CSV: pathlib.Path | None = None
REAL_CALIBRATION_DIR: pathlib.Path | None = None
REAL_FLUX_DIR: pathlib.Path | None = None

# Completed stage-1 run ON THE SYNTHETIC DATASET above:
# <HID>/stage1_checkpoint.pt per heliostat (absolute kinematic tensors:
# translation [1,9], rotation [1,4], act_angle [1,2,2], act_offset [1,7,2],
# base_pos [1,3]). Generated with:
#   cd src && python one_heliostat_demo/run_all.py --data-mode synthetic \
#       --skip-dataset-gen --skip-stage2 --no-plots \
#       --output-dir ../outputs/fine_error_learning/all63_stage1_synth
# NOTE: outputs/new_mapping_function/all63_stage1 was a REAL-data run
# (pre-training direction error ~153 mrad) — its checkpoints leave many
# heliostats off-target on synthetic data and are NOT a valid warm start here.
STAGE1_CHECKPOINT_DIR = (
    BASE_DIR / "outputs" / "fine_error_learning" / "all63_stage1_synth"
)

OUTPUT_ROOT = BASE_DIR / "outputs" / "fine_error_learning"

# ============================================================================
# Held-out generalization test set (built by prepare_heldout.py)
# ============================================================================
# 12 heliostats with deflectometry that are NOT in the 63-heliostat benchmark,
# spread 25-273 m from the tower, with fresh perturbations (seed 4242 vs 42).
# Evaluate a trained run on them with:
#   python fine_error_learning/main.py --evaluate <run_dir> --eval-split test \
#       --heliostats $HELDOUT_IDS \
#       --checkpoint-dir outputs/fine_error_learning/heldout_stage1_synth \
#       --data-dir datasets/synthetic/heldout_dataset/dataset \
#       --scenario-template 'scenarios/heldout_heliostat_scenarios/{heliostat_id}/scenario.h5'
# Keep in sync with prepare_heldout.py.
HELDOUT_IDS = [
    "AA36",
    "AA29",
    "AF32",
    "AG29",
    "AJ46",
    "AP32",
    "AW39",
    "AZ33",
    "BB28",
    "BE40",
    "BA70",
    "BH65",
]
HELDOUT_SCENARIO_TEMPLATE = str(
    BASE_DIR
    / "scenarios"
    / "heldout_heliostat_scenarios"
    / "{heliostat_id}"
    / "scenario.h5"
)
HELDOUT_DATA_DIR = BASE_DIR / "datasets" / "synthetic" / "heldout_dataset" / "dataset"
HELDOUT_CHECKPOINT_DIR = OUTPUT_ROOT / "heldout_stage1_synth"

# ============================================================================
# Data
# ============================================================================

# Heliostats to train on. None → discover all from STAGE1_CHECKPOINT_DIR.
HELIOSTAT_IDS = None

# Tokens per heliostat sample: the measurement set is subsampled (train, random
# per epoch) or padded (zeros + boolean mask) to this length.
K_TOKENS = 50

# Cap on measurements per heliostat per split (None = all; used by --smoke-test).
MAX_MEASUREMENTS = None

# ============================================================================
# Model
# ============================================================================

# `deepsets6` is the intentionally small first FEL: flux moments + scalar
# token MLP, mean pooling, then a static 6-DoF orientation residual. It avoids
# asking a transformer to identify all 24 partly-unobservable parameters from
# only 62 heliostats.
ARCHITECTURE = "deepsets6"
# Restrict residual learning to the exactly six pointing DoFs used by the
# current Stage-1 bisector setup.  Keeping this shared between DeepSets and
# Transformer runs makes their comparison an encoder ablation, not a change in
# the inverse problem.
# tau2_e (index 2) is structurally confounded with actuator angle 0 in the
# rigid-body chain, so retain only the five identifiable pointing parameters.
ACTIVE_OUTPUT_INDICES = (0, 1, 3, 13, 14)
D_MODEL = 64  # token / pooled hidden dimension
N_HEADS = 4
N_LAYERS = 2
D_FF = 128
DROPOUT = 0.1
D_IMG = 64  # transformer-only CNN image-feature dimension
USE_FLUX = True  # `deepsets6`: use six simple flux moments per token
USE_FLUX_SUMMARIES = False
PAIRED_IMAGES = False
PAIRED_CACHE_DIR: pathlib.Path | None = None
BOUNDED_HEAD = False  # False → unbounded zero-init head (default);
# True → tanh × RESIDUAL_BOUNDS fallback (old scheme)
OUTPUT_GAIN = 0.01  # unbounded head: Δθ = raw × OUTPUT_GAIN × PARAMETER_SCALE
# (tames Adam's first-step jump to ~1e-4 × scale)

# ============================================================================
# Warm start
# ============================================================================

# "stage1" — load STAGE1_CHECKPOINT_DIR/<HID>/stage1_checkpoint.pt (default).
# "nominal" — keep the scenario's nominal kinematics (θ_KR = nominal; useful
#             sanity baseline that is guaranteed on-target on synthetic data).
WARM_START = "stage1"

SURFACE_POINTS_PER_FACET = 25  # 25×25 = 625 pts/facet

# Sparse predicted ray-traced flux preprocessing. The measured GT image is
# peak-normalized once in data.build_model_tokens. Predicted images follow the
# agreed sequence: peak normalize → light Gaussian blur → peak normalize.
# The calibrated optimum for 25×25 surface points is σ=2 image pixels.
PREDICTED_FLUX_BLUR_SIGMA = 2.0

# On-target-fraction diagnostic at warm-start time: ray-trace this many
# measurements per heliostat under θ_KR and log the fraction whose predicted
# centroid is finite and lands within the target bitmap extent.
ON_TARGET_MAX_MEASUREMENTS = 20
ON_TARGET_RAYS = 10

# ============================================================================
# Ray tracing
# ============================================================================

TRAIN_RAYS = 10  # rays per surface point during training
EVAL_RAYS = 10  # same Monte-Carlo budget as training for FEL comparisons
VAL_RAYS = 10  # rays per surface point during validation

# ============================================================================
# Training schedule
# ============================================================================

EPOCHS = 100
HELI_BATCH_SIZE = 8  # heliostats per optimizer step
MINI_BATCH_SIZE = 25  # measurements per ray-traced mini-batch within a heliostat

BASE_LR = 1e-3
WEIGHT_DECAY = 1e-5
PLATEAU_FACTOR = 0.5  # ReduceLROnPlateau on the val centroid error [mrad]
PLATEAU_PATIENCE = 10
GRAD_CLIP = 1.0

RESIDUAL_L2_WEIGHT = 1e-2  # penalty on the active correction in mrad²
LOSS_REDUCTION = (
    "huber"  # robust_reduce_squared mode: "l2" | "huber" | "soft_l1" | "trimmed"
)
HUBER_DELTA_MRAD = 3.0  # only for "huber"/"soft_l1" (converted with hel distance)
DIRECTION_LOSS_WEIGHT = 0.25

# Experiment A — auxiliary pixelwise flux-distribution loss.
# 0 disables. When > 0, the pixel-loss weight lambda is auto-calibrated on the
# first training mini-batch so that lambda * L_pixel ≈ PIXEL_LOSS_RATIO * L_centroid
# (the two terms have unrelated units/scales; this keeps the auxiliary term a
# fixed fraction of the centroid objective at the warm start).
PIXEL_LOSS_RATIO = 0.0
PIXEL_LOSS_DOWNSIZE = 32  # avg-pool both images to 32×32 before the MSE

# Primary FEL data term. ``pointing`` is the established centroid objective.
# The image modes replace only that centroid component; the direction anchor
# and residual regularizer remain unchanged. Their scale is calibrated on the
# first live ray-traced mini-batch to match the displaced centroid term.
IMAGE_LOSS = "pointing"  # "pointing" | "projection" | "contour"

# Multi-scale full-image projection objective.
PROJECTION_SCALES = (16, 32, 64)
PROJECTION_SCALE_WEIGHTS = (0.5, 0.3, 0.2)
PROJECTION_CDF_WEIGHT = 0.7
PROJECTION_CDF_DELTA = 0.02
PROJECTION_PIXEL_DELTA = 0.02

# Wortberg upper-contour objective. The predicted flux has already undergone
# the standard 25x25 normalize -> sigma=2 blur -> normalize preprocessing.
# This extractor's denoising is part of the contour representation and is
# applied symmetrically to measured and predicted images.
CONTOUR_TAU = 0.58
CONTOUR_ETA = 70.0
CONTOUR_SMOOTHING_ROUNDS = 2
CONTOUR_GAUSS_SIGMA = 3.0
CONTOUR_GAUSS_KSIZE = 13
CONTOUR_BAND_SIGMA = 0.0
CONTOUR_BETA = 1e-4
CONTOUR_GAMMA = 0.3
CONTOUR_COARSE_SCALE = 1.0
CONTOUR_GRAVITY_SCALE = 1.0
CONTOUR_DICE_MODE = "squared"

# Experiment B — query-conditioned decoder.
# False: one static Δθ per heliostat (mean pooling + head). True: a query token
# built from a measurement's sun direction cross-attends to the encoder memory
# → per-measurement Δθ(query). The CNN and encoder run once for all sampled
# queries; ARTIST still ray-traces each one separately because every query has
# its own kinematic correction.
QUERY_DECODER = False
QUERIES_PER_STEP = 8
VAL_QUERY_MEASUREMENTS = 4  # fixed val subset for the per-epoch val metric
QUERY_RESIDUAL_BOUND_MRAD = 3.0

RANDOM_SEED = 7
