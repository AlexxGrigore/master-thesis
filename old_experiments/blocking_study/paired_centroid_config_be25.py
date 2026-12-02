"""Fixed settings for the paired 50-image centroid blocking experiment (BE25)."""

HELIOSTAT = "BE25"
BENCHMARK = "benchmark_split-balanced_train-50_validation-20"
SPLIT_COUNTS = {"train": 50, "val": 20, "test": 20}
BLOCKERS = ("BB26", "BC25", "BC26", "BC27", "BD25", "BD26", "BE26")
BLOCKER_TARGET = "receiver"
SURFACE_POINTS = 25
RAYS = 10
EVALUATION_RAYS = 50
STAGE1_EPOCHS = 500
STAGE2_EPOCHS = 200
LEARNING_RATE = 1e-4
PERTURBATION_SEED = 42
RAY_SEED = 7
BOUNDS = {
    "rotation_rad": 0.005,
    "actuator_angle_rad": 0.005,
    "actuator_stroke_m": 0.0,
    "actuator_offset_m": 0.005,
    "translation_m": 0.05,
    "base_position_m": 0.05,
}
