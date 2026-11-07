#!/bin/bash
#SBATCH --job-name=fel_deepsets6_ideal
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_deepsets6_ideal_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_deepsets6_ideal_err_%j.log
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Minimal shared FEL on the existing synthetic balanced dataset:
#   - DeepSets token MLP over flux moments + scalar calibration data
#   - one static residual per heliostat
#   - only the six Stage-1 orientation parameters can move
# All paths below are new; this job refuses to overwrite any prior result.

set -euo pipefail

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
IDEAL_ROOT="$REPO/scenarios/fel_ideal_scenarios"
IDEAL_TEMPLATE="$IDEAL_ROOT/{heliostat_id}/scenario_ideal.h5"
DATA_DIR=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/datasets/paint/synthetic/balanced_dataset/dataset
STAGE1_DIR="$REPO/outputs/fine_error_learning/stage1_bisector_ideal_62_20260830"
RUN_NAME=fel_deepsets6_ideal_20260830
RUN_DIR="$REPO/outputs/fine_error_learning/$RUN_NAME"

mkdir -p "$REPO/logs" "$REPO/outputs/fine_error_learning"
cd "$REPO/src"

if [ "$(find "$IDEAL_ROOT" -mindepth 2 -maxdepth 2 -name scenario_ideal.h5 | wc -l)" -ne 62 ]; then
    echo "ERROR: expected exactly 62 staged ideal scenarios under $IDEAL_ROOT"
    exit 1
fi
mapfile -t HELIOSTAT_IDS < <(
    find "$IDEAL_ROOT" -mindepth 2 -maxdepth 2 -name scenario_ideal.h5 \
        -exec dirname {} \; | xargs -n1 basename | sort
)
if [ "${#HELIOSTAT_IDS[@]}" -ne 62 ]; then
    echo "ERROR: failed to derive 62 heliostat IDs from staged ideal scenarios"
    exit 1
fi
if [ ! -f "$DATA_DIR/perturbations.json" ]; then
    echo "ERROR: synthetic balanced dataset/perturbations.json is missing"
    exit 1
fi
if [ -e "$STAGE1_DIR" ] || [ -e "$RUN_DIR" ]; then
    echo "ERROR: refusing to overwrite existing Stage-1 or FEL outputs"
    exit 1
fi

echo "=== Stage 1 warm starts: current bisector setup, ideal scenarios ==="
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python one_heliostat_demo/run_all.py --daic \
        --heliostat-ids "${HELIOSTAT_IDS[@]}" \
        --data-mode synthetic --skip-dataset-gen --skip-stage2 --no-plots \
        --scenario-template "$IDEAL_TEMPLATE" \
        --stage1-epochs 100 --surface-points 25 \
        --stage1-reduction soft_l1 --huber-delta 1.5 \
        --output-dir "$STAGE1_DIR"

if [ "$(find "$STAGE1_DIR" -mindepth 2 -maxdepth 2 -name stage1_checkpoint.pt | wc -l)" -ne 62 ]; then
    echo "ERROR: Stage-1 warm-start generation did not produce 62 checkpoints"
    exit 1
fi

echo "=== Minimal DeepSets6 FEL: 100 epochs, 25x25, 10 rays ==="
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
        --run-name "$RUN_NAME" --epochs 100 \
        --checkpoint-dir "$STAGE1_DIR" \
        --data-dir "$DATA_DIR" \
        --scenario-template "$IDEAL_TEMPLATE"

echo "=== Test evaluation: 50 rays, ideal 62-heliostat scenarios ==="
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
        --evaluate "$RUN_DIR" --eval-split test \
        --checkpoint-dir "$STAGE1_DIR" \
        --data-dir "$DATA_DIR" \
        --scenario-template "$IDEAL_TEMPLATE"
