#!/bin/bash
#SBATCH --job-name=fel_transformer6_ideal
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_transformer6_ideal_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_transformer6_ideal_err_%j.log
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Encoder-only ablation of fel_deepsets6_ideal_20260830.  Reuses its immutable
# 62-heliostat Stage-1 warm starts; only the set encoder changes to a small
# 2-layer Transformer.  The output remains the same six Stage-1 orientation
# parameters, and all newly-created outputs are guarded against overwrite.

set -euo pipefail

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
IDEAL_ROOT="$REPO/scenarios/fel_ideal_scenarios"
IDEAL_TEMPLATE="$IDEAL_ROOT/{heliostat_id}/scenario_ideal.h5"
DATA_DIR=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/datasets/paint/synthetic/balanced_dataset/dataset
STAGE1_DIR="$REPO/outputs/fine_error_learning/stage1_bisector_ideal_62_20260830"
RUN_NAME=fel_transformer6_ideal_20260830
RUN_DIR="$REPO/outputs/fine_error_learning/$RUN_NAME"

mkdir -p "$REPO/logs" "$REPO/outputs/fine_error_learning"
cd "$REPO/src"

if [ "$(find "$IDEAL_ROOT" -mindepth 2 -maxdepth 2 -name scenario_ideal.h5 | wc -l)" -ne 62 ]; then
    echo "ERROR: expected exactly 62 staged ideal scenarios under $IDEAL_ROOT"
    exit 1
fi
if [ "$(find "$STAGE1_DIR" -mindepth 2 -maxdepth 2 -name stage1_checkpoint.pt | wc -l)" -ne 62 ]; then
    echo "ERROR: expected 62 existing Stage-1 warm starts in $STAGE1_DIR"
    exit 1
fi
if [ -e "$RUN_DIR" ]; then
    echo "ERROR: refusing to overwrite an existing FEL output directory: $RUN_DIR"
    exit 1
fi

echo "=== Transformer6 FEL: 2 layers, 64-D, same six outputs as DeepSets6 ==="
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
        --architecture transformer --run-name "$RUN_NAME" --epochs 100 \
        --checkpoint-dir "$STAGE1_DIR" \
        --data-dir "$DATA_DIR" \
        --scenario-template "$IDEAL_TEMPLATE"

echo "=== Test evaluation: 50 rays, same ideal 62-heliostat scenarios ==="
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
        --evaluate "$RUN_DIR" --eval-split test \
        --checkpoint-dir "$STAGE1_DIR" \
        --data-dir "$DATA_DIR" \
        --scenario-template "$IDEAL_TEMPLATE"
