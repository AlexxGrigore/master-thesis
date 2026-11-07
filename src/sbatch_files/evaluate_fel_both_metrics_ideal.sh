#!/bin/bash
#SBATCH --job-name=fel_both_metrics
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_both_metrics_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_both_metrics_err_%j.log
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Evaluation only: add direction-only pointing metrics to the existing ideal
# FEL runs.  Model checkpoints and prior evaluation files are never replaced.
set -euo pipefail

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
IDEAL_ROOT="$REPO/scenarios/fel_ideal_scenarios"
IDEAL_TEMPLATE="$IDEAL_ROOT/{heliostat_id}/scenario_ideal.h5"
DATA_DIR=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/datasets/paint/synthetic/balanced_dataset/dataset
STAGE1_DIR="$REPO/outputs/fine_error_learning/stage1_bisector_ideal_62_20260830"

cd "$REPO/src"
for RUN_NAME in fel_deepsets6_ideal_20260830 fel_transformer6_ideal_20260830; do
    RUN_DIR="$REPO/outputs/fine_error_learning/$RUN_NAME"
    if [ ! -f "$RUN_DIR/fel_model_best.pt" ]; then
        echo "ERROR: missing model checkpoint: $RUN_DIR/fel_model_best.pt"
        exit 1
    fi
    if [ -e "$RUN_DIR/evaluation_test_both_metrics.json" ]; then
        echo "ERROR: refusing to overwrite $RUN_DIR/evaluation_test_both_metrics.json"
        exit 1
    fi
done

for RUN_NAME in fel_deepsets6_ideal_20260830 fel_transformer6_ideal_20260830; do
    echo "=== $RUN_NAME: centroid + direction evaluation ==="
    apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
        python fine_error_learning/main.py --daic \
            --evaluate "$REPO/outputs/fine_error_learning/$RUN_NAME" \
            --eval-split test --evaluation-label both_metrics \
            --checkpoint-dir "$STAGE1_DIR" --data-dir "$DATA_DIR" \
            --scenario-template "$IDEAL_TEMPLATE"
done
