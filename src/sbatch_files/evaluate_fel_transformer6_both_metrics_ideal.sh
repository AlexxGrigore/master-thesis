#!/bin/bash
#SBATCH --job-name=tr6_both_metrics
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/tr6_both_metrics_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/tr6_both_metrics_err_%j.log
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Evaluation only. Creates a new both-metrics report; never changes the model,
# Stage-1 checkpoints, or prior centroid-only evaluation artifacts.
set -euo pipefail
REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
RUN_NAME=fel_transformer6_ideal_20260830
RUN_DIR="$REPO/outputs/fine_error_learning/$RUN_NAME"
STAGE1_DIR="$REPO/outputs/fine_error_learning/stage1_bisector_ideal_62_20260830"
DATA_DIR=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/datasets/paint/synthetic/balanced_dataset/dataset
TEMPLATE="$REPO/scenarios/fel_ideal_scenarios/{heliostat_id}/scenario_ideal.h5"
test ! -e "$RUN_DIR/evaluation_test_both_metrics.json" || { echo "Refusing overwrite"; exit 1; }
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" python fine_error_learning/main.py --daic \
  --evaluate "$RUN_DIR" --eval-split test --evaluation-label both_metrics \
  --checkpoint-dir "$STAGE1_DIR" --data-dir "$DATA_DIR" --scenario-template "$TEMPLATE"
