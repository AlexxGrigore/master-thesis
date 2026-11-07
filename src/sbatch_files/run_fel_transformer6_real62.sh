#!/bin/bash
#SBATCH --job-name=fel_tr6_real62
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_tr6_real62_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_tr6_real62_err_%j.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Shared small Transformer FEL on the same real 62-heliostat cohort as
# run_fel_deepsets6_real62.sh.  Only a fresh output directory is written.
set -euo pipefail
REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BASELINE="$REPO/outputs/baselines/real_deflectometry_62_stage1_stage2_50x50_20260831"
SCENARIOS="$REPO/scenarios/fel_ideal_scenarios"
TEMPLATE="$REPO/scenarios/one_heliostat_scenarios/{heliostat_id}/scenario.h5"
BENCHMARK=benchmark_split-balanced_train-100_validation-50_deflectometry
RUN_NAME=fel_transformer6_real62_20260831
RUN_DIR="$REPO/outputs/fine_error_learning/$RUN_NAME"

test ! -e "$RUN_DIR" || { echo "ERROR: refusing to overwrite $RUN_DIR"; exit 1; }
test "$(find "$BASELINE" -mindepth 2 -maxdepth 2 -name stage1_checkpoint.pt | wc -l)" -eq 62 || { echo "ERROR: missing Stage-1 checkpoints"; exit 1; }
test "$(find "$SCENARIOS" -mindepth 2 -maxdepth 2 -name scenario_ideal.h5 | wc -l)" -eq 62 || { echo "ERROR: invalid cohort"; exit 1; }
mkdir -p "$REPO/logs" "$REPO/outputs/fine_error_learning"
cd "$REPO/src"

apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" python fine_error_learning/main.py --daic \
  --architecture transformer --real-benchmark "$BENCHMARK" --run-name "$RUN_NAME" --epochs 100 \
  --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" python fine_error_learning/main.py --daic \
  --real-benchmark "$BENCHMARK" --evaluate "$RUN_DIR" --eval-split test \
  --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE"
