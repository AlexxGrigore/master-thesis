#!/bin/bash
#SBATCH --job-name=fel_tr5_q_gt
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/fel_tr5_q_gt_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/fel_tr5_q_gt_err_%j.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# GT-only encoder-decoder FEL on the real 62-heliostat cohort. The encoder
# receives normalized measured flux plus measurement scalars. Each decoder
# query contains sun direction, motor positions, and target center. New output
# files are written only under staff-umbrella storage.
set -euo pipefail
REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BASELINE="$REPO/outputs/baselines/real_deflectometry_62_stage1_stage2_50x50_20260831"
TEMPLATE="$REPO/scenarios/one_heliostat_scenarios/{heliostat_id}/scenario.h5"
BENCHMARK=benchmark_split-balanced_train-100_validation-50_deflectometry
OUTPUT_ROOT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs
RUN_NAME=fel_transformer5_query_gtonly_real62_20260901
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"

test ! -e "$RUN_DIR" || { echo "ERROR: refusing to overwrite $RUN_DIR"; exit 1; }
mkdir -p "$OUTPUT_ROOT"
cd "$REPO/src"

apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python fine_error_learning/main.py --daic \
  --architecture transformer --query-decoder \
  --real-benchmark "$BENCHMARK" --run-name "$RUN_NAME" --epochs 100 \
  --output-root "$OUTPUT_ROOT" --checkpoint-dir "$BASELINE" \
  --scenario-template "$TEMPLATE"

apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python fine_error_learning/main.py --daic \
  --real-benchmark "$BENCHMARK" --evaluate "$RUN_DIR" --eval-split test \
  --evaluation-label per_query_both_metrics --checkpoint-dir "$BASELINE" \
  --scenario-template "$TEMPLATE"
