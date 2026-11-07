#!/bin/bash
#SBATCH --job-name=fel_tr5_query
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/fel_tr5_query_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/fel_tr5_query_err_%j.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

set -euo pipefail
REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BASELINE="$REPO/outputs/baselines/real_deflectometry_62_stage1_stage2_50x50_20260831"
TEMPLATE="$REPO/scenarios/one_heliostat_scenarios/{heliostat_id}/scenario.h5"
BENCHMARK=benchmark_split-balanced_train-100_validation-50_deflectometry
CACHE=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/datasets/paint/fel_caches/paired_stage1_real62_50x50_r10_sigma1p5_20260901_retry
RUN_NAME=fel_transformer5_query_real62_20260901
OUTPUT_ROOT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"
test -f "$CACHE/metadata.json" || { echo "ERROR: missing cache $CACHE"; exit 1; }
test ! -e "$RUN_DIR" || { echo "ERROR: refusing to overwrite $RUN_DIR"; exit 1; }
mkdir -p "$OUTPUT_ROOT"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" python fine_error_learning/main.py --daic \
  --architecture transformer --real-benchmark "$BENCHMARK" --run-name "$RUN_NAME" --epochs 100 \
  --output-root "$OUTPUT_ROOT" --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE" \
  --paired-cache "$CACHE" --flux-summaries --pixel-loss 0.1 --query-decoder
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" python fine_error_learning/main.py --daic \
  --real-benchmark "$BENCHMARK" --evaluate "$RUN_DIR" --eval-split test \
  --evaluation-label both_metrics --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE" \
  --paired-cache "$CACHE"
