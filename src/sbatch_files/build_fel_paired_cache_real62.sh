#!/bin/bash
#SBATCH --job-name=fel_pair_cache
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/fel_pair_cache_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/fel_pair_cache_err_%j.log
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

set -euo pipefail
REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
PAINT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/datasets/paint
BENCHMARK=benchmark_split-balanced_train-100_validation-50_deflectometry
BASELINE="$REPO/outputs/baselines/real_deflectometry_62_stage1_stage2_50x50_20260831"
TEMPLATE="$REPO/scenarios/one_heliostat_scenarios/{heliostat_id}/scenario.h5"
CACHE="$PAINT/fel_caches/paired_stage1_real62_50x50_r10_sigma1p5_20260901_retry"

test ! -e "$CACHE" || { echo "ERROR: refusing to overwrite $CACHE"; exit 1; }
mkdir -p "$PAINT/fel_caches"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python fine_error_learning/build_paired_flux_cache.py \
  --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE" \
  --benchmark-csv "$PAINT/splits/$BENCHMARK.csv" \
  --calibration-dir "$PAINT/$BENCHMARK/calibration_properties" \
  --flux-dir "$PAINT/$BENCHMARK/flux_image" --output-dir "$CACHE" \
  --surface-points 50 --rays 10 --batch-size 25 --blur-sigma 1.5
