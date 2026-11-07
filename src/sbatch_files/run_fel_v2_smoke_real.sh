#!/bin/bash
#SBATCH --job-name=fel_v2_smoke
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_v2_smoke_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/fel_v2_smoke_err_%j.log
#SBATCH --time=00:15:00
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
CACHE="$REPO/outputs/fine_error_learning/paired_stage1_real_smoke_20260901"
STATIC=fel_v2_paired_static_smoke_20260901
QUERY=fel_v2_paired_query_smoke_20260901

test ! -e "$CACHE" || { echo "ERROR: refusing to overwrite $CACHE"; exit 1; }
test ! -e "$REPO/outputs/fine_error_learning/$STATIC" || exit 1
test ! -e "$REPO/outputs/fine_error_learning/$QUERY" || exit 1
mkdir -p "$REPO/logs" "$REPO/outputs/fine_error_learning"
cd "$REPO/src"

apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python fine_error_learning/build_paired_flux_cache.py \
  --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE" \
  --benchmark-csv "$PAINT/splits/$BENCHMARK.csv" \
  --calibration-dir "$PAINT/$BENCHMARK/calibration_properties" \
  --flux-dir "$PAINT/$BENCHMARK/flux_image" --output-dir "$CACHE" \
  --heliostats AB43 AB33 --surface-points 10 --rays 4 --batch-size 8 --blur-sigma 1.5

apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python fine_error_learning/main.py --daic --smoke-test --epochs 1 \
  --architecture transformer --real-benchmark "$BENCHMARK" --run-name "$STATIC" \
  --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE" \
  --paired-cache "$CACHE" --flux-summaries --pixel-loss 0.1

apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python fine_error_learning/main.py --daic --smoke-test --epochs 1 \
  --architecture transformer --real-benchmark "$BENCHMARK" --run-name "$QUERY" \
  --checkpoint-dir "$BASELINE" --scenario-template "$TEMPLATE" \
  --paired-cache "$CACHE" --flux-summaries --pixel-loss 0.1 --query-decoder
