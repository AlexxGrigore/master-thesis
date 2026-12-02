#!/bin/bash
#SBATCH --job-name=aa23_real_s1s2_50
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/aa23_real_s1s2_50_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/aa23_real_s1s2_50_err_%j.log
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Fresh, AA23-only real-data baseline.  Results are a new output directory;
# the existing AA23 baseline remains untouched.  run_all writes centroid and
# direction metrics for pre-training, Stage 1, and Stage 2.
set -euo pipefail
REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
OUT="$REPO/outputs/baselines/aa23_real_deflectometry_50x50_20260831"
SCENARIO="$REPO/scenarios/one_heliostat_scenarios/AA23/scenario.h5"
BENCHMARK=benchmark_split-balanced_train-100_validation-50_deflectometry

test -f "$SIF"
test -f "$SCENARIO"
test ! -e "$OUT" || { echo "ERROR: refusing to overwrite $OUT"; exit 1; }
mkdir -p "$REPO/logs" "$REPO/outputs/baselines"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python one_heliostat_demo/run_all.py --daic --heliostat-ids AA23 \
    --data-mode real --benchmark "$BENCHMARK" --use-fixed-split \
    --scenario-template "$REPO/scenarios/one_heliostat_scenarios/{heliostat_id}/scenario.h5" \
    --stage1-epochs 100 --stage2-epochs 100 --surface-points 50 \
    --stage1-reduction soft_l1 --huber-delta 1.5 \
    --stage2-loss focal_spot --stage2-param-set all \
    --stage2-reduction soft_l1 --stage2-huber-delta-mrad 3.0 \
    --output-dir "$OUT"

test -f "$OUT/AA23/results.json" || { echo "ERROR: results missing"; exit 1; }
