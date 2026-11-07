#!/bin/bash
#SBATCH --job-name=real372_s2_sp25
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_err_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Conventional per-heliostat Stage-2 baseline for the exact 360+12 FEL split.
# The time limit is supplied at submission. Existing Stage-1 checkpoints are
# loaded, and all results are written under a new, immutable output root.
set -euo pipefail

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BENCHMARK=benchmark_split-balanced_train-50_validation-20
COHORT_DIR="$REPO/src/fine_error_learning/scaling_cohorts"
TRAIN_FILE="$COHORT_DIR/train_360.txt"
HELDOUT_FILE="$COHORT_DIR/heldout_12.txt"
SCENARIO_TEMPLATE="$REPO/scenarios/full_field_one_heliostat_scenarios/deflectometry/{heliostat_id}/scenario.h5"
STAGE1_DIR=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs/stage1_full1277_local_ideal_20260726
OUT="$REPO/outputs/baselines/real_deflectometry_372_stage2_sp25_blur2_20260907"

test -f "$SIF"
test -f "$TRAIN_FILE"
test -f "$HELDOUT_FILE"
test ! -e "$OUT" || {
    echo "ERROR: refusing to overwrite $OUT"
    exit 1
}
mapfile -t IDS < <(sort -u "$TRAIN_FILE" "$HELDOUT_FILE")
test "${#IDS[@]}" -eq 372
for heliostat_id in "${IDS[@]}"; do
    test -f "$STAGE1_DIR/$heliostat_id/stage1_checkpoint.pt" || {
        echo "ERROR: missing Stage-1 checkpoint for $heliostat_id"
        exit 1
    }
    scenario_path=${SCENARIO_TEMPLATE/\{heliostat_id\}/$heliostat_id}
    test -f "$scenario_path" || {
        echo "ERROR: missing deflectometry scenario for $heliostat_id"
        exit 1
    }
done

mkdir -p "$REPO/outputs/baselines"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python one_heliostat_demo/run_all.py --daic \
    --heliostat-ids "${IDS[@]}" \
    --data-mode real --benchmark "$BENCHMARK" --use-fixed-split \
    --scenario-template "$SCENARIO_TEMPLATE" \
    --stage1-checkpoint-dir "$STAGE1_DIR" \
    --stage2-epochs 100 --surface-points 25 --evaluation-rays 10 \
    --predicted-flux-blur-sigma 2.0 \
    --stage2-loss focal_spot --stage2-param-set all \
    --stage2-reduction soft_l1 --stage2-huber-delta-mrad 3.0 \
    --no-plots --output-dir "$OUT"

test "$(find "$OUT" -mindepth 2 -maxdepth 2 -name results.json | wc -l)" -eq 372 || {
    echo "ERROR: expected results for all 372 heliostats"
    exit 1
}
