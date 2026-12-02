#!/bin/bash
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_err_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Strict generalization evaluation for an existing real-data scaling model.
# The encoder sees train flux images only. Test measurements contribute query
# metadata and are used as targets only. Existing training artifacts are never
# overwritten; the two evaluations use unique output labels.
set -euo pipefail

COHORT_SIZE=${COHORT_SIZE:?Set COHORT_SIZE to 125, 250, or 360}
MODEL_MODE=${MODEL_MODE:?Set MODEL_MODE to encoder or query}
case "$COHORT_SIZE" in
    125|250|360) ;;
    *) echo "ERROR: invalid COHORT_SIZE=$COHORT_SIZE"; exit 1 ;;
esac
case "$MODEL_MODE" in
    encoder|query) ;;
    *) echo "ERROR: invalid MODEL_MODE=$MODEL_MODE"; exit 1 ;;
esac

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BENCHMARK=benchmark_split-balanced_train-50_validation-20
COHORT_DIR="$REPO/src/fine_error_learning/scaling_cohorts"
TRAIN_FILE="$COHORT_DIR/train_${COHORT_SIZE}.txt"
HELDOUT_FILE="$COHORT_DIR/heldout_12.txt"
SCENARIO_TEMPLATE="$REPO/scenarios/full_field_one_heliostat_scenarios/deflectometry/{heliostat_id}/scenario.h5"
OUTPUT_ROOT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs
STAGE1_DIR="$OUTPUT_ROOT/stage1_full1277_local_ideal_20260726"
RUN_NAME="fel_real_defl_tr5_${MODEL_MODE}_n${COHORT_SIZE}_sp25_blur2_20260903_r1"
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"

test -f "$SIF"
test -f "$RUN_DIR/fel_model_best.pt"
test -f "$TRAIN_FILE"
test -f "$HELDOUT_FILE"
mapfile -t TRAIN_IDS < "$TRAIN_FILE"
mapfile -t HELDOUT_IDS < "$HELDOUT_FILE"
test "${#TRAIN_IDS[@]}" -eq "$COHORT_SIZE"
test "${#HELDOUT_IDS[@]}" -eq 12

cd "$REPO/src"

# Interpolation: known heliostats, unseen test sun positions.
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
    --real-benchmark "$BENCHMARK" \
    --evaluate "$RUN_DIR" --eval-context-split train --eval-split test \
    --evaluation-label strict_interpolation_train_context_test_query \
    --checkpoint-dir "$STAGE1_DIR" --scenario-template "$SCENARIO_TEMPLATE" \
    --heliostats "${TRAIN_IDS[@]}"

# Extrapolation: unseen heliostats, train observations as context, test queries.
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
    --real-benchmark "$BENCHMARK" \
    --evaluate "$RUN_DIR" --eval-context-split train --eval-split test \
    --evaluation-label strict_extrapolation_train_context_test_query \
    --checkpoint-dir "$STAGE1_DIR" --scenario-template "$SCENARIO_TEMPLATE" \
    --heliostats "${HELDOUT_IDS[@]}"
