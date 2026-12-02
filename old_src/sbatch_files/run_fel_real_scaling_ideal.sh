#!/bin/bash
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_err_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Ideal-surface ablation for the existing nested real-data cohorts.
# The measured PAINT flux images, splits, heliostat IDs, Stage-1 warm starts,
# model settings, and strict evaluation protocol match the deflectometry runs.
# Only the ARTIST scenario surface changes from deflectometry to ideal.
set -euo pipefail

COHORT_SIZE=${COHORT_SIZE:?Set COHORT_SIZE to 125, 250, or 360}
MODEL_MODE=${MODEL_MODE:?Set MODEL_MODE to encoder or query}
case "$COHORT_SIZE" in
    125|250|360) ;;
    *) echo "ERROR: invalid COHORT_SIZE=$COHORT_SIZE"; exit 1 ;;
esac
case "$MODEL_MODE" in
    encoder) QUERY_FLAG="" ;;
    query) QUERY_FLAG="--query-decoder" ;;
    *) echo "ERROR: invalid MODEL_MODE=$MODEL_MODE"; exit 1 ;;
esac

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BENCHMARK=benchmark_split-balanced_train-50_validation-20
COHORT_DIR="$REPO/src/fine_error_learning/scaling_cohorts"
TRAIN_FILE="$COHORT_DIR/train_${COHORT_SIZE}.txt"
HELDOUT_FILE="$COHORT_DIR/heldout_12.txt"
SCENARIO_TEMPLATE="$REPO/scenarios/full_field_one_heliostat_scenarios/ideal/{heliostat_id}/scenario_ideal.h5"
OUTPUT_ROOT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs
STAGE1_DIR="$OUTPUT_ROOT/stage1_full1277_local_ideal_20260726"
RUN_NAME="fel_real_ideal_tr5_${MODEL_MODE}_n${COHORT_SIZE}_sp25_blur2_20260907"
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"

test -f "$SIF"
test -f "$TRAIN_FILE"
test -f "$HELDOUT_FILE"
test ! -e "$RUN_DIR" || {
    echo "ERROR: refusing to overwrite $RUN_DIR"
    exit 1
}
mapfile -t TRAIN_IDS < "$TRAIN_FILE"
mapfile -t HELDOUT_IDS < "$HELDOUT_FILE"
test "${#TRAIN_IDS[@]}" -eq "$COHORT_SIZE"
test "${#HELDOUT_IDS[@]}" -eq 12
for heliostat_id in "${TRAIN_IDS[@]}" "${HELDOUT_IDS[@]}"; do
    test -f "$STAGE1_DIR/$heliostat_id/stage1_checkpoint.pt" || {
        echo "ERROR: missing Stage-1 checkpoint for $heliostat_id"
        exit 1
    }
    scenario_path=${SCENARIO_TEMPLATE/\{heliostat_id\}/$heliostat_id}
    test -f "$scenario_path" || {
        echo "ERROR: missing ideal scenario for $heliostat_id"
        exit 1
    }
done

mkdir -p "$OUTPUT_ROOT"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
    --architecture transformer $QUERY_FLAG \
    --real-benchmark "$BENCHMARK" \
    --run-name "$RUN_NAME" --epochs 100 --output-root "$OUTPUT_ROOT" \
    --checkpoint-dir "$STAGE1_DIR" --scenario-template "$SCENARIO_TEMPLATE" \
    --heliostats "${TRAIN_IDS[@]}"

# Interpolation: known training-cohort heliostats, unseen test sun positions.
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
    --real-benchmark "$BENCHMARK" \
    --evaluate "$RUN_DIR" --eval-context-split train --eval-split test \
    --evaluation-label strict_interpolation_train_context_test_query \
    --checkpoint-dir "$STAGE1_DIR" --scenario-template "$SCENARIO_TEMPLATE" \
    --heliostats "${TRAIN_IDS[@]}"

# Extrapolation: unseen held-out heliostats, train context and test queries.
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
    --real-benchmark "$BENCHMARK" \
    --evaluate "$RUN_DIR" --eval-context-split train --eval-split test \
    --evaluation-label strict_extrapolation_train_context_test_query \
    --checkpoint-dir "$STAGE1_DIR" --scenario-template "$SCENARIO_TEMPLATE" \
    --heliostats "${HELDOUT_IDS[@]}"
