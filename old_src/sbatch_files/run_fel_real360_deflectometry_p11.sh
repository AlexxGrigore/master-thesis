#!/bin/bash
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_err_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Eleven-static-parameter FEL ablation on the 360-heliostat real-data cohort.
# Submit with MODEL_MODE=encoder|query and LOSS_MODE=pointing|projection|contour.
# The query variant adds two per-measurement corrections to the actuator angles
# (indices 13 and 14).
#
# Static outputs:
#   0,1,3   identifiable joint tilts
#   13,14   actuator initial angles
#   15,16   actuator initial stroke lengths
#   17,18   actuator offsets
#   19,20   actuator pivot radii
set -euo pipefail

MODEL_MODE=${MODEL_MODE:?Set MODEL_MODE to encoder or query}
LOSS_MODE=${LOSS_MODE:?Set LOSS_MODE to pointing, projection, or contour}
case "$MODEL_MODE" in
    encoder) QUERY_FLAG="" ;;
    query) QUERY_FLAG="--query-decoder" ;;
    *) echo "ERROR: invalid MODEL_MODE=$MODEL_MODE"; exit 1 ;;
esac
case "$LOSS_MODE" in
    pointing|projection|contour) ;;
    *) echo "ERROR: invalid LOSS_MODE=$LOSS_MODE"; exit 1 ;;
esac

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BENCHMARK=benchmark_split-balanced_train-50_validation-20
COHORT_DIR="$REPO/src/fine_error_learning/scaling_cohorts"
TRAIN_FILE="$COHORT_DIR/train_360.txt"
HELDOUT_FILE="$COHORT_DIR/heldout_12.txt"
SCENARIO_TEMPLATE="$REPO/scenarios/full_field_one_heliostat_scenarios/deflectometry/{heliostat_id}/scenario.h5"
OUTPUT_ROOT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs
STAGE1_DIR="$OUTPUT_ROOT/stage1_full1277_local_ideal_20260726"
RUN_NAME="fel_real_defl_transformer_${MODEL_MODE}_${LOSS_MODE}_n360_p11_sp25_blur2_20260909"
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"
ACTIVE_INDICES=(0 1 3 13 14 15 16 17 18 19 20)

test -f "$SIF"
test -f "$TRAIN_FILE"
test -f "$HELDOUT_FILE"
test ! -e "$RUN_DIR" || {
    echo "ERROR: refusing to overwrite $RUN_DIR"
    exit 1
}
mapfile -t TRAIN_IDS < "$TRAIN_FILE"
mapfile -t HELDOUT_IDS < "$HELDOUT_FILE"
test "${#TRAIN_IDS[@]}" -eq 360
test "${#HELDOUT_IDS[@]}" -eq 12
for heliostat_id in "${TRAIN_IDS[@]}" "${HELDOUT_IDS[@]}"; do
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

mkdir -p "$OUTPUT_ROOT"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
    --architecture transformer $QUERY_FLAG \
    --image-loss "$LOSS_MODE" \
    --active-output-indices "${ACTIVE_INDICES[@]}" \
    --real-benchmark "$BENCHMARK" \
    --run-name "$RUN_NAME" --epochs 100 --output-root "$OUTPUT_ROOT" \
    --checkpoint-dir "$STAGE1_DIR" --scenario-template "$SCENARIO_TEMPLATE" \
    --heliostats "${TRAIN_IDS[@]}"

evaluate_split() {
    local label=$1
    shift
    apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
        python fine_error_learning/main.py --daic \
        --real-benchmark "$BENCHMARK" \
        --evaluate "$RUN_DIR" --eval-context-split train --eval-split test \
        --evaluation-label "$label" \
        --checkpoint-dir "$STAGE1_DIR" \
        --scenario-template "$SCENARIO_TEMPLATE" \
        --heliostats "$@"
}

evaluate_split strict_defl_interpolation_train_context_test "${TRAIN_IDS[@]}"
evaluate_split strict_defl_extrapolation_train_context_test "${HELDOUT_IDS[@]}"
