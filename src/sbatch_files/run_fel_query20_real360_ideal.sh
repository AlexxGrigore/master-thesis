#!/bin/bash
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/%x_err_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Twenty-static-parameter encoder-decoder ablation on the 360-heliostat cohort.
# Active: 3 identifiable joint tilts, all 9 internal translations, and all 8
# actuator parameters. Frozen: confounded tau_2e (index 2) and base ENU (21:24).
# The query branch still adds per-query corrections to actuator angles 13:15.
set -euo pipefail

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BENCHMARK=benchmark_split-balanced_train-50_validation-20
COHORT_DIR="$REPO/src/fine_error_learning/scaling_cohorts"
TRAIN_FILE="$COHORT_DIR/train_360.txt"
HELDOUT_FILE="$COHORT_DIR/heldout_12.txt"
IDEAL_TEMPLATE="$REPO/scenarios/full_field_one_heliostat_scenarios/ideal/{heliostat_id}/scenario_ideal.h5"
DEFL_TEMPLATE="$REPO/scenarios/full_field_one_heliostat_scenarios/deflectometry/{heliostat_id}/scenario.h5"
OUTPUT_ROOT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs
STAGE1_DIR="$OUTPUT_ROOT/stage1_full1277_local_ideal_20260726"
RUN_NAME=fel_real_ideal_tr5_query_n360_p20_sp25_blur2_20260909
RUN_DIR="$OUTPUT_ROOT/$RUN_NAME"
ACTIVE_INDICES=(0 1 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20)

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
    ideal_path=${IDEAL_TEMPLATE/\{heliostat_id\}/$heliostat_id}
    defl_path=${DEFL_TEMPLATE/\{heliostat_id\}/$heliostat_id}
    test -f "$ideal_path" || {
        echo "ERROR: missing ideal scenario for $heliostat_id"
        exit 1
    }
    test -f "$defl_path" || {
        echo "ERROR: missing deflectometry scenario for $heliostat_id"
        exit 1
    }
done

mkdir -p "$OUTPUT_ROOT"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python fine_error_learning/main.py --daic \
    --architecture transformer --query-decoder \
    --active-output-indices "${ACTIVE_INDICES[@]}" \
    --real-benchmark "$BENCHMARK" \
    --run-name "$RUN_NAME" --epochs 100 --output-root "$OUTPUT_ROOT" \
    --checkpoint-dir "$STAGE1_DIR" --scenario-template "$IDEAL_TEMPLATE" \
    --heliostats "${TRAIN_IDS[@]}"

evaluate_split() {
    local scenario_template=$1
    local label=$2
    shift 2
    apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
        python fine_error_learning/main.py --daic \
        --real-benchmark "$BENCHMARK" \
        --evaluate "$RUN_DIR" --eval-context-split train --eval-split test \
        --evaluation-label "$label" \
        --checkpoint-dir "$STAGE1_DIR" \
        --scenario-template "$scenario_template" \
        --heliostats "$@"
}

evaluate_split "$IDEAL_TEMPLATE" \
    strict_ideal_interpolation_train_context_test_query "${TRAIN_IDS[@]}"
evaluate_split "$IDEAL_TEMPLATE" \
    strict_ideal_extrapolation_train_context_test_query "${HELDOUT_IDS[@]}"
evaluate_split "$DEFL_TEMPLATE" \
    cross_defl_interpolation_train_context_test_query "${TRAIN_IDS[@]}"
evaluate_split "$DEFL_TEMPLATE" \
    cross_defl_extrapolation_train_context_test_query "${HELDOUT_IDS[@]}"
