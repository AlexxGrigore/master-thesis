#!/bin/bash
#SBATCH --job-name=real372_s1
#SBATCH --output=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/real372_s1_out_%j.log
#SBATCH --error=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_job_logs/real372_s1_err_%j.log
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Create one immutable Stage-1 warm-start set for the 360 training and 12
# held-out heliostats. Stage 1 is the current analytic motor-step/bisector loss;
# surface sampling is not part of its objective. The 10x10 setting only makes
# the otherwise-unused pre/post ray-traced checkpoint diagnostics inexpensive.
set -euo pipefail

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
PAINT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/datasets/paint
BENCHMARK=benchmark_split-balanced_train-50_validation-20
COHORT_DIR="$REPO/src/fine_error_learning/scaling_cohorts"
SCENARIO_TEMPLATE="$REPO/scenarios/full_field_one_heliostat_scenarios/deflectometry/{heliostat_id}/scenario.h5"
OUTPUT_ROOT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/fel_outputs
STAGE1_DIR="$OUTPUT_ROOT/real_deflectometry_372_stage1_20260903"

test -f "$SIF"
test -f "$COHORT_DIR/train_360.txt"
test -f "$COHORT_DIR/heldout_12.txt"
test ! -e "$STAGE1_DIR" || {
    echo "ERROR: refusing to overwrite $STAGE1_DIR"
    exit 1
}
mapfile -t HELIOSTAT_IDS < <(
    sort -u "$COHORT_DIR/train_360.txt" "$COHORT_DIR/heldout_12.txt"
)
test "${#HELIOSTAT_IDS[@]}" -eq 372
for heliostat_id in "${HELIOSTAT_IDS[@]}"; do
    scenario_path="${SCENARIO_TEMPLATE/\{heliostat_id\}/$heliostat_id}"
    test -f "$scenario_path" || {
        echo "ERROR: missing scenario $scenario_path"
        exit 1
    }
done

mkdir -p "$OUTPUT_ROOT"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python one_heliostat_demo/run_all.py --daic \
    --heliostat-ids "${HELIOSTAT_IDS[@]}" \
    --data-mode real --benchmark "$BENCHMARK" --use-fixed-split \
    --scenario-template "$SCENARIO_TEMPLATE" \
    --skip-stage2 --skip-aggregation --no-plots \
    --stage1-epochs 100 --surface-points 10 \
    --stage1-reduction soft_l1 --huber-delta 1.5 \
    --output-dir "$STAGE1_DIR"

checkpoint_count=$(
    find "$STAGE1_DIR" -mindepth 2 -maxdepth 2 -name stage1_checkpoint.pt | wc -l
)
test "$checkpoint_count" -eq 372 || {
    echo "ERROR: expected 372 Stage-1 checkpoints, found $checkpoint_count"
    exit 1
}

