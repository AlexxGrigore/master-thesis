#!/bin/bash
#SBATCH --job-name=real62_s1s2_50
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/real62_s1s2_50_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/real62_s1s2_50_err_%j.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Full real-data baseline for the exact 62-heliostat FEL cohort.  Each
# heliostat receives current bisector Stage 1 then focal-spot Stage 2.  The
# runner writes only a new output root and includes centroid + direction
# metrics in every <heliostat>/results.json.
set -euo pipefail
REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
SCENARIOS="$REPO/scenarios/fel_ideal_scenarios"
SCENARIO_TEMPLATE="$REPO/scenarios/one_heliostat_scenarios/{heliostat_id}/scenario.h5"
OUT="$REPO/outputs/baselines/real_deflectometry_62_stage1_stage2_50x50_20260831"
BENCHMARK=benchmark_split-balanced_train-100_validation-50_deflectometry

test -f "$SIF"
test ! -e "$OUT" || { echo "ERROR: refusing to overwrite $OUT"; exit 1; }
mapfile -t IDS < <(find "$SCENARIOS" -mindepth 2 -maxdepth 2 -name scenario_ideal.h5 -exec dirname {} \; | xargs -n1 basename | sort)
test "${#IDS[@]}" -eq 62 || { echo "ERROR: expected 62 FEL cohort IDs"; exit 1; }
for hid in "${IDS[@]}"; do
  test -f "$REPO/scenarios/one_heliostat_scenarios/$hid/scenario.h5" || {
    echo "ERROR: missing real scenario for $hid"; exit 1;
  }
done

mkdir -p "$REPO/logs" "$REPO/outputs/baselines"
cd "$REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
  python one_heliostat_demo/run_all.py --daic --heliostat-ids "${IDS[@]}" \
    --data-mode real --benchmark "$BENCHMARK" --use-fixed-split \
    --scenario-template "$SCENARIO_TEMPLATE" \
    --stage1-epochs 100 --stage2-epochs 100 --surface-points 50 \
    --stage1-reduction soft_l1 --huber-delta 1.5 \
    --stage2-loss focal_spot --stage2-param-set all \
    --stage2-reduction soft_l1 --stage2-huber-delta-mrad 3.0 \
    --no-plots --output-dir "$OUT"

test "$(find "$OUT" -mindepth 2 -maxdepth 2 -name results.json | wc -l)" -eq 62 || {
  echo "ERROR: expected results for all 62 heliostats"; exit 1;
}
