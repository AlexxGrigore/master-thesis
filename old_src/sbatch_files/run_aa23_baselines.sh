#!/bin/bash
#SBATCH --job-name=aa23_baselines
#SBATCH --output=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/aa23_baselines_out_%j.log
#SBATCH --error=/home/nfs/agrigore/projects/githubProjects/master-thesis/logs/aa23_baselines_err_%j.log
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

set -euo pipefail

REPO=/home/nfs/agrigore/projects/githubProjects/master-thesis
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
SYNTH_OUT="$REPO/outputs/baselines/aa23_synthetic_ideal"
REAL_OUT="$REPO/outputs/baselines/aa23_real_deflectometry"
IDEAL_SCENARIO="$REPO/scenarios/full_field_one_heliostat_scenarios/ideal/AA23/scenario_ideal.h5"
DEFLECTOMETRY_SCENARIO="$REPO/scenarios/one_heliostat_scenarios/AA23/scenario.h5"
BENCHMARK=benchmark_split-balanced_train-100_validation-50_deflectometry

mkdir -p "$REPO/logs" "$REPO/outputs/baselines"

for path in "$SIF" "$IDEAL_SCENARIO" "$DEFLECTOMETRY_SCENARIO"; do
    if [[ ! -f "$path" ]]; then
        echo "Required file missing: $path" >&2
        exit 1
    fi
done

for output_dir in "$SYNTH_OUT" "$REAL_OUT"; do
    if [[ -e "$output_dir" ]]; then
        echo "Refusing to overwrite existing output: $output_dir" >&2
        exit 1
    fi
done

cd "$REPO/src"

apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" python - <<'PY'
import torch
import torchvision
from one_heliostat_demo.single_heliostat import config

assert config.STAGE1_LOSS == "forward_aim"
assert config.GEOMETRIC_INIT is True
assert config.STAGE1_REDUCTION == "soft_l1"
assert config.STAGE2_LOSS == "focal_spot"
assert config.STAGE2_REDUCTION == "soft_l1"
print(f"torch={torch.__version__} torchvision={torchvision.__version__}")
print("Baseline configuration assertions passed.")
PY

COMMON_ARGS=(
    --daic
    --heliostat-ids AA23
    --stage1-epochs 100
    --stage2-epochs 100
    --surface-points 25
    --stage1-reduction soft_l1
    --huber-delta 1.5
    --stage2-loss focal_spot
    --stage2-param-set all
    --stage2-reduction soft_l1
    --stage2-huber-delta-mrad 3.0
)

echo "=== Synthetic AA23: existing FEL dataset, ideal surface ==="
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python one_heliostat_demo/run_all.py \
    "${COMMON_ARGS[@]}" \
    --data-mode synthetic \
    --skip-dataset-gen \
    --scenario-template \
    "$REPO/scenarios/full_field_one_heliostat_scenarios/ideal/{heliostat_id}/scenario_ideal.h5" \
    --output-dir "$SYNTH_OUT"

echo "=== Real AA23: PAINT calibration data, deflectometry surface ==="
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python one_heliostat_demo/run_all.py \
    "${COMMON_ARGS[@]}" \
    --data-mode real \
    --benchmark "$BENCHMARK" \
    --use-fixed-split \
    --scenario-template \
    "$REPO/scenarios/one_heliostat_scenarios/{heliostat_id}/scenario.h5" \
    --output-dir "$REAL_OUT"

apptainer exec --bind /tudelft.net:/tudelft.net "$SIF" python - <<PY
import json
from pathlib import Path

for run in (Path("$SYNTH_OUT"), Path("$REAL_OUT")):
    path = run / "AA23" / "results.json"
    if not path.exists():
        raise RuntimeError(f"Missing result file: {path}")
    result = json.loads(path.read_text())
    if not result.get("stage2_ran"):
        raise RuntimeError(f"Stage 2 did not complete: {path}")
    print(run.name, json.dumps({
        "pre_training": result["pre_training"],
        "after_stage1": result["after_stage1"],
        "after_stage2": result["after_stage2"],
    }, indent=2))
PY

echo "AA23 baseline runs completed successfully."
