#!/bin/bash
# One array task = the blocking screen of one heliostat at full resolution (100 x 100 points, 10 rays).
#
#   sbatch --array=0-371%30 src/slurm/screen_array.sh     # every heliostat of slurm/heliostats.txt
#
# Needs SIF (the container image). Finished heliostats leave OUTPUT_ROOT/blocking_screen/<id>.json
# and are skipped on a rerun. RULE=receiver gives the older baseline (others aimed at the receiver).
#SBATCH --job-name=screen
#SBATCH --output=logs/screen_%A_%a.log
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

set -euo pipefail
: "${SIF:?set SIF to the container image}"
REPO=${REPO:-$SLURM_SUBMIT_DIR}

cd "$REPO"
mkdir -p logs
HID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" src/slurm/heliostats.txt)
[ -n "$HID" ] || { echo "no heliostat for task $SLURM_ARRAY_TASK_ID"; exit 1; }

cd src
apptainer exec --nv ${BIND:+--bind "$BIND"} "$SIF" \
    python -m blocking_study.screen_field "$HID" --rule "${RULE:-flat}" \
        --points "${POINTS:-100}" --rays "${RAYS:-10}" --sun-mrad "${SUN_MRAD:-3.5}"
