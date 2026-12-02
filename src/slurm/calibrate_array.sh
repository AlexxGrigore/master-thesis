#!/bin/bash
# One array task = one heliostat, one calibration mode, on one GPU.
#
#   MODE=no_blocking      Run A  (Stage 1 + Stage 2, centroid loss, blocking off)
#   MODE=flat_neighbours  Run B  (same Stage 1, Stage 2 with blocking on, flat neighbours)
#   SUN=window (default)  every photo at its window's shared sun width -> <MODE>_window_sun/
#   SUN=default           the original single 2.09 mrad sun            -> <MODE>/
#
# Needs SIF (the container image). Set THESIS_DATA_ROOT / THESIS_OUTPUT_ROOT when data and
# outputs live outside the checkout. Submit from the repo root, after writing the id list:
#   (in src/)  python -m data.heliostats --write slurm/heliostats.txt
#   A=$(sbatch --parsable --export=ALL,MODE=no_blocking --array=0-371%20 src/slurm/calibrate_array.sh)
#   sbatch --export=ALL,MODE=flat_neighbours --array=0-371%20 --dependency=aftercorr:$A src/slurm/calibrate_array.sh
#
# Resume: finished heliostats leave run_meta.json and are skipped.
#SBATCH --job-name=calib
#SBATCH --output=logs/calib_%x_%A_%a.log
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

set -euo pipefail

: "${MODE:?set MODE=no_blocking or MODE=flat_neighbours}"
: "${SIF:?set SIF to the container image}"
REPO=${REPO:-$SLURM_SUBMIT_DIR}
OUT=${THESIS_OUTPUT_ROOT:-$REPO/outputs}/blocking_calibration

cd "$REPO"
mkdir -p logs
HID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" src/slurm/heliostats.txt)
[ -n "$HID" ] || { echo "no heliostat for task $SLURM_ARRAY_TASK_ID"; exit 1; }

SUN=${SUN:-window}
DIR=$MODE; [ "$SUN" = window ] && DIR=${MODE}_window_sun
if [ -f "$OUT/$DIR/$HID/run_meta.json" ]; then
    echo "$HID $DIR already done, skipping"
    exit 0
fi

cd src
apptainer exec --nv ${BIND:+--bind "$BIND"} "$SIF" \
    python run_calibration.py "$HID" --mode "$MODE" --sun "$SUN" \
        --stage1-epochs "${STAGE1_EPOCHS:-1000}" --stage2-epochs "${STAGE2_EPOCHS:-1000}"
