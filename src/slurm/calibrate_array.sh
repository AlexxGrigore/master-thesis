#!/bin/bash
# One array task = one heliostat, one calibration mode, on one A40 GPU.
#
#   MODE=no_blocking      Run A  (Stage 1 + Stage 2, centroid loss, blocking off)
#   MODE=flat_neighbours  Run B  (same Stage 1, Stage 2 with blocking on, flat neighbours)
#   SUN=window (default)  every photo at its window's shared sun width -> <MODE>_window_sun/
#   SUN=default           the original single 2.09 mrad sun            -> <MODE>/
#
# Submit from the repo root, after writing the id list:
#   python -m data.heliostats --write slurm/heliostats.txt     (inside src/)
#   A=$(sbatch --parsable --export=ALL,MODE=no_blocking      --array=0-371%20 src/slurm/calibrate_array.sh)
#   sbatch     --export=ALL,MODE=flat_neighbours --array=0-371%20 --dependency=aftercorr:$A src/slurm/calibrate_array.sh
#
# Resume: finished heliostats leave run_meta.json and are skipped.
#SBATCH --job-name=calib
#SBATCH --output=logs/calib_%x_%A_%a.log
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

set -euo pipefail

: "${MODE:?set MODE=no_blocking or MODE=flat_neighbours}"
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
OUT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/blocking_calibration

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
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python run_calibration.py "$HID" --mode "$MODE" --sun "$SUN" \
        --stage1-epochs "${STAGE1_EPOCHS:-1000}" --stage2-epochs "${STAGE2_EPOCHS:-1000}" \
        --no-plots
