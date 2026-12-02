#!/bin/bash
# One array task = the blocking screen of one heliostat at full resolution (100 x 100 points, 10 rays).
#
#   sbatch --array=0-371%30 src/slurm/screen_array.sh                 # whole study set
#   sbatch --array=<indices> src/slurm/screen_array.sh                # some heliostats (line number - 1)
#
# Finished heliostats leave OUTPUT_ROOT/blocking_screen/<id>.json and are skipped on a rerun.
#SBATCH --job-name=screen
#SBATCH --output=logs/screen_%A_%a.log
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

set -euo pipefail
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif

cd "$REPO"
mkdir -p logs
HID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" src/slurm/heliostats.txt)
[ -n "$HID" ] || { echo "no heliostat for task $SLURM_ARRAY_TASK_ID"; exit 1; }

cd src
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python -m blocking_study.screen_field "$HID" \
        --points "${POINTS:-100}" --rays "${RAYS:-10}" --sun-mrad "${SUN_MRAD:-3.5}"
