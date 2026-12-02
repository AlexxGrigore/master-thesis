#!/bin/bash
# Rerun of the heliostats whose Stage 1 hit the 500-epoch limit (AC25, BC63, BE34) with a higher cap.
# ONE job, ONE process per heliostat, all sharing one GPU. Each process runs Run A and then Run B
# (Run B starts from the new Run A checkpoint). Results go to
# OUTPUT_ROOT/blocking_calibration_long/<mode>/<id>; the original results are not touched.
#
#   sbatch src/slurm/rerun_long_stage1.sh
#   sbatch --export=ALL,IDS="AC25 BC63" src/slurm/rerun_long_stage1.sh      # other heliostats
#SBATCH --job-name=calib_long
#SBATCH --output=logs/calib_long_%j.log
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:a40:1

set -uo pipefail
IDS=(${IDS:-AC25 BC63 BE34})
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
OUT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/blocking_calibration_long
STAGE1_EPOCHS=${STAGE1_EPOCHS:-3000}
STAGE2_EPOCHS=${STAGE2_EPOCHS:-500}

cd "$REPO"; mkdir -p logs; cd src

one_heliostat() {
    local HID=$1
    run() {
        apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" python run_calibration.py "$HID" "$@" \
            --stage1-epochs "$STAGE1_EPOCHS" --stage2-epochs "$STAGE2_EPOCHS" --no-plots
    }
    [ -f "$OUT/no_blocking/$HID/run_meta.json" ] || run --mode no_blocking --output-dir "$OUT/no_blocking/$HID" || return 1
    [ -f "$OUT/flat_neighbours/$HID/run_meta.json" ] || run --mode flat_neighbours \
        --output-dir "$OUT/flat_neighbours/$HID" --stage1-checkpoint "$OUT/no_blocking/$HID/stage1_checkpoint.pt"
}

# GPU use every 30 s, to judge how well the processes share the GPU
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 30; done \
    > "$REPO/logs/calib_long_${SLURM_JOB_ID}_gpu.csv" ) &
MON=$!

pids=()
for HID in "${IDS[@]}"; do
    one_heliostat "$HID" > "$REPO/logs/calib_long_${SLURM_JOB_ID}_${HID}.log" 2>&1 &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
kill $MON 2>/dev/null
exit $status
