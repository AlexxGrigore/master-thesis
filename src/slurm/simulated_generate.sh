#!/bin/bash
# Simulated datasets for the field: one array task generates its share of the blockable
# heliostats, one after another (no packing). Data only: clean, every reachable share
# p10..p90, worst case, plus the truth; written to DATA_ROOT/simulated/<id>/ on the umbrella
# share. A heliostat whose plan.json exists is skipped, so a failed task is just resubmitted.
#
# Heliostat list: src/slurm/tasks/sim_generate_ids.txt (one id per line, most blockable photos
# first; write it once with the command below and do not edit it while tasks are pending).
# Task i takes the heliostats on lines i, i+N, i+2N, ... (N = array size), which spreads the
# heavy heliostats over the tasks.
#
#   (in src/) python -c "from slurm.simulated_tasks import blockable_ids; print('\n'.join(blockable_ids()))" > slurm/tasks/sim_generate_ids.txt
#   sbatch --array=0-25 src/slurm/simulated_generate.sh
#   sbatch --array=0 --export=ALL,N_TASKS=26 src/slurm/simulated_generate.sh     # one task of the 26-way split (a test)
#SBATCH --job-name=simgen
#SBATCH --output=logs/simgen_%A_%a.log
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --gres=gpu:1

set -uo pipefail
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
IDS_FILE=${IDS_FILE:-src/slurm/tasks/sim_generate_ids.txt}
cd "$REPO"
mkdir -p logs
N=${N_TASKS:-${SLURM_ARRAY_TASK_COUNT:?run as an array}}   # N_TASKS: the split, when only some tasks are submitted
I=${SLURM_ARRAY_TASK_ID}
mapfile -t ALL < <(grep -v '^\s*$' "$IDS_FILE")
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 15; done \
    > "$REPO/logs/simgen_${SLURM_ARRAY_JOB_ID}_${I}_gpu.csv" ) &
MON=$!
cd src
failed=0
for ((j = I; j < ${#ALL[@]}; j += N)); do
    hid=${ALL[$j]}
    t0=$(date +%s)
    if apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
            python run_simulated.py "$hid" --steps generate > "$REPO/logs/simgen_${hid}.log" 2>&1; then
        echo "$hid done in $(( $(date +%s) - t0 )) s"
    else
        echo "$hid FAILED (see logs/simgen_${hid}.log)"
        failed=1
    fi
done
kill $MON
exit $failed
