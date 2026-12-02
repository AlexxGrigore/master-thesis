#!/bin/bash
# Simulated study on DAIC: one job = one chunk of a task file, PARALLEL heliostats at once on one GPU.
#
#   TASKS=<task file>     written by slurm/simulated_tasks.py (pass 1 or pass 2)
#   PARALLEL=<n>          heliostat processes at the same time (from the timing test)
#   CHUNK_SIZE=<k>        heliostats per job; the array index picks the chunk
#   COMBINE=1             instead: the field-wide sun step between the passes (no array, no GPU needed)
#
# Order (from the repo root on the login node; set --cpus/--mem/--time from the timing test):
#   P1=$(sbatch --parsable --array=0-<n_chunks-1> --export=ALL,TASKS=src/slurm/tasks/sim_pass1.tsv,PARALLEL=6,CHUNK_SIZE=12 src/slurm/simulated_pack.sh)
#   C=$(sbatch --parsable --dependency=afterany:$P1 --export=ALL,COMBINE=1 src/slurm/simulated_pack.sh)
#   sbatch --dependency=afterok:$C --array=0-<n_chunks-1> --export=ALL,TASKS=src/slurm/tasks/sim_pass2.tsv,PARALLEL=6,CHUNK_SIZE=6 src/slurm/simulated_pack.sh
#
# Rerunning a job skips every finished heliostat (and, inside a heliostat, every finished step).
#SBATCH --job-name=sim
#SBATCH --output=logs/sim_%x_%A_%a.log
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1

set -euo pipefail
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
LOGS=${LOGS:-/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/simulated/logs}
cd "$REPO"
mkdir -p logs "$LOGS"
run() { apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" "$@"; }

if [ "${COMBINE:-0}" = 1 ]; then
    cd src && run python -m simulated.sun_combine ${TAG:+--tag $TAG}
    exit
fi
: "${TASKS:?set TASKS=<task file>}"
: "${PARALLEL:?set PARALLEL=<processes per GPU>}"
CHUNK=${SLURM_ARRAY_TASK_ID:-0}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run python src/slurm/run_pack.py "$TASKS" --parallel "$PARALLEL" --cwd src --log-dir "$LOGS" \
    --chunk "$CHUNK" --chunk-size "${CHUNK_SIZE:-1000}" --tag "$(basename "$TASKS" .tsv)_c$CHUNK" \
    --gpu-sample-s "${GPU_SAMPLE_S:-10}"
