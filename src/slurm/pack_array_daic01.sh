#!/bin/bash
# New DAIC (daic01). One array task = CHUNK_SIZE consecutive units of a task file, PARALLEL at a time on one GPU.
#
#   TASKS=<task file>      relative to the repo root (slurm/simulated_tasks.py, slurm/real_tasks.py)
#   PARALLEL=<n>           units running at the same time inside the task
#   CHUNK_SIZE=<k>         units per array task; the array index picks the chunk
#   LOGS=<dir>             per-unit logs (default: umbrella outputs/pack_logs)
#
# Small, short tasks start much sooner on DAIC than long ones, so keep a task near 1-2 h.
# Rerunning skips every unit whose done file exists. Resources go on the sbatch line, e.g.
#   sbatch --array=0-99%50 --time=02:00:00 --cpus-per-task=4 --mem=16G \
#          --export=ALL,TASKS=src/slurm/tasks/sim_fits.tsv,PARALLEL=4,CHUNK_SIZE=4 src/slurm/pack_array.sh
# (slurm/submit_all.sh writes these lines for every stage).
#SBATCH --job-name=pack
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=all

set -euo pipefail
: "${TASKS:?set TASKS=<task file>}"
: "${PARALLEL:?set PARALLEL=<units at once>}"
: "${CHUNK_SIZE:?set CHUNK_SIZE=<units per array task>}"
REPO=${REPO:-/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/repo_daic01}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
LOGS=${LOGS:-/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/pack_logs}
cd "$REPO"
mkdir -p logs "$LOGS"
CHUNK=${SLURM_ARRAY_TASK_ID:-0}
# Temporary files on the umbrella share, not the node's /tmp (full on gpu05 on 2026-11-23:
# torch writes a module template there at import and the unit died with "No space left").
if [ -n "${TMPDIR_BASE:-}" ]; then
    export TMPDIR="$TMPDIR_BASE/${SLURM_JOB_ID:-$$}"
    mkdir -p "$TMPDIR"
    export APPTAINERENV_TMPDIR="$TMPDIR"
    trap 'rm -rf "$TMPDIR"' EXIT
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python src/slurm/run_pack.py "$TASKS" --parallel "$PARALLEL" --cwd src --log-dir "$LOGS" \
        --chunk "$CHUNK" --chunk-size "$CHUNK_SIZE" --tag "$(basename "$TASKS" .tsv)_c$CHUNK" \
        --gpu-sample-s "${GPU_SAMPLE_S:-30}"
