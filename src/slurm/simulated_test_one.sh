#!/bin/bash
# Resource test of the simulated pipeline on ONE heliostat: real settings, one blocked dataset.
# Pass 1 in full (all datasets + sun curves), window widths from this heliostat's own photos,
# then pass 2 on the clean and 50 % datasets (fits + clean reference + the five arms).
# Per-step time and memory: outputs/simulated/test/<id>/timing.jsonl; GPU use: logs/simtest_<job>_gpu.csv.
#
#   sbatch src/slurm/simulated_test_one.sh                      # BA72
#   sbatch --export=ALL,HID=AG24 src/slurm/simulated_test_one.sh
#SBATCH --job-name=simtest
#SBATCH --output=logs/simtest_%j.log
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

set -euo pipefail
HID=${HID:-BA72}
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
cd "$REPO"
mkdir -p logs
cd src
run() { apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" "$@"; }
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader; sleep 15; done \
    > "$REPO/logs/simtest_${SLURM_JOB_ID}_gpu.csv" ) &
MON=$!
run python run_simulated.py "$HID" --tag test --pass 1
run python run_simulated.py "$HID" --tag test --pass 2 --combine-self --datasets clean,p50
kill $MON
