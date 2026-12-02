#!/bin/bash
# Timing test of the simulated pipeline: how long, how much memory, how many per GPU.
#
# Each heliostat runs, in one process: pass 1 in full (all its datasets + sun curves), then a
# SHORTENED pass 2 -- window widths from its own photos (--combine-self), only 6 photos fitted
# per source, datasets clean/p50/worst, all five arms with fixed epochs (early stopping off).
# Per-step times and peak memory land in <out>/timing/<id>/timing.jsonl; the runner adds wall
# time, RAM and CPU per task and nvidia-smi samples. From these the full run is extrapolated:
# time per fit x number of photos, time per epoch x the stopped epochs of Runs A/B.
#
#   sbatch --export=ALL,IDS="BA72" src/slurm/simulated_timing.sh                          # alone
#   sbatch --export=ALL,IDS="BA72 BF39 AX39 AM38 BH65 AG24" src/slurm/simulated_timing.sh  # 6 at once
#SBATCH --job-name=simtime
#SBATCH --output=logs/simtime_%j.log
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1

set -euo pipefail
: "${IDS:?set IDS=\"BA72 ...\"}"
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
OUT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/simulated/timing
TAG=timing_$SLURM_JOB_ID
cd "$REPO"
mkdir -p logs "$OUT"
N=$(echo $IDS | wc -w)
TASKS="$OUT/tasks_$SLURM_JOB_ID.tsv"
: > "$TASKS"
for hid in $IDS; do
    printf '%s\t%s\t%s\n' "$hid" "$OUT/$hid.$SLURM_JOB_ID.done" \
        "python run_simulated.py $hid --tag $TAG --pass 1 && python run_simulated.py $hid --tag $TAG --pass 2 --combine-self --datasets clean,p50,worst --max-fits 6 --stage1-epochs 100 --stage2-epochs 30 --patience 0 && touch $OUT/$hid.$SLURM_JOB_ID.done" >> "$TASKS"
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
    python src/slurm/run_pack.py "$TASKS" --parallel "$N" --cwd src --log-dir "$OUT/logs_$SLURM_JOB_ID" \
        --tag "timing_N$N" --gpu-sample-s 5
