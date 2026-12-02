#!/bin/bash
# How many heliostat processes should share one GPU, and how many CPUs and how much RAM
# does each need? One job = one kind of work, run as N copies at once for several N.
#
#   KIND=flat     calibration, Stage 2 with blocking on (Run B mode): stands in for the
#                 simulated arms trained with blocking; starts from Run A's Stage 1 checkpoint
#   KIND=off      calibration, Stage 1 + Stage 2, blocking off (arms 1 and 3)
#   KIND=screen   blocking screen at full resolution: renders every photo under many
#                 neighbour tilts, the same kind of work as dataset generation and tilt fits
#
# Every copy does identical work (fixed epochs, early stopping off), so throughput =
# copies / wall time is comparable across N. Per task the runner records time, peak
# memory and CPU cores; nvidia-smi is sampled every 5 s.
#
# Submit the three kinds as three jobs, from the repo root on the login node:
#   for k in flat off screen; do sbatch --export=ALL,KIND=$k src/slurm/pack_bench.sh; done
# Then:   python src/slurm/pack_bench_report.py <OUTPUT_ROOT>/pack_bench
#SBATCH --job-name=packbench
#SBATCH --output=logs/packbench_%x_%j.log
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1

set -euo pipefail
: "${KIND:?set KIND=flat, off or screen}"
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
BENCH=${BENCH:-/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/pack_bench}
HID=${HID:-BA72}
EPOCHS=${EPOCHS:-15}
N_LIST=${N_LIST:-"1 4 8 12 16"}

case "$KIND" in
    flat)   ARGS="run_calibration.py $HID --mode flat_neighbours --patience 0 --no-plots --stage2-epochs $EPOCHS" ;;
    off)    ARGS="run_calibration.py $HID --mode no_blocking --patience 0 --no-plots --stage1-epochs $EPOCHS --stage2-epochs $EPOCHS" ;;
    screen) ARGS="-m blocking_study.screen_field $HID --points 100 --rays 10 --force" ;;
    *) echo "unknown KIND $KIND"; exit 1 ;;
esac

cd "$REPO"
mkdir -p logs "$BENCH/$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv
nproc
for n in $N_LIST; do
    tasks="$BENCH/$SLURM_JOB_ID/tasks_${KIND}_N$n.tsv"
    : > "$tasks"
    for k in $(seq 1 "$n"); do
        out="$BENCH/$SLURM_JOB_ID/runs/${KIND}_N$n/copy$k"
        if [ "$KIND" = screen ]; then
            done_file="$out/$HID.json"; cmd="python $ARGS --out $out"
        else
            done_file="$out/run_meta.json"; cmd="python $ARGS --output-dir $out"
        fi
        printf '%s\t%s\t%s\n' "${KIND}_N${n}_c$k" "$done_file" "$cmd" >> "$tasks"
    done
    apptainer exec --nv --bind /tudelft.net:/tudelft.net "$SIF" \
        python src/slurm/run_pack.py "$tasks" --parallel "$n" --cwd src \
            --log-dir "$BENCH/$SLURM_JOB_ID/logs" --tag "${KIND}_N$n" --gpu-sample-s 5 || true
done
echo "bench done: $BENCH/$SLURM_JOB_ID"
