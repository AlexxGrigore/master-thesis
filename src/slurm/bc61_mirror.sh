#!/bin/bash
# BC61 with its kinematic error mirrored (THETA_SCALE=-1), for the paper's bias figure:
# same heliostat, same blocking, opposite error direction to the v3 run.
#
# Same settings as the v3 simulated runs (run_meta of outputs/daic_v3_sim/BC61/v3_sp100):
# 100x100 surface points, 10 rays, Stage 1 100 + Stage 2 500 epochs, no early stop
# (patience 0), sun = the field's shared width per 30-minute window (the v3 sun_shared.json is
# copied into the tag folder, so the sun is identical to the original run).
#
# Four jobs, submitted from the repo root. model_all loads the Stage-1 checkpoint of worst/off,
# so it must start after worst_off. Requests from the measured BC61 v3 times (+ ~3 min setup,
# <= 25 % over): off 36.5 min, 5.2 GB, 4 cores busy; model_all 65 min, 2.6 GB, ~2 cores;
# v3 fits 5 x 6.7-8.3 min, 1.4 GB (generation + curves not measured on DAIC: prep is an estimate).
#   PREP      generate (clean, worst) + curves + fit      -> data + fits under tag bc61_mirror
#   CLEAN     calibrate clean, arm off                     (after PREP)
#   WORST_OFF calibrate worst, arm off                     (after PREP)
#   WORST_MA  calibrate worst, arm model_all               (after WORST_OFF)
#
#   P=$(sbatch --parsable --export=ALL,PART=prep --time=01:15:00 --mem=6G --cpus-per-task=4 src/slurm/bc61_mirror.sh)
#   sbatch --dependency=afterok:$P --export=ALL,PART=clean --time=00:45:00 --mem=7G --cpus-per-task=4 src/slurm/bc61_mirror.sh
#   W=$(sbatch --parsable --dependency=afterok:$P --export=ALL,PART=worst_off --time=00:45:00 --mem=7G --cpus-per-task=4 src/slurm/bc61_mirror.sh)
#   sbatch --dependency=afterok:$W --export=ALL,PART=worst_ma --time=01:25:00 --mem=4G --cpus-per-task=2 src/slurm/bc61_mirror.sh
#
# Outputs: <umbrella>/outputs/simulated/bc61_mirror/BC61/{clean,worst}/<arm>/run_meta.json
#SBATCH --job-name=bc61mir
#SBATCH --output=logs/bc61mir_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:a40:1

set -euo pipefail
: "${PART:?set PART=prep, clean, worst_off or worst_ma}"
REPO=${REPO:-/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
UMB_OUT=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/simulated
TAG=bc61_mirror

cd "$REPO"
mkdir -p logs "$UMB_OUT/$TAG"
# identical window sun widths to the original v3 run
[ -f "$UMB_OUT/$TAG/sun_shared.json" ] || cp "$UMB_OUT/sun_shared.json" "$UMB_OUT/$TAG/sun_shared.json"

COMMON=(BC61 --tag "$TAG" --sun window --surface-points 100 --rays 10
        --stage1-epochs 100 --stage2-epochs 500 --patience 0)
case "$PART" in
    prep)  ARGS=(--steps generate,curves,fit --datasets clean,worst) ;;
    clean) ARGS=(--steps calibrate --datasets clean --arms off) ;;
    worst_off) ARGS=(--steps calibrate --datasets worst --arms off) ;;
    worst_ma)  ARGS=(--steps calibrate --datasets worst --arms model_all) ;;
    *) echo "unknown PART=$PART"; exit 1 ;;
esac

cd src
export THETA_SCALE=-1
apptainer exec --nv --bind /tudelft.net:/tudelft.net --env THETA_SCALE=-1 "$SIF" \
    python run_simulated.py "${COMMON[@]}" "${ARGS[@]}"
