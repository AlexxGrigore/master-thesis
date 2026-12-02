#!/bin/bash
# Submit the pass-2 job arrays on DAIC in one go (run from the repo root on the login node).
#
#   STAGES="sim real"   which chains to submit (default both)
#   DRY=1               print the sbatch lines, submit nothing
#   HOLD=1              submit held (queued, cannot start); later: scontrol release <job ids>
#
# Chains (each array waits for the one before it; a resubmit skips finished units):
#   sim:  sim_fits (score + tilts, heliostat parts)  ->  sim_calib (heliostat x dataset, 5 arms)
#   real: real_c   (per heliostat: fit the train photos, then Stage 2 from Run A's checkpoint)
#
# Before: simulated curves + sun_shared.json and real/sun/ on the umbrella, code synced.
# Sizes: SIM_FIT_PPP photos per fit unit; *_PAR units at once per GPU; *_CHUNK units per array
# task; *_TIME the task limit. Keep a task near 1-2 h: short small jobs start far sooner.
set -euo pipefail
STAGES=${STAGES:-"sim real"}
SIF=/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/artist-local.sif
T=src/slurm/tasks
MAXRUN=${MAXRUN:-50}                       # array tasks running at once (QOS cap: 55 GPUs)
# Sizes from the A40 timing runs (2026-11-12): time = measured + 20 %, memory ~25 % above peak RSS.
SIM_FIT_PPP=${SIM_FIT_PPP:-40};  SIM_FIT_PAR=${SIM_FIT_PAR:-4};  SIM_FIT_CHUNK=${SIM_FIT_CHUNK:-4};  SIM_FIT_TIME=${SIM_FIT_TIME:-00:36:00}  # ~30 min
SIM_CAL_PAR=${SIM_CAL_PAR:-4};  SIM_CAL_CHUNK=${SIM_CAL_CHUNK:-4};  SIM_CAL_TIME=${SIM_CAL_TIME:-01:17:00}  # slowest unit 64 min
REAL_PAR=${REAL_PAR:-3};  REAL_CHUNK=${REAL_CHUNK:-3};  REAL_TIME=${REAL_TIME:-00:40:00}  # max 32 min
CPUS=${CPUS:-4};  MEM=${MEM:-8G}  # peak 4.6-6 GB per task

py() { (cd src && apptainer exec --bind /tudelft.net:/tudelft.net "$SIF" python "$@"); }
units() { grep -cv '^#' "$1"; }
submit() {  # name tasks par chunk time [dependency] -> prints job id
    local name=$1 tasks=$2 par=$3 chunk=$4 time=$5 dep=${6:-}
    local n; n=$(units "$tasks")
    local last=$(( (n + chunk - 1) / chunk - 1 ))
    local cmd=(sbatch --parsable --job-name="$name" --array="0-$last%$MAXRUN" --time="$time"
               --cpus-per-task="$CPUS" --mem="$MEM" ${dep:+--dependency=afterany:$dep} ${HOLD:+--hold}
               --export="ALL,TASKS=$tasks,PARALLEL=$par,CHUNK_SIZE=$chunk" src/slurm/pack_array.sh)
    echo "# $name: $n units, $((last + 1)) array tasks" >&2
    if [ "${DRY:-0}" = 1 ]; then echo "${cmd[*]}" >&2; echo "DRY_$name"; else "${cmd[@]}"; fi
}

mkdir -p logs
for stage in $STAGES; do
    case $stage in
    sim)
        py slurm/simulated_tasks.py --stage fits --photos-per-part "$SIM_FIT_PPP" --for-daic --out slurm/tasks/sim_fits.tsv >&2
        py slurm/simulated_tasks.py --stage calib --for-daic --out slurm/tasks/sim_calib.tsv >&2
        F=$(submit sim_fits $T/sim_fits.tsv "$SIM_FIT_PAR" "$SIM_FIT_CHUNK" "$SIM_FIT_TIME")
        C=$(submit sim_calib $T/sim_calib.tsv "$SIM_CAL_PAR" "$SIM_CAL_CHUNK" "$SIM_CAL_TIME" "$F")
        echo "sim: fits $F -> calib $C" ;;
    real)
        py slurm/real_tasks.py --stage all --for-daic --out slurm/tasks/real_c.tsv >&2
        R=$(submit real_c $T/real_c.tsv "$REAL_PAR" "$REAL_CHUNK" "$REAL_TIME")
        echo "real: Run C $R" ;;
    *) echo "unknown stage $stage" >&2; exit 1 ;;
    esac
done
