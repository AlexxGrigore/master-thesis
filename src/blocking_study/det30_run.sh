#!/bin/bash
# Detection test, 4 heliostats of the 30-heliostat set (local, 3 processes).
# Rows: simulated unblocked, simulated blocked, real, real + worst shadow (photo's own sun, 1 px blur).
# BA72 reuses its sim_clean / sim_blocked / real fits from new_outputs/score_variants (copied).
cd "$(dirname "$0")/.."
PY=/Users/alexandru/miniconda3/envs/thesisenv/bin/python
export PYTHONPATH=. SV_THREADS=3 SV_NAME=score_variants_det30 SV_SMOOTH=1 SV_PHOTO_SUN=1
LOG=../new_outputs/score_variants_det30/logs
SV="$PY -u blocking_study/score_variants.py"
run() { h=$1; shift; $SV inject $h --worst; for k in "$@"; do $SV fit $h $k; done; }
( run BA72 real_worst; run BC60 real_worst real sim_blocked sim_clean ) > $LOG/chainA.log 2>&1 & A=$!
run BA73 real_worst real sim_blocked sim_clean > $LOG/BA73.log 2>&1 & B=$!
run BB72 real_worst real sim_blocked sim_clean > $LOG/BB72.log 2>&1 & C=$!
wait $A $B $C
echo ALL DONE
