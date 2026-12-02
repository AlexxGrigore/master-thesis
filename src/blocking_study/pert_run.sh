#!/bin/bash
# Detection test on heliostats of the 30-heliostat set (local, 3 processes): BA72 already has every
# kind except the perturbed worst shadow; BC60, BA73, BB72 need everything.
cd "$(dirname "$0")/.."
PY=/Users/alexandru/miniconda3/envs/thesisenv/bin/python
export PYTHONPATH=. SV_THREADS=3
LOG=../new_outputs/score_variants/logs
full() {  # all kinds for one heliostat
  h=$1
  $PY -u blocking_study/score_variants.py inject $h
  $PY -u blocking_study/score_variants.py inject $h --worst
  $PY -u blocking_study/score_variants.py inject $h --pert
  for k in real_worst_pert sim_worst_pert real real_worst sim_blocked sim_clean; do
    $PY -u blocking_study/score_variants.py fit $h $k
  done
}
chainA() {
  while pgrep -f "score_variants.py inject BA72" >/dev/null; do sleep 30; done
  for k in real_worst_pert sim_worst_pert; do $PY -u blocking_study/score_variants.py fit BA72 $k; done
  full BC60
}
chainA > $LOG/pert_chainA.log 2>&1 & A=$!
full BA73 > $LOG/pert_BA73.log 2>&1 & B=$!
full BB72 > $LOG/pert_BB72.log 2>&1 & C=$!
wait $A $B $C
echo ALL DONE
