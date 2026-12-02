#!/bin/bash
# Same shadows on the simulated twins: inject (random + worst), then fit, 3 processes at a time.
cd "$(dirname "$0")/.."
export L=../new_outputs/score_variants/logs SV_THREADS=3 MPLCONFIGDIR=/private/tmp/thesis-mpl
inj() { conda run -n thesisenv --no-capture-output python -m blocking_study.score_variants inject "$0" --twin $1 > $L/inject_twin_$0$1.log 2>&1; echo "inject twin $0 $1 exit $? $(date)" >> $L/runner.log; }
fitt() { conda run -n thesisenv --no-capture-output python -m blocking_study.score_variants fit "$1" "$0" --part "$2/3" > $L/fit_$1_$0_$2.log 2>&1; echo "fit $1 $0 $2/3 exit $? $(date)" >> $L/runner.log; }
export -f inj fitt
echo "twin start $(date)" >> $L/runner.log
for h in BA72 BF39 AX39 AM38; do echo "$h"; echo "$h --worst"; done | xargs -P 3 -L 1 bash -c 'inj "$@"' 
for kind in sim_shadow sim_worst; do for h in BA72 BF39 AX39 AM38; do for p in 0 1 2; do echo "$kind $h $p"; done; done; done | xargs -P 3 -n 3 bash -c 'fitt "$@"'
echo "twin all done $(date)" >> $L/runner.log
