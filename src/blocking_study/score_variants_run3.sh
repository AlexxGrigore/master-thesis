#!/bin/bash
# Worst-shadow copies: inject (grid search for the most blocking tilts), then fit, 3 processes at a time.
cd "$(dirname "$0")/.."
export L=../new_outputs/score_variants/logs SV_THREADS=3 MPLCONFIGDIR=/private/tmp/thesis-mpl
inj() { conda run -n thesisenv --no-capture-output python -m blocking_study.score_variants inject "$1" --worst > $L/inject_worst_$1.log 2>&1; echo "inject worst $1 exit $? $(date)" >> $L/runner.log; }
fitw() { conda run -n thesisenv --no-capture-output python -m blocking_study.score_variants fit "$1" real_worst --part "$2/3" > $L/fit_$1_real_worst_$2.log 2>&1; echo "fit $1 real_worst $2/3 exit $? $(date)" >> $L/runner.log; }
export -f inj fitw
echo "worst start $(date)" >> $L/runner.log
printf "%s\n" BA72 BF39 AX39 AM38 | xargs -P 3 -n 1 bash -c 'inj "$0"'
for h in BA72 BF39 AX39 AM38; do for p in 0 1 2; do echo "$h $p"; done; done | xargs -P 3 -n 2 bash -c 'fitw "$0" "$1"'
echo "worst all done $(date)" >> $L/runner.log
