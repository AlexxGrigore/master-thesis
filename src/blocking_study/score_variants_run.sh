#!/bin/bash
# Overnight runner for score_variants: inject shadows, then every fit, 3 processes at a time.
cd "$(dirname "$0")/.."
L=../new_outputs/score_variants/logs
PY="conda run -n thesisenv python -m blocking_study.score_variants"
export SV_THREADS=3 MPLCONFIGDIR=/private/tmp/thesis-mpl
echo "start $(date)" >> $L/runner.log
printf "%s\n" BA72 BF39 AX39 AM38 | xargs -P 3 -I{} sh -c "$PY inject {} > $L/inject_{}.log 2>&1; echo \"inject {} exit \$? \$(date)\" >> $L/runner.log"
for h in BA72 BF39 AX39 AM38; do for k in real_shadow real sim_blocked sim_clean; do for p in 0 1 2; do echo "$h $k $p/3"; done; done; done |
  xargs -P 3 -L 1 sh -c "$PY fit \$0 \$1 --part \$2 > $L/fit_\$0_\$1_\${2%/*}.log 2>&1; echo \"fit \$0 \$1 \$2 exit \$? \$(date)\" >> $L/runner.log"
echo "all done $(date)" >> $L/runner.log
