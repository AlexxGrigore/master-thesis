#!/bin/bash
# Restart of the overnight runner, interleaved: every heliostat's real / shadow / simulated blocked
# fits first, then simulated unblocked train photos, then their validation and test photos.
cd "$(dirname "$0")/.."
L=../new_outputs/score_variants/logs
PY="conda run -n thesisenv python -m blocking_study.score_variants"
export SV_THREADS=3 MPLCONFIGDIR=/private/tmp/thesis-mpl
echo "restart $(date)" >> $L/runner.log
{
for k in real_shadow real sim_blocked; do for h in BA72 BF39 AX39 AM38; do for p in 0 1 2; do echo "$h $k $p/3 train,val,test"; done; done; done
for h in BA72 BF39 AX39 AM38; do for p in 0 1 2; do echo "$h sim_clean $p/3 train"; done; done
for h in BA72 BF39 AX39 AM38; do for p in 0 1 2; do echo "$h sim_clean $p/3 train,val,test"; done; done
} | xargs -P 3 -L 1 sh -c "SV_CLEAN_SPLITS=\$3 $PY fit \$0 \$1 --part \$2 > $L/fit_\$0_\$1_\${2%/*}_\${3%%,*}.log 2>&1; echo \"fit \$0 \$1 \$2 \$3 exit \$? \$(date)\" >> $L/runner.log"
echo "all done $(date)" >> $L/runner.log
