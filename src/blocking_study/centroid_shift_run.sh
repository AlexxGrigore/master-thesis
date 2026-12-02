#!/bin/bash
# Queued after the twin run: twin figures, then the centroid-shift renders (3 processes), then the report.
cd "$(dirname "$0")/.."
L=../new_outputs/score_variants/logs
CL=../new_outputs/centroid_shift/logs
mkdir -p $CL
export CS_THREADS=3 MPLCONFIGDIR=/private/tmp/thesis-mpl
until grep -q "twin all done" $L/runner.log; do sleep 60; done
conda run -n thesisenv --no-capture-output python -m blocking_study.twin_shadow_compare > $L/twin_compare.log 2>&1
echo "twin compare exit $? $(date)" >> $L/runner.log
echo "centroid start $(date)" >> $CL/runner.log
cs() { conda run -n thesisenv --no-capture-output python -m blocking_study.centroid_shift run "$0" > ../new_outputs/centroid_shift/logs/$0.log 2>&1; echo "centroid $0 exit $? $(date)" >> ../new_outputs/centroid_shift/logs/runner.log; }
export -f cs
conda run -n thesisenv python -c "import blocking_study.centroid_shift as c; print('\n'.join(c.HIDS))" | xargs -P 3 -n 1 bash -c 'cs'
conda run -n thesisenv --no-capture-output python -m blocking_study.centroid_shift report > $CL/report.log 2>&1
echo "centroid all done exit $? $(date)" >> $CL/runner.log
