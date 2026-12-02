#!/bin/bash
# Rerun of the centroid shift with off-plate renders skipped (first run: first_run_flawed/).
cd "$(dirname "$0")/.."
CL=../new_outputs/centroid_shift/logs
export CS_THREADS=3 MPLCONFIGDIR=/private/tmp/thesis-mpl
echo "rerun start $(date)" >> $CL/runner.log
cs() { conda run -n thesisenv --no-capture-output python -m blocking_study.centroid_shift run "$0" > ../new_outputs/centroid_shift/logs/$0.log 2>&1; echo "centroid $0 exit $? $(date)" >> ../new_outputs/centroid_shift/logs/runner.log; }
export -f cs
conda run -n thesisenv python -c "import blocking_study.centroid_shift as c; print('\n'.join(c.HIDS))" | xargs -P 3 -n 1 bash -c 'cs'
conda run -n thesisenv --no-capture-output python -m blocking_study.centroid_shift report > $CL/report.log 2>&1
echo "rerun all done exit $? $(date)" >> $CL/runner.log
