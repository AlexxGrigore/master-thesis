#!/bin/zsh
# Waits for the paper-detection scoring, then smoke-tests and runs the full-vs-core fit (BA72 synthetic).
cd "$(dirname "$0")"
while pgrep -f paper_detection_core25.sh > /dev/null; do sleep 60; done
echo "SMOKE $(date)" >> ../../../new_outputs/realdata_controls/core_edge/fit_core/run.log
python fit_core_compare.py smoke >> ../../../new_outputs/realdata_controls/core_edge/fit_core/run.log 2>&1 || { echo "SMOKE FAILED" >> ../../../new_outputs/realdata_controls/core_edge/fit_core/run.log; exit 1; }
echo "RUN $(date)" >> ../../../new_outputs/realdata_controls/core_edge/fit_core/run.log
python fit_core_compare.py run >> ../../../new_outputs/realdata_controls/core_edge/fit_core/run.log 2>&1
echo "FIT DONE $(date)" >> ../../../new_outputs/realdata_controls/core_edge/fit_core/run.log
