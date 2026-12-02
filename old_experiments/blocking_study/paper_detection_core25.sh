#!/bin/zsh
# Paper detection rerun with the difference score (all four cuts kept, 25 % chosen): scoring only, no training.
# Draws 0-3. BA72: draw 0 imported from core_one_draw, draws 1-3 scored; shadows already exist (core_injected_draws).
# BF39/AX39/AM38: only the unblocked test/val photos are missing. BE35 kept as is (not in the paper).
cd "$(dirname "$0")"
LOG=../../../new_outputs/realdata_controls/core_edge/gain/core_field
export CORE_DRAWS=0,1,2,3 CORE_NO_REPORT=1 MPLCONFIGDIR=/private/tmp/thesis-mpl
echo "PAPER RERUN START $(date)" >> $LOG/paper_rerun.log
CORE_NO_SHADOW=1 python gain_core_field.py run BA72 >> $LOG/paper_rerun.log 2>&1
python gain_core_field.py run BF39 AX39 AM38 >> $LOG/paper_rerun.log 2>&1
echo "PAPER RERUN DONE $(date)" >> $LOG/paper_rerun.log
