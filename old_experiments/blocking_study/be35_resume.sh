#!/bin/zsh
# BE35 resume after the p50-only crash (fixed): waits for the other heliostats' scoring, then
# finishes BE35 prep (cached renders/scores), worst case, real photos, core-cut scoring. No training.
cd "$(dirname "$0")"
LOG=../../../outputs/new_mapping_function/be35_prep
CF=../../../new_outputs/realdata_controls/core_edge/gain/core_field
while pgrep -f core_field_overnight.sh > /dev/null; do sleep 60; done
export BLOCKMIX_HID=BE35 BLOCKMIX_TAG=be35_hr HR_N_DRAWS=5 HR_SHARES=90 HR_NO_AIM=1 HR_LOG_DIR=$LOG
export MPLCONFIGDIR=/private/tmp/thesis-mpl
echo "RESUME prep_all $(date)" >> $LOG/chain.log
python hr_draft_ba72.py prep_all > $LOG/prepall_resume.log 2>&1 || { echo "RESUME prep FAILED $(date)" >> $LOG/chain.log; exit 1; }
echo "RESUME max prep_all $(date)" >> $LOG/chain.log
python max_block.py prep_all > $LOG/max_prepall.log 2>&1 || { echo "RESUME max FAILED $(date)" >> $LOG/chain.log; exit 1; }
echo "CHAIN DONE $(date)" >> $LOG/chain.log
unset HR_SHARES HR_NO_AIM HR_LOG_DIR
export BLOCKMIX_SCREEN=
[[ -f ../../../datasets/synthetic/be35_hr_s0/real_photos/scores_val.json ]] || \
  python real_on_paper_score.py one > $CF/build_real_BE35.log 2>&1
python gain_core_field.py run BE35 >> $CF/overnight.log 2>&1
echo "BE35 DONE $(date)" >> $CF/overnight.log
