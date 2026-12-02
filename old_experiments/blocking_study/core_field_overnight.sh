#!/bin/zsh
# Overnight: core-cut test on BF39, AX39, AM38, BE35 (rendering and scoring only, no training).
# At most 3 processes at any time: waits for the BE35 dataset chain before starting.
cd "$(dirname "$0")"
LOG=../../../new_outputs/realdata_controls/core_edge/gain/core_field
mkdir -p $LOG
export MPLCONFIGDIR=/private/tmp/thesis-mpl HR_N_DRAWS=5 BLOCKMIX_SCREEN=
echo "START $(date)" >> $LOG/overnight.log

while pgrep -f be35_chain.sh > /dev/null; do sleep 60; done
HIDS=(BF39 AX39 AM38)
if grep -q "CHAIN DONE" ../../../outputs/new_mapping_function/be35_prep/chain.log; then
  HIDS+=(BE35)
  echo "BE35 datasets done $(date)" >> $LOG/overnight.log
else
  echo "BE35 dataset chain FAILED, BE35 skipped $(date)" >> $LOG/overnight.log
fi

# real-photo sets (3 at most in parallel)
for h in AX39 AM38 BE35; do
  [[ " ${HIDS[*]} " == *" $h "* ]] || continue
  l=${h:l}
  if [[ ! -f ../../../datasets/synthetic/${l}_hr_s0/real_photos/scores_val.json ]]; then
    BLOCKMIX_HID=$h BLOCKMIX_TAG=${l}_hr python real_on_paper_score.py one > $LOG/build_real_$h.log 2>&1 &
  fi
done
wait
echo "real photos built $(date)" >> $LOG/overnight.log

python gain_core_field.py run ${HIDS[@]} >> $LOG/overnight.log 2>&1
echo "OVERNIGHT DONE $(date)" >> $LOG/overnight.log
