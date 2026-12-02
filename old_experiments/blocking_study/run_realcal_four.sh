#!/bin/zsh
LOG="/Users/alexandru/Master Thesis/master-thesis/new_outputs/realcal_four/run.log"
MLOG="/Users/alexandru/Master Thesis/master-thesis/new_outputs/BA72/modelall/run.log"
echo "WAIT for modelall hT $(date)" >> "$LOG"
until grep -q "DONE hT" "$MLOG"; do sleep 60; done
set -e
echo "FIT $(date)" >> "$LOG"
python realcal_four.py fit >> "$LOG" 2>&1
for h in BA72 BF39 AX39 AM38; do
  echo "PREP $h $(date)" >> "$LOG"
  BLOCKMIX_HID=$h BLOCKMIX_TAG=$(echo $h | tr A-Z a-z)_hr BLOCKMIX_SCREEN= HR_N_DRAWS=5 MPLCONFIGDIR=/private/tmp/thesis-mpl python realcal_four.py prep $h >> "$LOG" 2>&1
done
echo "RUN $(date)" >> "$LOG"
python realcal_four.py run >> "$LOG" 2>&1
echo "REPORT $(date)" >> "$LOG"
python realcal_four.py report >> "$LOG" 2>&1
echo "DONE $(date)" >> "$LOG"
