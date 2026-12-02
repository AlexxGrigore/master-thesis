#!/bin/zsh
# BE35 synthetic datasets for the core-cut test (no training).
# Same settings as BF39/AX39/AM38 (5 draws, no aimed-elsewhere world), but the random-tilt
# blocked set is 90 % of the photos (p90), matching BA72's set used in the core test.
# Step 1 (screen_blockers.py BE35) runs before this script.
set -e
cd "$(dirname "$0")"
export BLOCKMIX_HID=BE35 BLOCKMIX_TAG=be35_hr HR_N_DRAWS=5 HR_SHARES=90 HR_NO_AIM=1
export MPLCONFIGDIR=/private/tmp/thesis-mpl
LOG=../../../outputs/new_mapping_function/be35_prep
export HR_LOG_DIR=$LOG
echo "STEP setup_all $(date)" >> $LOG/chain.log
python hr_draft_ba72.py setup_all > $LOG/setup.log 2>&1
echo "STEP prep_all $(date)" >> $LOG/chain.log
python hr_draft_ba72.py prep_all > $LOG/prepall.log 2>&1
echo "STEP max prep_all $(date)" >> $LOG/chain.log
python max_block.py prep_all > $LOG/max_prepall.log 2>&1
echo "CHAIN DONE $(date)" >> $LOG/chain.log
