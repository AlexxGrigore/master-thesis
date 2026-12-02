#!/bin/zsh
set -e
LOG="/Users/alexandru/Master Thesis/master-thesis/new_outputs/BA72/modelall/run.log"
echo "FIT $(date)" >> "$LOG"
python modelall_ba72.py fit >> "$LOG" 2>&1
echo "PREP $(date)" >> "$LOG"
python modelall_ba72.py prep >> "$LOG" 2>&1
echo "TRAIN $(date)" >> "$LOG"
python modelall_ba72.py train >> "$LOG" 2>&1
echo "REPORT $(date)" >> "$LOG"
python modelall_ba72.py report >> "$LOG" 2>&1
echo "DONE $(date)" >> "$LOG"
