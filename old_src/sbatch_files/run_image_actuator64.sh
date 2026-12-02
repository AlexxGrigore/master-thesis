#!/bin/bash
#SBATCH --job-name=image_actuator64
#SBATCH --output=image_actuator64_%j.log
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# Usage: export THESIS_REPO=/absolute/repo ARTIST_SIF=/absolute/artist-local.sif
# sbatch src/sbatch_files/run_image_actuator64.sh projection
set -euo pipefail
: "${THESIS_REPO:?Set THESIS_REPO to the experiment repository on DAIC}"
: "${ARTIST_SIF:?Set ARTIST_SIF to the existing ARTIST container}"
LOSS="${1:-projection}"
case "$LOSS" in projection|centroid) ;; *) echo "Use projection or centroid"; exit 2;; esac
OUTPUT="${THESIS_REPO}/outputs/image_actuator_learning/${LOSS}_${SLURM_JOB_ID:-manual}"
cd "$THESIS_REPO/src"
apptainer exec --nv --bind /tudelft.net:/tudelft.net "$ARTIST_SIF" \
  python -m image_actuator_learning.main train --root "$THESIS_REPO" \
  --loss "$LOSS" --output "$OUTPUT" --device cuda
