#!/usr/bin/env bash
# Copy a finished run's metrics/config (not checkpoints) from Drive to ~/runs/<run_name>.
# DRIVE_RUNS defaults to the Google Drive for desktop path; set it if yours differs.
set -euo pipefail
RUN="${1:?usage: pull_run.sh <run_name>}"
DRIVE_RUNS="${DRIVE_RUNS:-$HOME/Library/CloudStorage/GoogleDrive-*/My Drive/thesis/runs}"
SRC=$(ls -d $DRIVE_RUNS 2>/dev/null | head -n1)/"$RUN"
DEST="${RUN_ROOT:-$HOME/runs}/$RUN"
mkdir -p "$DEST"
rsync -av --exclude '*.pt' --exclude '*.tmp' "$SRC/" "$DEST/"
