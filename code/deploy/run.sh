#!/bin/bash
# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
# Runs one stage in order, one job at a time. Stops at the first failure.
# usage: run.sh [1|2|3|4]   stage 1 (default) to stage 4. Each stage builds on the results of the one before
# Stages 2 to 4 need the original NIH images, and the VinDr-CXR and CheXpert Plus samples. The last two are restricted:
# run fetch_vindr and fetch_chexpert yourself first, with your own access.
# If BUCKET is set, results and logs are copied there after every job.
set -euo pipefail
export SALSA_ROOT="${SALSA_ROOT:-/opt/dlami/nvme/salsa}"
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../src"
PY="$SALSA_ROOT/venv/bin/python"
case "${1:-1}" in
  1) JOBS=(prepare phase0_networks dataset_check phase0_reader dev_learning
           main_exchange mechanism_hint second_hospital mechanism_learning
           dev_trained main_trained label_reference summary
           "second_hospital trained" cost cost_extra distil_needs) ;;
  2) JOBS=(diagnose large_images dataset_samples phase0_eyes phase0_whole dev_whole check_practice
           "main_exchange lean 3 4 5" main_whole check_targets outside
           "label_reference 3 4 5" "main_trained lean 3 4 5" summary_whole cost_whole) ;;
  3) JOBS=(confirm_practice confirm_targets confirm_outside "rounds train 2 3" "rounds test 1 2 3"
           "main_exchange lean 6 7 8" "main_whole 6 7 8" "label_reference 6 7 8" "main_trained lean 6 7 8" "distil_passes 6 7 8" summary_confirm) ;;
  4) JOBS=(gap_practice gap_fit "gap_targets measure 9 10 11" "gap_targets decide 9 10 11"
           "gap_targets measure 12 13 14" "gap_targets guarded 12 13 14"
           "main_exchange lean 9 10 11" "main_whole 9 10 11" "label_reference 9 10 11" "main_trained lean 9 10 11" "distil_passes 9 10 11"
           "two_teachers 9 10 11" summary_gap) ;;
  *) echo "unknown stage: $1"; exit 1 ;;
esac
"$PY" -m pytest -q salsa
for job in "${JOBS[@]}"; do
  echo "$(date -u +%FT%TZ) $job"
  # shellcheck disable=SC2086
  "$PY" -m experiments.$job > "$SALSA_ROOT/logs/${job// /_}.log" 2>&1
  if [ -n "${BUCKET:-}" ]; then
    aws s3 sync --quiet "$SALSA_ROOT/runs" "s3://$BUCKET/runs"
    aws s3 sync --quiet "$SALSA_ROOT/logs" "s3://$BUCKET/logs"
  fi
done
echo "all done"
