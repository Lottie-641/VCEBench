#!/usr/bin/env bash
# Build the anchor CSVs that training and evaluation read (about 3.6 GB per task, a few minutes).
#
#   bash scripts/prepare_anchors.sh [anomaly|section|all]
#
# The other scripts call this automatically when the anchors are missing. Re-run it with FORCE=1
# after moving the data directory, because anchors store absolute shard paths.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

WHICH="${1:-all}"
case "${WHICH}" in
  all) TASKS=(anomaly section) ;;
  anomaly|section) TASKS=("${WHICH}") ;;
  *) echo "Usage: $0 [anomaly|section|all]" >&2; exit 2 ;;
esac

cd "${PROJECT_ROOT}"
for task in "${TASKS[@]}"; do
  if [[ "${FORCE:-0}" == "1" ]]; then
    rm -f "${ANCHOR_BASE}/${task}"/{train,val}_anchors.csv
  fi
  ensure_anchors "${task}"
done
