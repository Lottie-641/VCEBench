#!/usr/bin/env bash
# Verify and extract a downloaded release package.
#
#   bash scripts/unpack.sh data        <folder with the VCEBench-Data archives>
#   bash scripts/unpack.sh checkpoints <VCEBench-Checkpoints.tar>
#
# data        -> ${DATA_ROOT}        (GalarPack/ and KvasirCapsule-DenseTest/)
# checkpoints -> ${CHECKPOINT_ROOT}  (anomaly/, section/, model_zoo.csv)
#
# Set ONLY to a pattern to extract part of the data package, for example
#   ONLY='galarpack_frame_wds_*'   image models only
#   ONLY='kvasir_*'                test set only
# The metadata archive is always extracted. Set SKIP_CHECKSUM=1 to skip the SHA-256 check.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

WHAT="${1:-}"
SOURCE="${2:-}"
if [[ -z "${WHAT}" || -z "${SOURCE}" ]]; then
  sed -n '2,14p' "${BASH_SOURCE[0]}" >&2
  exit 2
fi

case "${WHAT}" in
  data)
    if [[ ! -d "${SOURCE}" ]]; then
      echo "Not a directory: ${SOURCE}" >&2
      exit 1
    fi
    SOURCE="$(cd "${SOURCE}" && pwd)"
    pattern="${ONLY:-*}"
    archives=()
    if [[ -f "${SOURCE}/galarpack_metadata.tar.gz" ]]; then
      archives+=(galarpack_metadata.tar.gz)
    fi
    while IFS= read -r name; do
      if [[ "${name}" != galarpack_metadata.tar.gz ]]; then
        archives+=("${name}")
      fi
    done < <(find "${SOURCE}" -maxdepth 1 -type f \( -name '*.tar' -o -name '*.tar.gz' \) -name "${pattern}" -printf '%f\n' | sort)
    if [[ "${#archives[@]}" -eq 0 ]]; then
      echo "No archives found in ${SOURCE}" >&2
      exit 1
    fi
    if [[ "${SKIP_CHECKSUM:-0}" != "1" ]]; then
      echo "[unpack] verifying ${#archives[@]} archives"
      for name in "${archives[@]}"; do
        (cd "${SOURCE}" && grep -F "  ${name}" SHA256SUMS | sha256sum --check --quiet -) \
          || { echo "Checksum mismatch or missing entry: ${name}" >&2; exit 1; }
      done
    fi
    mkdir -p "${DATA_ROOT}"
    for name in "${archives[@]}"; do
      echo "[unpack] ${name}"
      tar --extract --file "${SOURCE}/${name}" --directory "${DATA_ROOT}"
    done
    echo "[unpack] data extracted to ${DATA_ROOT}"
    ;;
  checkpoints)
    if [[ ! -f "${SOURCE}" ]]; then
      echo "Not a file: ${SOURCE}" >&2
      exit 1
    fi
    if [[ "${SKIP_CHECKSUM:-0}" != "1" && -f "${SOURCE}.sha256" ]]; then
      (cd "$(dirname "${SOURCE}")" && sha256sum --check --quiet "$(basename "${SOURCE}").sha256")
    fi
    mkdir -p "${CHECKPOINT_ROOT}"
    tar --extract --file "${SOURCE}" --directory "${CHECKPOINT_ROOT}"
    if [[ -f "${CHECKPOINT_ROOT}/model_zoo.csv" ]]; then
      "${PYTHON}" - "${CHECKPOINT_ROOT}" <<'PY'
import csv
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
bad = 0
rows = list(csv.DictReader(open(root / "model_zoo.csv")))
for row in rows:
    path = root / row["checkpoint"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    if digest != row["sha256"]:
        bad += 1
        print(f"MISMATCH {row['checkpoint']}: {digest}")
print(f"[unpack] {len(rows) - bad} of {len(rows)} checkpoints match model_zoo.csv")
raise SystemExit(1 if bad else 0)
PY
    fi
    echo "[unpack] checkpoints extracted to ${CHECKPOINT_ROOT}"
    ;;
  *)
    echo "Unknown package '${WHAT}'. Use: data | checkpoints" >&2
    exit 2
    ;;
esac
