#!/usr/bin/env bash
# Download a release package from Google Drive with gdown (pip install gdown).
#
#   bash scripts/download.sh data        [download_dir]
#   bash scripts/download.sh checkpoints [download_dir]
#
# The data package is a folder of archives; the checkpoint package is a single archive.
# Downloads go to downloads/ by default; an interrupted download continues when the command is
# repeated. Unpack the packages with scripts/unpack.sh.
# Google Drive limits how often a large file can be downloaded per day; if gdown reports a quota
# error, download the files with a browser (links in the README) and continue with scripts/unpack.sh.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

DATA_URL="https://drive.google.com/drive/folders/1yqYXF6i-nmdf0Bt0PF7wKWiWB2vkP31A"
CHECKPOINT_URL="https://drive.google.com/uc?id=1EUSoXisUZL9T40n2IEjP2DUAC4u6HcVI"

WHAT="${1:-}"
DOWNLOAD_DIR="${2:-${PROJECT_ROOT}/downloads}"
if [[ "${WHAT}" != data && "${WHAT}" != checkpoints ]]; then
  sed -n '2,11p' "${BASH_SOURCE[0]}" >&2
  exit 2
fi
if ! command -v gdown >/dev/null 2>&1; then
  echo "gdown is not installed. Run: pip install gdown" >&2
  exit 1
fi

mkdir -p "${DOWNLOAD_DIR}"
if [[ "${WHAT}" == data ]]; then
  target="${DOWNLOAD_DIR}/VCEBench-Data"
  folder_flag=()
  if gdown --help 2>&1 | grep -q -- "--folder"; then
    folder_flag=(--folder)
  fi
  gdown ${folder_flag[@]+"${folder_flag[@]}"} "${DATA_URL}" --output "${target}" --continue
else
  target="${DOWNLOAD_DIR}/VCEBench-Checkpoints.tar"
  gdown "${CHECKPOINT_URL}" --output "${target}" --continue
fi
echo "Next: bash scripts/unpack.sh ${WHAT} ${target}"
