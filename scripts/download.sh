#!/usr/bin/env bash
# Download a release package from Google Drive with gdown (pip install gdown).
#
#   bash scripts/download.sh data        <google-drive-folder-url> [download_dir]
#   bash scripts/download.sh checkpoints <google-drive-file-url>   [download_dir]
#
# The data package is a folder of archives; the checkpoint package is a single archive.
# Downloads go to downloads/ by default. Unpack them with scripts/unpack.sh.
# Google Drive limits how often a large file can be downloaded per day; if gdown reports a quota
# error, download the files with a browser instead and continue with scripts/unpack.sh.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

WHAT="${1:-}"
URL="${2:-}"
DOWNLOAD_DIR="${3:-${PROJECT_ROOT}/downloads}"
if [[ -z "${WHAT}" || -z "${URL}" ]]; then
  sed -n '2,10p' "${BASH_SOURCE[0]}" >&2
  exit 2
fi
if ! command -v gdown >/dev/null 2>&1; then
  echo "gdown is not installed. Run: pip install gdown" >&2
  exit 1
fi

mkdir -p "${DOWNLOAD_DIR}"
case "${WHAT}" in
  data)
    gdown --folder "${URL}" --output "${DOWNLOAD_DIR}/VCEBench-Data" --continue
    echo "Next: bash scripts/unpack.sh data ${DOWNLOAD_DIR}/VCEBench-Data"
    ;;
  checkpoints)
    gdown "${URL}" --output "${DOWNLOAD_DIR}/VCEBench-Checkpoints.tar" --continue
    echo "Next: bash scripts/unpack.sh checkpoints ${DOWNLOAD_DIR}/VCEBench-Checkpoints.tar"
    ;;
  *)
    echo "Unknown package '${WHAT}'. Use: data | checkpoints" >&2
    exit 2
    ;;
esac
