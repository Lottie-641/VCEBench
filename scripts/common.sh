#!/usr/bin/env bash
# Shared settings for the VCEBench scripts. Source this file; do not run it.
#
# Every variable below can be overridden from the environment, for example:
#   NPROC_PER_NODE=4 DATA_ROOT=/mnt/vcebench_data bash scripts/train_eval.sh anomaly resnet50

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"

PYTHON="${PYTHON:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"          # number of GPUs; the paper runs use 4
NUM_WORKERS="${NUM_WORKERS:-4}"                # dataloader workers per GPU process
SEED="${SEED:-0}"

DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
GALARPACK_ROOT="${GALARPACK_ROOT:-${DATA_ROOT}/GalarPack}"
KVASIR_TEST_ROOT="${KVASIR_TEST_ROOT:-${DATA_ROOT}/KvasirCapsule-DenseTest}"
ANCHOR_BASE="${ANCHOR_BASE:-${DATA_ROOT}/anchors}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${PROJECT_ROOT}/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"

# Per-worker LRU of open and indexed tar shards. It must cover the shard working set (698 frame
# shards, 351 context-block shards), otherwise the globally shuffled sampler keeps re-indexing
# shards and training becomes I/O-bound. It is an I/O cache only and changes no result.
MAX_OPEN_ARCHIVES="${MAX_OPEN_ARCHIVES:-700}"
CONTEXT_BLOCK_CACHE_SIZE="${CONTEXT_BLOCK_CACHE_SIZE:-16}"

# The 18 models of the paper, in table order.
CLASS1_MODELS=(mobilenetv4_small repvit_m1 vim_tiny resnet50 swin_tiny convnextv2_tiny dinov2_base dinov3_base)
CLASS2_MODELS=(tsm_resnet50 tdn_resnet50 swin_tiny_tcn)
CLASS3_MODELS=(x3d_s movinet_a0 videomamba_tiny slowfast_r50 video_swin_tiny uniformerv2_b videomaev2_b)
ALL_MODELS=("${CLASS1_MODELS[@]}" "${CLASS2_MODELS[@]}" "${CLASS3_MODELS[@]}")

# check_task <task>: accept the two benchmark tasks.
check_task() {
  case "${1:-}" in
    anomaly|section) ;;
    *) echo "Unknown task '${1:-}'. Use: anomaly | section" >&2; return 2 ;;
  esac
}

# task_internal_name <task>: task name used by the Python tools.
task_internal_name() {
  case "$1" in
    anomaly) echo "corrected_anomaly_binary" ;;
    section) echo "section" ;;
  esac
}

# model_entry <task> <model>: print "<trainer> <config> <uses_clips>".
#   trainer     2d = tools/pipeline/*_galar_2d.py (MMPretrain-style models)
#               3d = tools/pipeline/*_galar_3d.py (MMAction2 models)
#   uses_clips  1 for models that read 8-frame clips from context_block_wds
# The class1/class2/class3 token in a config name is the code path, not the paper class:
# UniFormerV2-B is a Class III model in the paper and its configs are named class2.
model_entry() {
  local task="$1" model="$2" prefix loss
  case "${task}" in
    anomaly) prefix="galar_corrected_anomaly"; loss="weighted_bce" ;;
    section) prefix="galar_section"; loss="ce" ;;
    *) echo "Unknown task '${task}'" >&2; return 2 ;;
  esac
  case "${model}" in
    resnet50|swin_tiny|convnextv2_tiny|mobilenetv4_small|repvit_m1|dinov2_base|dinov3_base|vim_tiny)
      echo "2d configs/mmpretrain/${prefix}_class1_${model}_224_${loss}.py 0" ;;
    tsm_resnet50|tdn_resnet50|swin_tiny_tcn|uniformerv2_b)
      echo "2d configs/mmpretrain/${prefix}_class2_${model}_8x4_224_${loss}.py 1" ;;
    slowfast_r50|video_swin_tiny|videomaev2_b|x3d_s|movinet_a0|videomamba_tiny)
      echo "3d configs/mmaction/${prefix}_class3_${model}_8x4_224_${loss}.py 1" ;;
    *)
      echo "Unknown model '${model}'. Available: ${ALL_MODELS[*]}" >&2
      return 2 ;;
  esac
}

# run_python_distributed <script> [args...]: one process per GPU when NPROC_PER_NODE > 1.
run_python_distributed() {
  if [[ "${NPROC_PER_NODE}" -gt 1 ]]; then
    "${TORCHRUN_BIN}" --standalone --nproc_per_node="${NPROC_PER_NODE}" "$@"
  else
    "${PYTHON}" "$@"
  fi
}

# ensure_anchors <task>: build the anchor CSVs for a task if they are missing.
ensure_anchors() {
  local task="$1" anchor_root="${ANCHOR_BASE}/$1"
  if [[ -f "${anchor_root}/train_anchors.csv" && -f "${anchor_root}/val_anchors.csv" ]]; then
    return 0
  fi
  echo "[data] Building ${task} anchors under ${anchor_root}"
  "${PYTHON}" "${PROJECT_ROOT}/tools/data/build_anchors.py" \
    --task "$(task_internal_name "${task}")" \
    --galarpack_root "${GALARPACK_ROOT}" \
    --out_dir "${anchor_root}"
}

# prediction_file <eval_root> <trainer> <split>: path of the saved frame-level prediction table.
prediction_file() {
  local eval_root="$1" trainer="$2" split="$3" base
  if [[ "${trainer}" == "2d" ]]; then
    base="${eval_root}/predictions/galar2d_${split}_frames"
  else
    base="${eval_root}/predictions/galar3d_${split}_segments"
  fi
  if [[ -f "${base}.parquet" ]]; then echo "${base}.parquet"; else echo "${base}.csv"; fi
}
