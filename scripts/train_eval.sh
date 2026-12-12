#!/usr/bin/env bash
# Train a model on the Galar training split, then evaluate its best checkpoint on the validation split.
#
#   bash scripts/train_eval.sh <anomaly|section> [model ...]
#
# Without model names, all 18 models are run in sequence. Examples:
#   NPROC_PER_NODE=4 bash scripts/train_eval.sh anomaly resnet50
#   NPROC_PER_NODE=4 bash scripts/train_eval.sh section tsm_resnet50 x3d_s
#
# Environment variables (see scripts/common.sh for paths):
#   NPROC_PER_NODE   GPUs to use (default 1; the paper runs use 4). The global batch size of 64 is
#                    split across GPUs, so the optimisation schedule does not depend on this value.
#   SEED             training seed (default 0)
#   AUTO_RESUME=1    resume from the latest checkpoint in the run directory
#   SKIP_TRAIN=1     skip training and only evaluate the best checkpoint of an existing run
#   BOOTSTRAP        video-level bootstrap resamples for 95% CIs (default 0 = off)
#
# Outputs: ${OUTPUT_ROOT}/<task>/<run_id>/{checkpoints,metrics,predictions}
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TASK="${1:-}"
check_task "${TASK}"
shift
MODELS=("$@")
if [[ "${#MODELS[@]}" -eq 0 ]]; then
  MODELS=("${ALL_MODELS[@]}")
fi

AUTO_RESUME="${AUTO_RESUME:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
BOOTSTRAP="${BOOTSTRAP:-0}"
# Training protocol of the paper: every training frame is visited exactly twice in a globally
# shuffled order (89,306 optimiser steps at batch size 64), with 16 evenly spaced validations.
SAMPLER_MODE="${SAMPLER_MODE:-global_shuffled_no_replacement}"
VAL_SAMPLER_MODE="${VAL_SAMPLER_MODE:-distributed}"
NUM_PASSES="${NUM_PASSES:-2}"

cd "${PROJECT_ROOT}"
ensure_anchors "${TASK}"
ANCHOR_ROOT="${ANCHOR_BASE}/${TASK}"

for model in "${MODELS[@]}"; do
  read -r trainer config uses_clips < <(model_entry "${TASK}" "${model}")
  run_id="$(basename "${config}" .py)_s${SEED}"
  run_dir="${OUTPUT_ROOT}/${TASK}/${run_id}"

  storage_args=(--auto_input_image_size --max_open_archives "${MAX_OPEN_ARCHIVES}")
  if [[ "${uses_clips}" == "1" ]]; then
    storage_args+=(
      --temporal_storage context_block_wds
      --context_block_root "${GALARPACK_ROOT}/context_block_wds"
      --context_block_cache_size "${CONTEXT_BLOCK_CACHE_SIZE}"
    )
  fi

  if [[ "${SKIP_TRAIN}" != "1" ]]; then
    train_args=(--sampler_mode "${SAMPLER_MODE}" --val_sampler_mode "${VAL_SAMPLER_MODE}" --num_passes "${NUM_PASSES}")
    if [[ "${AUTO_RESUME}" == "1" ]]; then
      train_args+=(--auto_resume)
    fi
    if [[ "${trainer}" == "2d" ]]; then
      train_args+=(--num_workers "${NUM_WORKERS}")
    else
      train_args+=(--debug-num-workers "${NUM_WORKERS}")
    fi
    echo "[train] task=${TASK} model=${model} run_dir=${run_dir}"
    run_python_distributed "tools/pipeline/train_galar_${trainer}.py" \
      --config "${config}" \
      --run_id "${run_id}" \
      --work_dir "${run_dir}" \
      --anchor_root "${ANCHOR_ROOT}" \
      --seed "${SEED}" \
      "${storage_args[@]}" \
      "${train_args[@]}"
  fi

  checkpoint="${run_dir}/checkpoints/best_primary.pth"
  if [[ ! -f "${checkpoint}" ]]; then
    echo "No best checkpoint at ${checkpoint}" >&2
    exit 1
  fi

  CHECKPOINT="${checkpoint}" EVAL_ROOT="${run_dir}" RUN_ID="${run_id}" BOOTSTRAP="${BOOTSTRAP}" \
    bash "${SCRIPTS_DIR}/eval.sh" "${TASK}" "${model}"
done
