#!/usr/bin/env bash
# Evaluate checkpoints on the Galar validation split and compute the metrics reported in the paper.
#
#   bash scripts/eval.sh <anomaly|section> [model ...]
#
# By default the released checkpoints are used: ${CHECKPOINT_ROOT}/<task>/<model>.pth
# Without model names, all 18 models are evaluated in sequence. Examples:
#   NPROC_PER_NODE=4 bash scripts/eval.sh anomaly                # all 18 models
#   NPROC_PER_NODE=4 bash scripts/eval.sh section resnet50 x3d_s
#
# Environment variables:
#   CHECKPOINT   checkpoint file to evaluate instead of the released one (single model only)
#   EVAL_ROOT    output directory (default ${OUTPUT_ROOT}/eval/<task>/<model>)
#   BOOTSTRAP    video-level bootstrap resamples for 95% CIs (default 0 = off)
#
# Outputs under EVAL_ROOT:
#   predictions/   frame-level prediction table
#   metrics/       anomaly: standard/standard_metrics.{json,csv}   (frame, event and video level)
#                  section: metrics.json, metrics_summary.csv      (frame, segment and boundary level)
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TASK="${1:-}"
check_task "${TASK}"
shift
MODELS=("$@")
if [[ "${#MODELS[@]}" -eq 0 ]]; then
  MODELS=("${ALL_MODELS[@]}")
fi
if [[ -n "${CHECKPOINT:-}" && "${#MODELS[@]}" -ne 1 ]]; then
  echo "CHECKPOINT can only be combined with exactly one model name." >&2
  exit 2
fi

BOOTSTRAP="${BOOTSTRAP:-0}"
VAL_SAMPLER_MODE="${VAL_SAMPLER_MODE:-distributed}"
# Segment and boundary metrics are computed on the predicted section sequence after a centred
# majority vote over this many frames; frame metrics always use the raw predictions.
SECTION_SMOOTH_WINDOW="${SECTION_SMOOTH_WINDOW:-50}"

cd "${PROJECT_ROOT}"
ensure_anchors "${TASK}"
ANCHOR_ROOT="${ANCHOR_BASE}/${TASK}"

for model in "${MODELS[@]}"; do
  read -r trainer config uses_clips < <(model_entry "${TASK}" "${model}")
  checkpoint="${CHECKPOINT:-${CHECKPOINT_ROOT}/${TASK}/${model}.pth}"
  eval_root="${EVAL_ROOT:-${OUTPUT_ROOT}/eval/${TASK}/${model}}"
  run_id="${RUN_ID:-${TASK}_${model}}"
  if [[ ! -f "${checkpoint}" ]]; then
    echo "Checkpoint not found: ${checkpoint}" >&2
    exit 1
  fi

  eval_args=(--auto_input_image_size --max_open_archives "${MAX_OPEN_ARCHIVES}")
  if [[ "${uses_clips}" == "1" ]]; then
    eval_args+=(
      --temporal_storage context_block_wds
      --context_block_root "${GALARPACK_ROOT}/context_block_wds"
      --context_block_cache_size "${CONTEXT_BLOCK_CACHE_SIZE}"
    )
  fi

  echo "[eval] task=${TASK} model=${model} checkpoint=${checkpoint}"
  run_python_distributed "tools/pipeline/eval_galar_${trainer}.py" \
    --config "${config}" \
    --checkpoint "${checkpoint}" \
    --run_id "${run_id}" \
    --split val \
    --out_dir "${eval_root}/metrics" \
    --anchor_root "${ANCHOR_ROOT}" \
    --num_workers "${NUM_WORKERS}" \
    --val_sampler_mode "${VAL_SAMPLER_MODE}" \
    --save_predictions \
    "${eval_args[@]}"

  predictions="$(prediction_file "${eval_root}" "${trainer}" val)"
  if [[ ! -f "${predictions}" ]]; then
    echo "No prediction table found at ${predictions}" >&2
    exit 1
  fi

  if [[ "${TASK}" == "anomaly" ]]; then
    "${PYTHON}" tools/metrics/evaluate_galar_standard_metrics.py \
      --task corrected_anomaly_binary \
      --predictions "${predictions}" \
      --out_dir "${eval_root}/metrics/standard" \
      --threshold_policy max_f1 \
      --video_aggregation max \
      --bootstrap "${BOOTSTRAP}"
  else
    "${PYTHON}" tools/metrics/evaluate_galar_section_metrics.py \
      --predictions "${predictions}" \
      --out_dir "${eval_root}/metrics" \
      --smooth_window "${SECTION_SMOOTH_WINDOW}" \
      --boundary_iou_threshold 0.5 \
      --boundary_tolerance_frames 100 \
      --bootstrap "${BOOTSTRAP}" \
      --seed "${SEED}"
  fi
  echo "[eval] done: ${eval_root}/metrics"
done
