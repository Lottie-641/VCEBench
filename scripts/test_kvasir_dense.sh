#!/usr/bin/env bash
# Held-out test: apply anomaly models to the densely annotated Kvasir-Capsule examinations.
#
#   bash scripts/test_kvasir_dense.sh [model ...]
#
# Models are evaluated without fine-tuning, at the frame threshold selected on the Galar validation
# split. By default the released checkpoints and their thresholds (model_zoo.csv) are used.
# Without model names, all 18 models are evaluated in sequence. Example:
#   NPROC_PER_NODE=4 bash scripts/test_kvasir_dense.sh resnet50 x3d_s
#
# To test your own checkpoint (single model only):
#   CHECKPOINT=outputs/anomaly/<run_id>/checkpoints/best_primary.pth \
#   VAL_METRICS=outputs/anomaly/<run_id>/metrics/standard/standard_metrics.json \
#   bash scripts/test_kvasir_dense.sh resnet50
#
# Outputs: ${OUTPUT_ROOT}/test_kvasir_dense/<model>/{predictions,metrics/test_metrics.{json,csv}}
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

MODELS=("$@")
if [[ "${#MODELS[@]}" -eq 0 ]]; then
  MODELS=("${ALL_MODELS[@]}")
fi
if [[ -n "${CHECKPOINT:-}" && "${#MODELS[@]}" -ne 1 ]]; then
  echo "CHECKPOINT can only be combined with exactly one model name." >&2
  exit 2
fi
if [[ -n "${CHECKPOINT:-}" && -z "${VAL_METRICS:-}" && -z "${THRESHOLD:-}" ]]; then
  echo "A custom CHECKPOINT needs VAL_METRICS (its Galar validation standard_metrics.json) or THRESHOLD." >&2
  exit 2
fi

MODEL_ZOO="${MODEL_ZOO:-${CHECKPOINT_ROOT}/model_zoo.csv}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
ANCHOR_ROOT="${ANCHOR_BASE}/kvasir_dense_test"

cd "${PROJECT_ROOT}"
if [[ ! -f "${ANCHOR_ROOT}/val_anchors.csv" ]]; then
  "${PYTHON}" tools/data/build_kvasir_dense_anchors.py --test_root "${KVASIR_TEST_ROOT}" --out_dir "${ANCHOR_ROOT}"
fi

# frozen_threshold <model>: Galar-validation max-F1 frame threshold of the model under test.
frozen_threshold() {
  if [[ -n "${THRESHOLD:-}" ]]; then
    echo "${THRESHOLD}"
  elif [[ -n "${VAL_METRICS:-}" ]]; then
    "${PYTHON}" -c 'import json, sys; print(repr(float(json.load(open(sys.argv[1]))["labels"]["corrected_anomaly"]["frame"]["threshold"])))' "${VAL_METRICS}"
  else
    "${PYTHON}" - "${MODEL_ZOO}" "$1" <<'PY'
import csv
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["task"] == "anomaly" and r["model"] == sys.argv[2]]
if len(rows) != 1:
    raise SystemExit(f"No anomaly entry for {sys.argv[2]!r} in {sys.argv[1]}")
print(rows[0]["val_threshold"])
PY
  fi
}

for model in "${MODELS[@]}"; do
  read -r trainer config uses_clips < <(model_entry anomaly "${model}")
  checkpoint="${CHECKPOINT:-${CHECKPOINT_ROOT}/anomaly/${model}.pth}"
  out_root="${OUTPUT_ROOT}/test_kvasir_dense/${model}"
  if [[ ! -f "${checkpoint}" ]]; then
    echo "Checkpoint not found: ${checkpoint}" >&2
    exit 1
  fi
  threshold="$(frozen_threshold "${model}")"

  # The test frames are stored as individual JPEGs, so temporal models build their clips from
  # neighbouring frames of the same examination (stride 4, edge frames repeated).
  eval_args=(--temporal_storage frame --auto_input_image_size --eval_batch_size "${EVAL_BATCH_SIZE}")
  if [[ "${trainer}" == "2d" ]]; then
    eval_args+=(--no-full-frame-index)
  fi

  echo "[test] model=${model} checkpoint=${checkpoint} frozen_threshold=${threshold}"
  run_python_distributed "tools/pipeline/eval_galar_${trainer}.py" \
    --config "${config}" \
    --checkpoint "${checkpoint}" \
    --run_id "kvasir_dense_test_${model}" \
    --split val \
    --out_dir "${out_root}/runner_metrics" \
    --anchor_root "${ANCHOR_ROOT}" \
    --num_workers "${NUM_WORKERS}" \
    --val_sampler_mode distributed \
    --threshold "${threshold}" \
    --save_predictions \
    "${eval_args[@]}"

  predictions="$(prediction_file "${out_root}" "${trainer}" val)"
  "${PYTHON}" tools/metrics/evaluate_kvasir_dense_test.py \
    --predictions "${predictions}" \
    --labels "${KVASIR_TEST_ROOT}/labels/dense_anomaly_labels.csv" \
    --threshold "${threshold}" \
    --model "${model}" \
    --out_dir "${out_root}/metrics"
  echo "[test] done: ${out_root}/metrics/test_metrics.csv"
done
