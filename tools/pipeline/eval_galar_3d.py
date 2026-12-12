#!/usr/bin/env python3
"""Evaluate trained Galar 3D MMAction2 models."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vcebench.datasets.galar_tasks import get_task_spec
from vcebench.metrics.galar_multilabel_metrics import compute_multilabel_frame_metrics
from vcebench.metrics.galar_video_metrics import (
    aggregate_probs_by_video,
    compute_video_binary_metrics,
    compute_video_multilabel_metrics,
)
from vcebench.metrics.io import write_metrics_csv
from vcebench.metrics.pathology_coarse_eval import (
    SOURCE_LABELS,
    normalize_prediction_df,
    write_metrics_outputs,
)
from vcebench.utils.eval_data import (
    extract_gt_label,
    gather_prediction_rows_across_ranks as _gather_prediction_rows_across_ranks,
    sample_metainfo as _sample_metainfo,
    to_float_vector as _to_float_vector,
)
from vcebench.utils.train_common import (
    as_numpy_1d as _to_numpy_1d,
    compute_model_complexity_3d_or_params as compute_model_complexity,
    get_dataset_cfg as _get_dataset_cfg,
    normalize_prob_vector as _normalize_score_vector,
    sample_get as _sample_get,
    scalar_to_int as _scalar_to_int,
    setup_rank_aware_logging,
    write_model_complexity,
)

from train_galar_3d import (
    _binary_positive_prob,
    _binary_sigmoid_enabled,
    _compute_frame_summary,
    _configure_model_for_task,
    _extract_sigmoid_binary_pred_and_target,
    _override_anchor_dataset_cfg,
    apply_cli_overrides,
    apply_global_batch_size,
    prepare_x3d_backbone_pretrained_checkpoint,
    register_mmaction_modules,
    resolve_anchor_data_paths,
    resolve_prepared_runtime_dir,
)
from vcebench.utils.runtime_data import load_prepared_galar_3d_info

LOGGER = logging.getLogger("eval_galar_3d")
SUPPORTED_TASK_TYPES = {"binary", "multiclass", "multilabel"}


def _complexity_input_shape(cfg: Any) -> Tuple[int, int, int, int]:
    clip_cfg = cfg.get("clip", {}) if isinstance(cfg.get("clip", {}), dict) else {}
    image_size = int(cfg.get("image_size", 224) or 224)
    return (
        3,
        int(cfg.get("clip_len", clip_cfg.get("clip_len", 8))),
        image_size,
        image_size,
    )


def _post_eval_metrics_hint(task_spec: Dict[str, Any]) -> str:
    labels = [str(x) for x in task_spec.get("label_names", [])]
    if task_spec.get("task_type") == "multiclass" and labels == [
        "mouth",
        "esophagus",
        "stomach",
        "small_intestine",
        "colon",
    ]:
        return "E9 section metrics are produced by tools/evaluate_galar_section_metrics.py."
    return "Standardized frame/event/video metrics are produced by tools/evaluate_galar_standard_metrics.py."


def _write_prediction_table(df: pd.DataFrame, parquet_path: Path) -> Path:
    """Write parquet when available; fall back to CSV if parquet engines are absent."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except ImportError as exc:
        csv_path = parquet_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        LOGGER.warning(
            "Parquet engine is unavailable (%s). Saved CSV predictions instead: %s",
            exc,
            csv_path,
        )
        return csv_path


def _cfg_nested(cfg: Any, *keys: str, default: Any = "") -> Any:
    cur = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _pathology_run_metadata(cfg: Any, args: argparse.Namespace, task_name: str) -> Dict[str, Any]:
    clip_cfg = cfg.get("clip", {}) if isinstance(cfg.get("clip", {}), dict) else {}
    sampler_cfg = cfg.get("sampler", {}) if isinstance(cfg.get("sampler", {}), dict) else {}
    pretraining = str(cfg.get("pretraining", "")).strip()
    if not pretraining:
        pretraining = str(_cfg_nested(cfg, "model", "backbone", "init_cfg", "checkpoint", default="")).strip()
    if not pretraining:
        pretraining = str(_cfg_nested(cfg, "model", "backbone", "pretrained", default="")).strip()
    return {
        "run_id": str(args.run_id),
        "dataset": "galar3d",
        "model_name": str(args.run_id),
        "input_type": str(cfg.get("model_class", "class3_3d_video")),
        "pretraining": pretraining,
        "sampler": str(sampler_cfg.get("mode", cfg.get("sampler_mode", "random"))),
        "loss": str(_cfg_nested(cfg, "model", "cls_head", "loss_cls", "type", default="BCEWithLogitsLoss")),
        "batch_size": int(cfg.get("train_dataloader", {}).get("batch_size", 0)),
        "total_steps": int(cfg.get("total_steps", 0) or 0),
        "clip_length": int(cfg.get("clip_len", clip_cfg.get("clip_len", 8))),
        "clip_stride": int(cfg.get("temporal_stride", clip_cfg.get("temporal_stride", 1))),
        "clip_order": str(cfg.get("clip_order", clip_cfg.get("clip_order", "normal"))),
        "relative_offsets": (
            [int(v) for v in cfg.get("relative_offsets")] if cfg.get("relative_offsets", None) is not None else None
        ),
        "task_name": str(task_name),
    }


def setup_logging() -> None:
    setup_rank_aware_logging("eval_galar_3d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Galar 3D model from checkpoint.")
    parser.add_argument("--config", type=Path, required=True, help="MMAction2 config file.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint to evaluate.")
    parser.add_argument("--run_id", type=str, required=True, help="Run identifier.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Metrics output directory.")
    parser.add_argument(
        "--runtime_dir",
        type=Path,
        default=None,
        help="Prepared runtime directory. If omitted, resolve from official_task/split under runtime_root.",
    )
    parser.add_argument(
        "--runtime_root",
        type=Path,
        default=Path("manifests/runtime/galar"),
        help="Runtime root used when --runtime_dir is omitted.",
    )
    parser.add_argument(
        "--anchor_root",
        type=Path,
        default=None,
        help="Anchor split directory containing train_anchors.csv/val_anchors.csv/test_anchors.csv.",
    )
    parser.add_argument("--train_anchors", type=Path, default=None, help="Optional train anchor CSV override.")
    parser.add_argument("--val_anchors", type=Path, default=None, help="Optional val anchor CSV override.")
    parser.add_argument("--test_anchors", type=Path, default=None, help="Optional test anchor CSV override.")
    parser.add_argument("--train_frame_index", type=Path, default=None, help="Optional train full-frame index CSV.")
    parser.add_argument("--val_frame_index", type=Path, default=None, help="Optional val full-frame index CSV.")
    parser.add_argument("--test_frame_index", type=Path, default=None, help="Optional test full-frame index CSV.")
    parser.add_argument(
        "--frames_root",
        type=Path,
        default=None,
        help="Optional raw Galar frame/tar root used when frame_index stores relative frame refs.",
    )
    parser.add_argument(
        "--context_block_root",
        type=Path,
        default=None,
        help="Root directory containing context_block_wds/{train,val} tar shards.",
    )
    parser.add_argument(
        "--context_block_cache_size",
        type=int,
        default=None,
        help="Maximum decoded context blocks cached per dataset worker for context_block_wds.",
    )
    parser.add_argument(
        "--max_open_archives",
        type=int,
        default=None,
        help="Per-worker LRU size for open+indexed tar shards. Must span the shard working set or "
             "a globally shuffled sampler thrashes it (rebuilding one shard index costs ~0.25 s).",
    )
    parser.add_argument(
        "--temporal_storage",
        type=str,
        default=None,
        choices=["frame", "frame_wds", "context_block_wds"],
        help="Temporal clip storage backend override for anchor datasets.",
    )
    parser.add_argument(
        "--input_already_image_size",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether loaded images are already image_size x image_size.",
    )
    parser.add_argument(
        "--auto_input_image_size",
        action="store_true",
        help="Sample a few loaded images and skip resize only when they are already image_size x image_size.",
    )
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Eval split.")
    parser.add_argument(
        "--clip_order",
        type=str,
        default=None,
        choices=["normal", "static", "shuffled", "reversed"],
        help="Optional pathology anchor clip perturbation for temporal ablations.",
    )
    parser.add_argument(
        "--relative_offsets",
        type=str,
        default=None,
        help="Comma-separated clip offsets (stored-frame units, exactly one 0 marking the anchor), e.g. "
             "'-28,-24,-20,-16,-12,-8,-4,0' for a past-only window. Context-block storage only; overrides "
             "clip_len/temporal_stride offsets.",
    )
    parser.add_argument(
        "--aggregation",
        type=str,
        default="mean",
        help="Video-level aggregation strategy: mean | max | topk_mean[:k].",
    )
    parser.add_argument(
        "--val_sampler_mode",
        type=str,
        default=None,
        choices=["auto", "default", "distributed", "none", "shard_contiguous", "shard_contiguous_distributed", "tar_contiguous"],
        help=(
            "Optional validation sampler mode. 'distributed' keeps the default "
            "MMEngine distributed evaluation sampler; shard-contiguous modes are "
            "reserved for tar-local validation."
        ),
    )
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold override.")
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="Also save parquet under outputs/<run_id>/predictions.",
    )
    parser.add_argument("--batch_size", type=int, default=None, help="Optional eval dataloader batch size override.")
    parser.add_argument("--eval_batch_size", type=int, default=None, help="Optional eval dataloader batch size override.")
    parser.add_argument(
        "--max_eval_batches",
        type=int,
        default=None,
        help="Optional cap on evaluation batches for timing/profiling runs.",
    )
    parser.add_argument(
        "--data_only_benchmark",
        action="store_true",
        help=(
            "Benchmark validation dataloader throughput only. This iterates dataset "
            "lookup, I/O, decode, transforms, and collation, but skips checkpoint "
            "loading, model forward, prediction writing, and metric computation."
        ),
    )
    parser.add_argument(
        "--data_warmup_batches",
        type=int,
        default=50,
        help="Number of dataloader batches to discard before data-only timing.",
    )
    parser.add_argument(
        "--data_timed_batches",
        type=int,
        default=None,
        help="Number of dataloader batches to time for --data_only_benchmark.",
    )
    parser.add_argument("--num_workers", type=int, default=None, help="Optional eval dataloader num_workers override.")
    parser.add_argument("--task_name", type=str, default=None, help="Optional task override.")
    parser.add_argument("--official_task", type=str, default=None, help="Optional official split task override.")
    parser.add_argument("--official_split", type=str, default=None, help="Optional official split id override.")
    parser.add_argument("--splits_root", type=Path, default=None, help="Optional splits root override.")
    parser.add_argument("--frame_manifest", type=Path, default=None, help="Optional frame manifest override.")
    parser.add_argument(
        "--validate_disjoint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional official split disjointness validation override.",
    )
    parser.add_argument(
        "--allow-task-split-mismatch",
        action="store_true",
        help="Allow task_name and official_splits.task mismatch (debug only).",
    )
    return parser.parse_args()


def _apply_eval_loader_overrides(cfg: Any, args: argparse.Namespace) -> None:
    batch_size = getattr(args, "eval_batch_size", None)
    if batch_size is None:
        batch_size = getattr(args, "batch_size", None)
    num_workers = getattr(args, "num_workers", None)
    if batch_size is None and num_workers is None:
        return
    for loader_key in ("val_dataloader", "test_dataloader"):
        loader_cfg = cfg.get(loader_key, None)
        if not isinstance(loader_cfg, dict):
            continue
        if batch_size is not None:
            loader_cfg["batch_size"] = int(batch_size)
        if num_workers is not None:
            loader_cfg["num_workers"] = int(num_workers)


def extract_gt_multilabel(*samples: Any, expected_dim: int) -> Optional[np.ndarray]:
    for sample in samples:
        value = _sample_get(sample, "gt_label")
        vec = _to_float_vector(value)
        if vec is not None and vec.size == int(expected_dim):
            return (vec > 0).astype(float)

        meta = _sample_metainfo(sample)
        vec = _to_float_vector(meta.get("task_target"))
        if vec is not None and vec.size == int(expected_dim):
            return (vec > 0).astype(float)

    return None


def _normalize_multilabel_score_vector(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=float).reshape(-1)
    if score.size == 0:
        raise ValueError("Empty multilabel score vector.")
    if np.all(score >= 0.0) and np.all(score <= 1.0):
        return score
    return 1.0 / (1.0 + np.exp(-score))


def _extract_score(out_sample: Any, *, task_type: str) -> np.ndarray:
    pred_score = _sample_get(out_sample, "pred_score")
    if pred_score is None:
        pred_score = _sample_get(out_sample, "score")
    if pred_score is None and hasattr(out_sample, "to_dict"):
        maybe = out_sample.to_dict()
        if isinstance(maybe, dict):
            pred_score = maybe.get("pred_score", maybe.get("score"))
    if pred_score is None:
        raise RuntimeError("Model output is missing pred_score/score.")
    score = _to_numpy_1d(pred_score)
    if str(task_type) == "multilabel":
        return _normalize_multilabel_score_vector(score)
    return _normalize_score_vector(score)


def _extract_binary_score(out_sample: Any, *, sigmoid: bool) -> np.ndarray:
    pred_score = _sample_get(out_sample, "pred_score")
    if pred_score is None:
        pred_score = _sample_get(out_sample, "score")
    if pred_score is None and hasattr(out_sample, "to_dict"):
        maybe = out_sample.to_dict()
        if isinstance(maybe, dict):
            pred_score = maybe.get("pred_score", maybe.get("score"))
    if pred_score is None:
        raise RuntimeError("Model output is missing pred_score/score.")
    score = _to_numpy_1d(pred_score).astype(float)
    if sigmoid:
        # The single-output head returns a logit.
        raw = float(score.reshape(-1)[0])
        prob = float(1.0 / (1.0 + np.exp(-raw)))
        return np.asarray([prob], dtype=float)
    return _normalize_score_vector(score)


def _extract_raw_score(out_sample: Any) -> np.ndarray:
    pred_score = _sample_get(out_sample, "pred_score")
    if pred_score is None:
        pred_score = _sample_get(out_sample, "score")
    if pred_score is None and hasattr(out_sample, "to_dict"):
        maybe = out_sample.to_dict()
        if isinstance(maybe, dict):
            pred_score = maybe.get("pred_score", maybe.get("score"))
    if pred_score is None:
        raise RuntimeError("Model output is missing pred_score/score.")
    return _to_numpy_1d(pred_score).astype(float)


def _prob_to_logit(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(prob, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(clipped / (1.0 - clipped))


def _merged_sample_meta(*samples: Any) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for sample in samples:
        meta = _sample_metainfo(sample)
        if isinstance(meta, dict):
            merged.update(meta)
    return merged


def _extract_sample_meta(out_sample: Any, src_sample: Any) -> Tuple[str, str, int]:
    for sample in (out_sample, src_sample):
        meta = _sample_metainfo(sample)
        if not meta:
            continue
        study_id = str(meta.get("study_id", "")).strip()
        sample_id = str(meta.get("sample_id", "")).strip()
        anchor_idx = _scalar_to_int(meta.get("anchor_idx"))
        frame_idx = _scalar_to_int(meta.get("frame_idx"))
        if study_id and sample_id and anchor_idx is not None:
            return sample_id, study_id, int(anchor_idx)
        if study_id and frame_idx is not None:
            anchor = int(anchor_idx) if anchor_idx is not None else int(frame_idx)
            sample = sample_id if sample_id else f"{study_id}/frame_{anchor:06d}"
            return sample, study_id, anchor

    for sample in (out_sample, src_sample):
        sample_id = _sample_get(sample, "sample_id")
        if isinstance(sample_id, str) and sample_id:
            parts = sample_id.replace("\\", "/").split("/")
            study_id = parts[0]
            anchor = 0
            if len(parts) > 1:
                digits = "".join(ch for ch in parts[-1] if ch.isdigit())
                if digits:
                    anchor = int(digits)
            return sample_id, study_id, anchor

    raise RuntimeError("Failed to extract sample_id/study_id/anchor_idx from prediction outputs.")


def _override_eval_dataset_cfg(
    cfg: Any,
    *,
    subset: str,
    clip_csv: Path,
    frame_csv: Path,
    task_name: str,
) -> None:
    dataloader_cfg = cfg.get("val_dataloader")
    if dataloader_cfg is None:
        raise KeyError("Config missing 'val_dataloader'.")

    ds_cfg = _get_dataset_cfg(dataloader_cfg)
    ds_cfg["type"] = "Galar3DDataset"
    ds_cfg["manifest_csv"] = str(clip_csv.resolve())
    ds_cfg["full_frame_manifest_csv"] = str(frame_csv.resolve())
    ds_cfg["task_name"] = str(task_name)
    ds_cfg["clip_len"] = int(cfg.get("clip_len", cfg.get("clip", {}).get("clip_len", 8)))
    ds_cfg["temporal_stride"] = int(cfg.get("temporal_stride", cfg.get("clip", {}).get("temporal_stride", 1)))
    ds_cfg["pad_mode"] = str(cfg.get("pad_mode", cfg.get("clip", {}).get("pad_mode", "edge")))
    ds_cfg["split"] = str(subset)
    ds_cfg["output_mode"] = "mmaction"
    ds_cfg["image_size"] = int(cfg.get("image_size", 224))
    ds_cfg["resize_short"] = int(cfg.get("resize_short", 256))
    ds_cfg["pre_resized_input"] = bool(cfg.get("pre_resized_input", False))
    if cfg.get("input_already_image_size", None) is not None:
        ds_cfg["input_already_image_size"] = cfg.get("input_already_image_size")
    ds_cfg["normalize"] = bool(cfg.get("dataset_normalize", False))
    ds_cfg["validate_clip_labels"] = bool(cfg.get("validate_clip_labels", True))
    ds_cfg["validate_loaded_frames"] = bool(cfg.get("validate_loaded_frames", False))
    ds_cfg["validation_samples"] = int(cfg.get("validation_samples", 4))
    for obsolete in ("ann_file", "data_prefix", "pipeline", "filename_tmpl", "start_index", "test_mode"):
        ds_cfg.pop(obsolete, None)

    if cfg.val_dataloader.get("sampler") is None:
        cfg.val_dataloader["sampler"] = dict(type="DefaultSampler", shuffle=False)
    cfg.val_dataloader["sampler"]["shuffle"] = False
    cfg.val_dataloader["sampler"]["round_up"] = False


def _extract_batch_gt_labels(data_batch: Any, *, task_spec: Dict[str, Any]) -> List[Any]:
    samples: Sequence[Any] = []
    if isinstance(data_batch, dict):
        maybe = data_batch.get("data_samples")
        if isinstance(maybe, (list, tuple)):
            samples = maybe

    task_type = str(task_spec["task_type"])
    labels: List[Any] = []
    for sample in samples:
        if task_type == "multilabel":
            vec = extract_gt_multilabel(sample, expected_dim=int(len(task_spec["label_names"])))
            if vec is None:
                raise RuntimeError("Failed to read multilabel gt_target during eval preflight.")
            labels.append(vec.astype(float).reshape(-1))
        else:
            gt_label = getattr(sample, "gt_label", None)
            if gt_label is None:
                getter = getattr(sample, "get", None)
                if callable(getter):
                    gt_label = getter("gt_label")
            if gt_label is None:
                raise RuntimeError("Failed to read gt_label from data_samples during eval preflight.")
            if torch.is_tensor(gt_label):
                if gt_label.numel() == 0:
                    raise RuntimeError("Empty gt_label tensor in eval preflight batch.")
                labels.append(int(gt_label.reshape(-1)[0].item()))
            else:
                labels.append(int(gt_label))

    if not labels:
        raise RuntimeError("No gt labels found in eval preflight data batch.")
    return labels


def _infer_inputs_shape_ncthw(inputs: Any) -> Tuple[int, int, int, int, int]:
    """Infer logical (N,C,T,H,W) from mmengine eval batch `inputs`."""
    if torch.is_tensor(inputs):
        if inputs.ndim == 5:
            return tuple(int(x) for x in inputs.shape)
        if inputs.ndim == 6:
            n, s, c, t, h, w = [int(x) for x in inputs.shape]
            if s <= 0:
                raise RuntimeError(f"Invalid eval num_views dimension in inputs shape: {tuple(inputs.shape)}")
            return n * s, c, t, h, w
        raise RuntimeError(
            f"Expected eval inputs tensor shape (N,C,T,H,W) or (N,S,C,T,H,W), got {tuple(inputs.shape)}"
        )

    if isinstance(inputs, (list, tuple)):
        if not inputs:
            raise RuntimeError("Eval batch inputs list is empty.")

        if len(inputs) == 1 and torch.is_tensor(inputs[0]) and inputs[0].ndim == 5:
            return tuple(int(x) for x in inputs[0].shape)

        first = inputs[0]
        if not torch.is_tensor(first):
            raise RuntimeError(
                f"Eval batch inputs must be tensor or list[Tensor], got list[{type(first).__name__}]."
            )
        if first.ndim == 5:
            s, c, t, h, w = [int(x) for x in first.shape]
            if s <= 0:
                raise RuntimeError(
                    f"For list-form eval inputs with 5D samples, num_views must be > 0, got {tuple(first.shape)}."
                )
            for idx, sample in enumerate(inputs):
                if not torch.is_tensor(sample):
                    raise RuntimeError(f"Eval batch inputs[{idx}] is not a tensor: {type(sample).__name__}")
                if sample.ndim != 5:
                    raise RuntimeError(
                        f"Eval batch inputs[{idx}] must be 5D (S,C,T,H,W), got shape={tuple(sample.shape)}."
                    )
                if tuple(int(x) for x in sample.shape) != (s, c, t, h, w):
                    raise RuntimeError(
                        "Inconsistent per-sample eval input shapes in list-form batch: "
                        f"first={(s, c, t, h, w)}, sample[{idx}]={tuple(int(x) for x in sample.shape)}."
                    )
            return int(len(inputs)) * s, c, t, h, w

        if first.ndim != 4:
            raise RuntimeError(
                "For list-form eval inputs, each sample must be (C,T,H,W), "
                f"got first sample shape={tuple(first.shape)}."
            )

        c, t, h, w = [int(x) for x in first.shape]
        for idx, sample in enumerate(inputs):
            if not torch.is_tensor(sample):
                raise RuntimeError(f"Eval batch inputs[{idx}] is not a tensor: {type(sample).__name__}")
            if sample.ndim != 4:
                raise RuntimeError(
                    f"Eval batch inputs[{idx}] must be 4D (C,T,H,W), got shape={tuple(sample.shape)}."
                )
            if tuple(int(x) for x in sample.shape) != (c, t, h, w):
                raise RuntimeError(
                    "Inconsistent per-sample eval input shapes in list-form batch: "
                    f"first={(c, t, h, w)}, sample[{idx}]={tuple(int(x) for x in sample.shape)}."
                )
        return int(len(inputs)), c, t, h, w

    raise RuntimeError(
        f"Expected eval inputs as tensor or list/tuple, got {type(inputs).__name__}."
    )


def validate_eval_batch_io(
    runner: Any,
    *,
    task_spec: Dict[str, Any],
    num_classes: int,
    expected_clip_len: int,
) -> None:
    """Preflight validation for eval dataloader/model path."""
    dataloader_cfg = runner.cfg.get("val_dataloader")
    if dataloader_cfg is None:
        raise KeyError("Config missing val_dataloader for eval preflight.")

    dataloader = runner.build_dataloader(dataloader_cfg)
    try:
        data_batch = next(iter(dataloader))
    except StopIteration as exc:
        raise RuntimeError("Eval dataloader produced zero batches in preflight validation.") from exc

    if not isinstance(data_batch, dict) or "inputs" not in data_batch:
        raise RuntimeError("Eval preflight batch is invalid or missing inputs.")
    inputs = data_batch["inputs"]
    n, c, t, h, w = _infer_inputs_shape_ncthw(inputs)
    if t != int(expected_clip_len):
        raise RuntimeError(f"Eval preflight clip length mismatch: expected T={expected_clip_len}, got {t}")

    labels = _extract_batch_gt_labels(data_batch, task_spec=task_spec)
    task_type = str(task_spec["task_type"])
    binary_sigmoid = _binary_sigmoid_enabled(runner.cfg, task_spec)
    if task_type == "multilabel":
        expected_dim = int(len(task_spec["label_names"]))
        for label_vec in labels:
            vec = np.asarray(label_vec, dtype=float).reshape(-1)
            if vec.size != expected_dim:
                raise RuntimeError(
                    f"Eval preflight multilabel target size mismatch: expected={expected_dim}, got={vec.size}."
                )
            if not np.all(np.isfinite(vec)):
                raise RuntimeError("Eval preflight multilabel target has non-finite values.")
    elif binary_sigmoid:
        for label in labels:
            if int(label) not in {0, 1}:
                raise RuntimeError(f"Eval preflight binary sigmoid label must be 0/1, got {label}.")
    else:
        for label in labels:
            if label < 0 or label >= int(num_classes):
                raise RuntimeError(
                    f"Eval preflight label out of range: label={label}, num_classes={num_classes}."
                )

    model = runner.model
    was_training = model.training
    model.eval()
    with torch.no_grad():
        outputs = model.test_step(data_batch)
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        if len(outputs) != len(labels):
            raise RuntimeError(
                f"Eval preflight output size mismatch: outputs={len(outputs)}, labels={len(labels)}."
            )
        expected_out_dim = int(len(task_spec["label_names"])) if task_type == "multilabel" else 1 if binary_sigmoid else int(num_classes)
        for idx, out_sample in enumerate(outputs):
            score_vec = _extract_binary_score(out_sample, sigmoid=True) if binary_sigmoid else _extract_score(out_sample, task_type=task_type)
            out_dim = int(np.asarray(score_vec).reshape(-1).size)
            if out_dim != expected_out_dim:
                raise RuntimeError(
                    "Eval preflight output dimension mismatch: "
                    f"sample={idx}, got={out_dim}, expected={expected_out_dim}. "
                    "Check model cls_head.num_classes and task configuration."
                )
    if was_training:
        model.train()

    LOGGER.info(
        "Eval preflight passed: shape=(%d,%d,%d,%d,%d) task_type=%s batch=%d num_classes=%d",
        n,
        c,
        t,
        h,
        w,
        task_type,
        len(labels),
        int(num_classes),
    )


def _batch_sample_count(data_batch: Any) -> int:
    if isinstance(data_batch, dict):
        data_samples = data_batch.get("data_samples")
        if isinstance(data_samples, (list, tuple)):
            return int(len(data_samples))
        inputs = data_batch.get("inputs")
        if isinstance(inputs, torch.Tensor) and inputs.ndim > 0:
            return int(inputs.shape[0])
        if isinstance(inputs, (list, tuple)):
            return int(len(inputs))
    if isinstance(data_batch, (list, tuple)):
        return int(len(data_batch))
    return 1


def run_data_only_benchmark(
    *,
    runner: Any,
    args: argparse.Namespace,
    out_dir: Path,
    annotation_file: str,
) -> None:
    from mmengine.dist import get_rank, get_world_size, is_main_process

    dataloader_cfg = runner.cfg.get("val_dataloader")
    if dataloader_cfg is None:
        raise KeyError("Config is missing 'val_dataloader'.")

    dataloader = runner.build_dataloader(dataloader_cfg)
    sampler = getattr(dataloader, "sampler", None)
    batch_size = getattr(dataloader, "batch_size", None)
    num_workers = getattr(dataloader, "num_workers", None)
    dataset_len = len(getattr(dataloader, "dataset", []))
    warmup_batches = max(0, int(args.data_warmup_batches))
    timed_batches = int(args.data_timed_batches or args.max_eval_batches or 1000)
    if timed_batches <= 0:
        raise ValueError(f"--data_timed_batches must be positive, got {timed_batches}")

    iterator = iter(dataloader)
    fetch_times: List[float] = []
    timed_samples = 0
    total_seen = 0
    for batch_idx in range(1, warmup_batches + timed_batches + 1):
        fetch_start = time.perf_counter()
        try:
            data_batch = next(iterator)
        except StopIteration:
            break
        fetch_done = time.perf_counter()
        total_seen = batch_idx
        if batch_idx > warmup_batches:
            fetch_times.append(fetch_done - fetch_start)
            timed_samples += _batch_sample_count(data_batch)

    elapsed = float(sum(fetch_times))
    timed_count = int(len(fetch_times))
    result = {
        "run_id": args.run_id,
        "split": args.split,
        "annotation_file": str(annotation_file),
        "dataset_rows": int(dataset_len),
        "rank": int(get_rank()),
        "world_size": int(get_world_size()),
        "batch_size": int(batch_size) if batch_size is not None else None,
        "num_workers": int(num_workers) if num_workers is not None else None,
        "sampler": type(sampler).__name__ if sampler is not None else "None",
        "warmup_batches_requested": int(warmup_batches),
        "timed_batches_requested": int(timed_batches),
        "total_batches_seen": int(total_seen),
        "timed_batches": int(timed_count),
        "timed_samples": int(timed_samples),
        "data_wall_sec": elapsed,
        "data_batches_per_sec": float(timed_count / elapsed) if elapsed > 0 else float("nan"),
        "data_samples_per_sec": float(timed_samples / elapsed) if elapsed > 0 else float("nan"),
    }
    if is_main_process():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "data_pipeline_timing.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        pd.DataFrame([result]).to_csv(out_dir / "data_pipeline_timing.csv", index=False)
        LOGGER.info(
            "Data-only benchmark complete: batches=%d samples=%d elapsed_sec=%.3f batches_per_sec=%.4f",
            timed_count,
            timed_samples,
            elapsed,
            result["data_batches_per_sec"],
        )


def collect_predictions_distributed(
    runner: Any,
    checkpoint_path: Path,
    *,
    task_spec: Dict[str, Any],
    max_eval_batches: Optional[int] = None,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    from mmengine.dist import barrier, is_main_process
    from mmengine.runner.checkpoint import load_checkpoint

    dataloader_cfg = runner.cfg.get("val_dataloader")
    if dataloader_cfg is None:
        raise KeyError("Config is missing 'val_dataloader'.")

    model = runner.model
    LOGGER.info("Loading checkpoint for evaluation: %s", checkpoint_path)
    ckpt = load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    ckpt_meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    LOGGER.info("Checkpoint meta: %s", ckpt_meta)

    dataloader = runner.build_dataloader(dataloader_cfg)
    sampler = getattr(dataloader, "sampler", None)
    LOGGER.info(
        "Eval dataloader built: local_batches=%d sampler=%s batch_size=%s",
        len(dataloader),
        type(sampler).__name__ if sampler is not None else "None",
        getattr(dataloader, "batch_size", None),
    )

    local_rows: List[Dict[str, Any]] = []
    binary_sigmoid = _binary_sigmoid_enabled(runner.cfg, task_spec)
    model.eval()
    with torch.no_grad():
        for batch_idx, data_batch in enumerate(dataloader, start=1):
            outputs = model.test_step(data_batch)
            if not isinstance(outputs, (list, tuple)):
                outputs = [outputs]

            batch_samples: Sequence[Any] = []
            if isinstance(data_batch, dict):
                maybe_samples = data_batch.get("data_samples")
                if isinstance(maybe_samples, (list, tuple)):
                    batch_samples = maybe_samples

            for idx, out_sample in enumerate(outputs):
                src_sample = batch_samples[idx] if idx < len(batch_samples) else None
                sample_id, study_id, anchor_idx = _extract_sample_meta(out_sample, src_sample)
                if task_spec["task_type"] == "binary":
                    probs = _extract_binary_score(out_sample, sigmoid=binary_sigmoid)
                else:
                    probs = _extract_score(out_sample, task_type=str(task_spec["task_type"]))
                raw_score = _extract_raw_score(out_sample)
                row = {
                    "sample_id": sample_id,
                    "study_id": study_id,
                    "anchor_idx": int(anchor_idx),
                }

                if task_spec["task_type"] == "multilabel":
                    meta = _merged_sample_meta(out_sample, src_sample)
                    gt_vec = extract_gt_multilabel(
                        out_sample,
                        src_sample,
                        expected_dim=int(len(task_spec["label_names"])),
                    )
                    if gt_vec is None:
                        raise RuntimeError(
                            f"Could not extract multilabel target for sample='{sample_id}'."
                        )
                    target_vec = np.asarray(gt_vec, dtype=float).reshape(-1)
                    prob_vec = np.asarray(probs, dtype=float).reshape(-1)
                    raw_vec = np.asarray(raw_score, dtype=float).reshape(-1)
                    if raw_vec.size >= 2 and not (np.all(raw_vec >= 0.0) and np.all(raw_vec <= 1.0)):
                        logit_vec = raw_vec
                    else:
                        logit_vec = _prob_to_logit(prob_vec)
                    video_id = str(meta.get("video_id", study_id))
                    frame_idx = int(meta.get("frame_idx", anchor_idx))
                    path_value = str(meta.get("path", sample_id))
                    source_values = {
                        f"label_{source}": int(meta.get(source, 0))
                        for source in SOURCE_LABELS
                    }
                    row.update(
                        {
                            "target": target_vec.tolist(),
                            "probability": prob_vec.tolist(),
                            "video_id": video_id,
                            "frame_idx": frame_idx,
                            "path": path_value,
                            **source_values,
                            "y_blood_related": int(target_vec[0]) if target_vec.size > 0 else 0,
                            "y_nonblood": int(target_vec[1]) if target_vec.size > 1 else 0,
                            "y_abnormal_any": int(meta.get("y_abnormal_any", np.max(target_vec[:2]) if target_vec.size else 0)),
                            "logit_blood_related": float(logit_vec[0]) if logit_vec.size > 0 else float("nan"),
                            "logit_nonblood": float(logit_vec[1]) if logit_vec.size > 1 else float("nan"),
                            "p_blood_related": float(prob_vec[0]) if prob_vec.size > 0 else float("nan"),
                            "p_nonblood": float(prob_vec[1]) if prob_vec.size > 1 else float("nan"),
                            "p_abnormal_any": float(np.max(prob_vec[:2])) if prob_vec.size >= 2 else float("nan"),
                        }
                    )
                else:
                    meta = _merged_sample_meta(out_sample, src_sample)
                    if task_spec["task_type"] == "binary" and binary_sigmoid:
                        prob, gt_label = _extract_sigmoid_binary_pred_and_target(out_sample)
                        probs = np.asarray([prob], dtype=float)
                    else:
                        gt_label = extract_gt_label(out_sample, src_sample)
                    if gt_label is None:
                        raise RuntimeError(f"Could not extract gt_label for sample='{sample_id}'.")
                    pred_label = int(float(probs[0]) >= 0.5) if task_spec["task_type"] == "binary" and binary_sigmoid else int(np.argmax(probs))
                    pred_conf = float(probs[0]) if task_spec["task_type"] == "binary" and binary_sigmoid else float(np.max(probs))
                    row.update(
                        {
                            "gt_label": int(gt_label),
                            "pred_label": int(pred_label),
                            "pred_confidence": float(pred_conf),
                            "scores": probs.tolist(),
                            "target": [int(gt_label)],
                            "video_id": str(meta.get("video_id", study_id)),
                            "frame_idx": int(meta.get("frame_idx", anchor_idx)),
                            "path": str(meta.get("path", sample_id)),
                        }
                    )
                    if task_spec["task_type"] == "binary":
                        row["probability"] = float(probs[0]) if binary_sigmoid else float(_binary_positive_prob(probs))
                    else:
                        row["probability"] = probs.tolist()
                local_rows.append(row)

            if max_eval_batches is not None and batch_idx >= max_eval_batches:
                LOGGER.info(
                    "Stopping eval loop early after max_eval_batches=%d local batches.",
                    int(max_eval_batches),
                )
                break

    all_rows = _gather_prediction_rows_across_ranks(local_rows)
    if not is_main_process():
        barrier()
        return None, ckpt_meta

    if not all_rows:
        raise RuntimeError("No evaluation predictions were produced.")

    dedup: Dict[str, Dict[str, Any]] = {}
    for row in all_rows:
        dedup[str(row["sample_id"])] = row
    rows = [dedup[k] for k in sorted(dedup.keys())]
    df = pd.DataFrame(rows)

    barrier()
    return df, ckpt_meta


def _video_rows_for_multiclass(
    y_true_video: np.ndarray,
    y_prob_video: np.ndarray,
    label_names: List[str],
) -> List[Dict[str, Any]]:
    class_ids = list(range(y_prob_video.shape[1]))
    y_pred_video = np.argmax(y_prob_video, axis=1).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_video,
        y_pred_video,
        labels=class_ids,
        average=None,
        zero_division=0,
    )

    rows: List[Dict[str, Any]] = []
    for idx, class_name in enumerate(label_names):
        yt = (y_true_video == idx).astype(int)
        yp = (y_pred_video == idx).astype(int)
        tn_i, fp_i, fn_i, tp_i = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        spec_i = float(tn_i / (tn_i + fp_i)) if (tn_i + fp_i) > 0 else float("nan")
        rec_i = float(recall[idx]) if idx < len(recall) else float("nan")
        bal_i = (
            float(np.nanmean([spec_i, rec_i])) if np.isfinite(spec_i) or np.isfinite(rec_i) else float("nan")
        )
        try:
            auroc = float(roc_auc_score(yt, y_prob_video[:, idx])) if np.unique(yt).size >= 2 else float("nan")
        except ValueError:
            auroc = float("nan")
        try:
            auprc = float(average_precision_score(yt, y_prob_video[:, idx])) if np.sum(yt > 0) > 0 else float("nan")
        except ValueError:
            auprc = float("nan")
        rows.append(
            {
                "class_name": str(class_name),
                "support_frames": int(support[idx]) if idx < len(support) else 0,
                "precision": float(precision[idx]) if idx < len(precision) else float("nan"),
                "recall": float(recall[idx]) if idx < len(recall) else float("nan"),
                "f1": float(f1[idx]) if idx < len(f1) else float("nan"),
                "auroc": float(auroc),
                "balanced_acc": float(bal_i),
                "auprc": float(auprc),
            }
        )
    return rows


def compute_video_outputs(
    *,
    task_spec: Dict[str, Any],
    frame_df: pd.DataFrame,
    threshold: float,
    aggregation: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]:
    study_ids = frame_df["study_id"].astype(str).tolist()
    if task_spec["task_type"] == "multilabel":
        y_true = np.vstack([np.asarray(x, dtype=float) for x in frame_df["target"].tolist()])
    else:
        y_true = frame_df["gt_label"].to_numpy(dtype=int)

    if task_spec["task_type"] == "binary":
        y_prob = frame_df["probability"].to_numpy(dtype=float)
        agg = aggregate_probs_by_video(probs=y_prob.reshape(-1, 1), study_ids=study_ids, mode=aggregation)
        sorted_ids = sorted(agg.keys())
        y_prob_video = np.asarray([agg[sid][0] for sid in sorted_ids], dtype=float)

        y_true_video = []
        study_arr = np.asarray(study_ids, dtype=object)
        for sid in sorted_ids:
            mask = study_arr == sid
            y_true_video.append(int(np.max(y_true[mask])))
        y_true_video = np.asarray(y_true_video, dtype=int)

        video_df = pd.DataFrame(
            {
                "study_id": sorted_ids,
                "target": y_true_video.astype(int),
                "probability": y_prob_video.astype(float),
                "pred_label": (y_prob_video >= float(threshold)).astype(int),
            }
        )
        video_summary = compute_video_binary_metrics(
            y_true_video=y_true_video,
            y_prob_video=y_prob_video,
            threshold=threshold,
        )
        video_rows = [
            {
                "class_name": task_spec["label_names"][0],
                "support_frames": int(np.sum(y_true_video > 0)),
                "precision": float(video_summary.get("video_precision", np.nan)),
                "recall": float(video_summary.get("video_recall", np.nan)),
                "f1": float(video_summary.get("video_f1", np.nan)),
                "auroc": float(video_summary.get("video_auroc", np.nan)),
                "balanced_acc": float(video_summary.get("video_balanced_acc", np.nan)),
            }
        ]
        return video_df, video_summary, video_rows

    if task_spec["task_type"] == "multilabel":
        y_prob = np.vstack([np.asarray(x, dtype=float) for x in frame_df["probability"].tolist()])
        agg = aggregate_probs_by_video(probs=y_prob, study_ids=study_ids, mode=aggregation)
        sorted_ids = sorted(agg.keys())
        y_prob_video = np.vstack([agg[sid] for sid in sorted_ids])

        study_arr = np.asarray(study_ids, dtype=object)
        y_true_video = []
        for sid in sorted_ids:
            mask = study_arr == sid
            y_true_video.append(np.max(y_true[mask], axis=0))
        y_true_video = np.asarray(y_true_video, dtype=float)

        video_df = pd.DataFrame(
            {
                "study_id": sorted_ids,
                "target": [np.asarray(x, dtype=float).tolist() for x in y_true_video],
                "probability": [np.asarray(x, dtype=float).tolist() for x in y_prob_video],
                "pred_label": [
                    (np.asarray(x, dtype=float) >= float(threshold)).astype(int).tolist()
                    for x in y_prob_video
                ],
            }
        )
        video_summary = compute_video_multilabel_metrics(
            y_true_video=y_true_video,
            y_prob_video=y_prob_video,
            thresholds=float(threshold),
        )
        video_rows = video_summary.pop("video_per_class", [])
        return video_df, video_summary, video_rows

    # multiclass
    y_prob = np.vstack([np.asarray(x, dtype=float) for x in frame_df["scores"].tolist()])
    agg = aggregate_probs_by_video(probs=y_prob, study_ids=study_ids, mode=aggregation)
    sorted_ids = sorted(agg.keys())
    y_prob_video = np.vstack([agg[sid] for sid in sorted_ids])

    y_true_video = []
    study_arr = np.asarray(study_ids, dtype=object)
    for sid in sorted_ids:
        mask = study_arr == sid
        cls = y_true[mask]
        y_true_video.append(int(np.bincount(cls).argmax()) if cls.size > 0 else 0)
    y_true_video = np.asarray(y_true_video, dtype=int)

    video_df = pd.DataFrame(
        {
            "study_id": sorted_ids,
            "target": y_true_video.astype(int),
            "probability": [np.asarray(x, dtype=float).tolist() for x in y_prob_video],
            "pred_label": np.argmax(y_prob_video, axis=1).astype(int),
        }
    )

    frame_like = _compute_frame_summary(
        task_spec=task_spec,
        y_true=y_true_video,
        y_prob=y_prob_video,
        threshold=threshold,
    )
    video_summary: Dict[str, Any] = {}
    for key, value in frame_like.items():
        if key.startswith("frame_"):
            video_summary[key.replace("frame_", "video_")] = value
        elif key in {"threshold", "num_samples", "num_positive", "num_negative", "tp", "fp", "tn", "fn"}:
            video_summary[f"video_{key}"] = value
        else:
            video_summary[f"video_{key}"] = value
    video_rows = _video_rows_for_multiclass(
        y_true_video=y_true_video,
        y_prob_video=y_prob_video,
        label_names=[str(x) for x in task_spec["label_names"]],
    )
    return video_df, video_summary, video_rows


def main() -> int:
    args = parse_args()
    setup_logging()
    register_mmaction_modules()

    try:
        from mmengine.config import Config
        from mmengine.dist import barrier, is_main_process
        from mmengine.runner import Runner
    except ImportError as exc:
        raise RuntimeError("Missing dependency: mmengine (and mmaction2) are required.") from exc

    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    out_dir = args.out_dir.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config.fromfile(str(config_path))
    apply_cli_overrides(cfg, args)
    apply_global_batch_size(cfg)
    _apply_eval_loader_overrides(cfg, args)
    if args.clip_order is not None:
        cfg.clip_order = str(args.clip_order)
    if args.relative_offsets is not None:
        cfg.relative_offsets = [int(v) for v in str(args.relative_offsets).split(",") if v.strip()]

    task_name = str(cfg.get("task_name", "anomaly_binary"))
    task_spec = get_task_spec(task_name)
    if task_spec["task_type"] not in SUPPORTED_TASK_TYPES:
        raise NotImplementedError(
            "Galar 3D MMAction evaluation currently supports task types "
            f"{sorted(SUPPORTED_TASK_TYPES)}, got '{task_spec['task_type']}'."
        )
    _configure_model_for_task(cfg, task_spec)

    eval_subset = str(args.split).strip().lower()
    anchor_paths = resolve_anchor_data_paths(cfg, args, required_splits=(eval_subset,))
    runtime_dir = None
    if anchor_paths is not None:
        split_info = anchor_paths["splits"][eval_subset]
        _override_anchor_dataset_cfg(
            cfg,
            # Evaluate the requested split, but through the val_dataloader slot the runner reads.
            subset=eval_subset,
            dataloader_subset="val",
            anchor_csv=Path(split_info["anchors"]),
            frame_index_csv=Path(split_info["frame_index"]) if split_info.get("frame_index") is not None else None,
            frames_root=anchor_paths.get("frames_root"),
        )
    else:
        runtime_dir = resolve_prepared_runtime_dir(cfg, args)
        runtime_info = load_prepared_galar_3d_info(runtime_dir)
        eval_info = runtime_info[eval_subset]
        _override_eval_dataset_cfg(
            cfg,
            subset=eval_subset,
            clip_csv=eval_info["clip_csv"],
            frame_csv=eval_info["frame_csv"],
            task_name=task_name,
        )

    if cfg.get("default_hooks") is None:
        cfg.default_hooks = {}
    cfg.default_hooks["visualization"] = dict(type="VisualizationHook", enable=False)
    cfg.work_dir = str(out_dir.parent)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        cfg.launcher = "pytorch"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        cfg.launcher = "none"
    eval_device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    prepare_x3d_backbone_pretrained_checkpoint(cfg)
    LOGGER.info(
        "Distributed eval setup: world_size=%d local_rank=%d launcher=%s device=%s",
        world_size,
        local_rank,
        cfg.launcher,
        eval_device,
    )

    LOGGER.info("Building MMEngine runner for evaluation")
    if anchor_paths is not None:
        LOGGER.info("Anchor data root: %s", anchor_paths.get("root"))
    else:
        LOGGER.info("Prepared runtime directory: %s", runtime_dir)
    runner = Runner.from_cfg(cfg)

    if args.data_only_benchmark:
        if anchor_paths is not None:
            manifest_clip_csv = str(anchor_paths["splits"][eval_subset]["anchors"])
        else:
            manifest_clip_csv = str(eval_info["clip_csv"])
        run_data_only_benchmark(
            runner=runner,
            args=args,
            out_dir=out_dir,
            annotation_file=manifest_clip_csv,
        )
        barrier()
        return 0

    if is_main_process() and bool(cfg.get("compute_complexity", True)):
        LOGGER.info("Computing model complexity")
        complexity = compute_model_complexity(
            model=runner.model,
            input_shape=_complexity_input_shape(cfg),
        )
        write_model_complexity(out_dir, run_id=args.run_id, complexity=complexity)
        if complexity.get("complexity_status") == "params_only":
            LOGGER.warning(
                "Model FLOPs tracing failed; saved parameter-only complexity: params=%s error=%s",
                complexity["params_str"],
                complexity.get("flops_error", ""),
            )
        else:
            LOGGER.info(
                "Model complexity: params=%s flops=%s",
                complexity["params_str"],
                complexity["flops_str"],
            )
    barrier()
    num_classes = int(cfg.get("num_classes", 2 if task_spec["task_type"] == "binary" else len(task_spec["label_names"])))
    validate_eval_batch_io(
        runner=runner,
        task_spec=task_spec,
        num_classes=num_classes,
        expected_clip_len=int(cfg.get("clip_len", cfg.get("clip", {}).get("clip_len", 8))),
    )

    max_eval_batches = int(args.max_eval_batches) if args.max_eval_batches is not None else None
    if max_eval_batches is not None and max_eval_batches <= 0:
        raise ValueError(f"--max_eval_batches must be positive when provided, got {max_eval_batches}")

    pred_df, ckpt_meta = collect_predictions_distributed(
        runner=runner,
        checkpoint_path=checkpoint_path,
        task_spec=task_spec,
        max_eval_batches=max_eval_batches,
    )

    if is_main_process():
        if pred_df is None or len(pred_df) == 0:
            raise RuntimeError("No predictions collected on main process.")

        threshold = float(
            args.threshold
            if args.threshold is not None
            else cfg.get("metrics", {}).get("threshold", cfg.get("threshold", 0.5))
        )
        if task_spec["task_type"] == "binary":
            y_true = pred_df["gt_label"].to_numpy(dtype=int)
            y_prob = pred_df["probability"].to_numpy(dtype=float)
            frame_summary = _compute_frame_summary(
                task_spec=task_spec,
                y_true=y_true,
                y_prob=y_prob,
                threshold=threshold,
            )
            frame_rows = [
                {
                    "class_name": task_spec["label_names"][0],
                    "support_frames": int(np.sum(y_true > 0)),
                    "precision": float(frame_summary["frame_precision"]),
                    "recall": float(frame_summary["frame_recall"]),
                    "f1": float(frame_summary["frame_f1"]),
                    "auroc": float(frame_summary["frame_auroc"]),
                    "balanced_acc": float(frame_summary["frame_balanced_acc"]),
                }
            ]
        elif task_spec["task_type"] == "multiclass":
            y_true = pred_df["gt_label"].to_numpy(dtype=int)
            y_prob = np.vstack([np.asarray(x, dtype=float) for x in pred_df["scores"].tolist()])
            frame_summary = _compute_frame_summary(
                task_spec=task_spec,
                y_true=y_true,
                y_prob=y_prob,
                threshold=threshold,
            )
            frame_rows = _video_rows_for_multiclass(
                y_true_video=y_true,
                y_prob_video=y_prob,
                label_names=[str(x) for x in task_spec["label_names"]],
            )
        else:
            y_true = np.vstack([np.asarray(x, dtype=float) for x in pred_df["target"].tolist()])
            y_prob = np.vstack([np.asarray(x, dtype=float) for x in pred_df["probability"].tolist()])
            frame_summary = compute_multilabel_frame_metrics(
                y_true=y_true,
                y_prob=y_prob,
                thresholds=threshold,
                label_names=[str(x) for x in task_spec["label_names"]],
            )
            frame_rows = frame_summary.pop("per_class", [])
            pred_df = pred_df.copy()
            pred_df["pred_label"] = [
                (np.asarray(x, dtype=float) >= float(threshold)).astype(int).tolist()
                for x in pred_df["probability"].tolist()
            ]

        video_df, video_summary, video_rows = compute_video_outputs(
            task_spec=task_spec,
            frame_df=pred_df,
            threshold=threshold,
            aggregation=args.aggregation,
        )

        segment_split = f"{args.split}_segment"
        video_split = f"{args.split}_video"
        write_metrics_csv(
            output_dir=str(out_dir),
            run_id=args.run_id,
            dataset="galar3d",
            split=segment_split,
            summary_dict=frame_summary,
            per_class_rows=frame_rows,
        )
        write_metrics_csv(
            output_dir=str(out_dir),
            run_id=args.run_id,
            dataset="galar3d",
            split=video_split,
            summary_dict=video_summary,
            per_class_rows=video_rows,
        )

        segment_csv = out_dir / "segment_predictions.csv"
        pred_df.to_csv(segment_csv, index=False)

        video_csv = out_dir / "video_predictions.csv"
        video_df.to_csv(video_csv, index=False)

        if task_name == "pathology_coarse_mvp":
            pathology_pred_df = normalize_prediction_df(pred_df, split=args.split)
            pathology_pred_df.to_csv(out_dir / f"predictions_{args.split}.csv", index=False)
            write_metrics_outputs(
                out_dir=out_dir,
                run_metadata=_pathology_run_metadata(cfg, args, task_name),
            )

        if args.save_predictions:
            pred_dir = out_dir.parent / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            pred_path = pred_dir / f"galar3d_{args.split}_segments.parquet"
            written_path = _write_prediction_table(pred_df, pred_path)
            LOGGER.info("Saved segment predictions to %s", written_path)

        if anchor_paths is not None:
            manifest_clip_csv = str(anchor_paths["splits"][eval_subset]["anchors"])
            manifest_frame_csv = str(anchor_paths["splits"][eval_subset].get("frame_index") or "")
        else:
            manifest_clip_csv = str(eval_info["clip_csv"])
            manifest_frame_csv = str(eval_info["frame_csv"])

        manifest = {
            "run_id": args.run_id,
            "task_name": task_name,
            "task_type": task_spec["task_type"],
            "split": args.split,
            "max_eval_batches": max_eval_batches,
            "aggregation": args.aggregation,
            "threshold": float(threshold),
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_meta": ckpt_meta,
            "metrics_dir": str(out_dir),
            "runtime_clip_csv": manifest_clip_csv,
            "runtime_frame_csv": manifest_frame_csv,
            "num_segments": int(len(pred_df)),
            "num_videos": int(len(video_df)),
            "num_classes": int(num_classes),
            "segment_predictions_csv": str(segment_csv),
            "video_predictions_csv": str(video_csv),
        }
        manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
        (out_dir / "eval_manifest.json").write_text(manifest_text, encoding="utf-8")
        (out_dir / "eval_manifest_3d.json").write_text(manifest_text, encoding="utf-8")

        LOGGER.info("Wrote internal eval CSVs to %s. %s", out_dir, _post_eval_metrics_hint(task_spec))

    barrier()
    LOGGER.info("Completed 3D evaluation for run_id=%s", args.run_id)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        if not logging.getLogger().handlers:
            logging.basicConfig(
                level=logging.ERROR,
                format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            )
        LOGGER.exception("Fatal error in eval_galar_3d")
        raise
