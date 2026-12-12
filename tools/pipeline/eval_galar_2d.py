#!/usr/bin/env python3
"""Evaluate Galar 2D model from config + checkpoint."""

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
import torch.distributed as dist
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train_galar_2d import (
    apply_cli_overrides,
    build_frame_transform,
    build_anchor_2d_dataset,
    build_torchvision_2d_model,
    configure_model_for_task,
    dataloader_worker_kwargs,
    ensure_mmpretrain_registry_imports,
    load_config,
    resolve_anchor_data_paths,
    resolve_prepared_runtime_dir,
    sanitize_test_runtime_cfg,
    validate_task_support,
    _use_shard_contiguous_val_sampler,
)
from vcebench.datasets.galar_tasks import get_task_spec
from vcebench.datasets.galar_2d import Galar2DDataset
from vcebench.datasets.pathology_samplers import PathologyShardContiguousDistributedSampler
from vcebench.metrics.galar_binary_metrics import compute_binary_frame_metrics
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
    extract_img_path,
    gather_prediction_rows_across_ranks as _gather_prediction_rows_across_ranks,
    load_ann_label_map,
    normalize_rel_path,
)
from vcebench.utils.galar_schema import extract_frame_number_from_name
from vcebench.utils.runtime_data import load_prepared_galar_2d_subset
from vcebench.utils.train_common import (
    as_numpy_1d as _as_numpy_1d,
    get_dataset_cfg as _get_dataset_cfg,
    normalize_prob_vector as _normalize_prob_vector,
    sample_get as _sample_get,
    setup_rank_aware_logging,
)

LOGGER = logging.getLogger("eval_galar_2d")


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


def _container_value_at(value: Any, index: int, default: Any = "") -> Any:
    if value is None:
        return default
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.item()
        item = value[index]
        return item.item() if torch.is_tensor(item) and item.ndim == 0 else item
    if isinstance(value, np.ndarray):
        return value[index].item() if np.asarray(value[index]).ndim == 0 else value[index]
    if isinstance(value, (list, tuple)):
        return value[index] if index < len(value) else default
    return value


def _batch_value(batch: Dict[str, Any], key: str, index: int, default: Any = "") -> Any:
    if key in batch:
        return _container_value_at(batch.get(key), index, default)
    for meta_key in ("metadata", "meta"):
        meta = batch.get(meta_key)
        if isinstance(meta, dict) and key in meta:
            return _container_value_at(meta.get(key), index, default)
    return default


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
    loss_cfg = cfg.get("loss", None)
    if not isinstance(loss_cfg, dict):
        loss_cfg = cfg.get("model", {}).get("head", {}).get("loss", {})
    loss_name = str(loss_cfg.get("type", "BCEWithLogitsLoss")) if isinstance(loss_cfg, dict) else "BCEWithLogitsLoss"
    return {
        "run_id": str(args.run_id),
        "dataset": "galar2d",
        "model_name": str(args.run_id),
        "input_type": str(cfg.get("model_class", cfg.get("anchor_input_mode", "image"))),
        "pretraining": str(_cfg_nested(cfg, "model", "backbone", "init_cfg", "checkpoint", default="")),
        "sampler": str(sampler_cfg.get("mode", cfg.get("sampler_mode", "random"))),
        "loss": loss_name,
        "batch_size": int(cfg.get("train_dataloader", {}).get("batch_size", cfg.get("batch_size", 0))),
        "total_steps": int(cfg.get("total_steps", 0) or 0),
        "clip_length": int(cfg.get("clip_len", clip_cfg.get("clip_len", 1))),
        "clip_stride": int(cfg.get("temporal_stride", clip_cfg.get("temporal_stride", 1))),
        "clip_order": str(cfg.get("clip_order", clip_cfg.get("clip_order", "normal"))),
        "task_name": str(task_name),
    }


def setup_logging() -> None:
    setup_rank_aware_logging("eval_galar_2d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Galar 2D model from checkpoint.")
    parser.add_argument("--config", type=Path, required=True, help="MMPreTrain config file.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint to evaluate.")
    parser.add_argument("--run_id", type=str, required=True, help="Run identifier.")
    parser.add_argument("--task_name", type=str, default=None, help="Optional train task override.")
    parser.add_argument("--official_task", type=str, default=None, help="Optional official split task override.")
    parser.add_argument("--official_split", type=str, default=None, help="Optional official split id override.")
    parser.add_argument("--splits_root", type=Path, default=None, help="Optional splits root override.")
    parser.add_argument("--frame_manifest", type=Path, default=None, help="Optional frame manifest override.")
    parser.add_argument("--data_root", type=Path, default=None, help="Optional data root override.")
    parser.add_argument(
        "--validate_disjoint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional official split disjointness validation override.",
    )
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Eval split.")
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
        "--no-full-frame-index",
        action="store_true",
        help=(
            "Ignore frame-index paths inherited from the config and resolve temporal "
            "context directly from frames_root/<video_id>. Intended for external "
            "full-video-context evaluation."
        ),
    )
    parser.add_argument(
        "--frames_root",
        type=Path,
        default=None,
        help="Optional raw Galar frame/tar root used when anchor CSVs store relative frame refs.",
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
    parser.add_argument(
        "--clip_order",
        type=str,
        default=None,
        choices=["normal", "static", "shuffled", "reversed"],
        help="Optional pathology anchor clip perturbation for temporal ablations.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional threshold override (binary/multilabel).",
    )
    parser.add_argument(
        "--aggregation",
        type=str,
        default="mean",
        choices=["mean", "max", "topk_mean"],
        help="Video-level aggregation mode.",
    )
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="Also save frame/video prediction parquet files under outputs/<run_id>/predictions.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Optional per-process dataloader batch size override.",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Optional per-process val/test dataloader batch size override.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Optional per-process dataloader num_workers override.",
    )
    parser.add_argument(
        "--val_sampler_mode",
        type=str,
        default=None,
        help=(
            "Optional validation sampler override. Use distributed for DistributedSampler(shuffle=False), "
            "or shard_contiguous for tar-local validation."
        ),
    )
    parser.add_argument(
        "--positive_class_weight",
        type=float,
        default=None,
        help="Optional positive-class weight override for binary weighted CrossEntropyLoss.",
    )
    parser.add_argument(
        "--max_open_archives",
        type=int,
        default=None,
        help="Optional override for LoadGalarImageFromFile(max_open_archives=...).",
    )
    parser.add_argument(
        "--prefetch_factor",
        type=int,
        default=None,
        help="Optional dataloader prefetch_factor override.",
    )
    parser.add_argument(
        "--max_eval_batches",
        type=int,
        default=None,
        help="Optional cap on evaluation batches for timing/profiling runs.",
    )
    parser.add_argument(
        "--eval_log_interval",
        type=int,
        default=25,
        help="Log evaluation throughput every N local batches.",
    )
    parser.add_argument(
        "--timing_only",
        action="store_true",
        help="Run the eval loop for throughput timing only; skip prediction gather and metric writing.",
    )
    parser.add_argument(
        "--data_only_benchmark",
        action="store_true",
        help=(
            "Benchmark dataloader throughput only. This iterates dataset lookup, I/O, "
            "decode, transforms, and collation, but skips checkpoint loading, model "
            "forward, prediction writing, and metric computation."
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
    return parser.parse_args()


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _rank_world() -> Tuple[int, int]:
    if _is_distributed():
        return int(dist.get_rank()), int(dist.get_world_size())
    return 0, 1


def _batch_sample_count(batch: Any) -> int:
    if isinstance(batch, dict):
        inputs = batch.get("inputs")
        if isinstance(inputs, torch.Tensor) and inputs.ndim > 0:
            return int(inputs.shape[0])
        if isinstance(inputs, (list, tuple)):
            return int(len(inputs))
        for key in ("task_target", "gt_label", "data_samples", "study_id", "frame_idx"):
            value = batch.get(key)
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return int(value.shape[0])
            if isinstance(value, (list, tuple)):
                return int(len(value))
    if isinstance(batch, (list, tuple)):
        return int(len(batch))
    return 1


def _write_data_only_timing(
    *,
    out_dir: Path,
    args: argparse.Namespace,
    split_csv: Any,
    dataset_len: int,
    batch_size: int,
    num_workers: int,
    sampler: Any,
    dataloader: DataLoader,
    rank: int,
    world_size: int,
) -> None:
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
            batch = next(iterator)
        except StopIteration:
            break
        fetch_done = time.perf_counter()
        total_seen = batch_idx
        if batch_idx > warmup_batches:
            fetch_times.append(fetch_done - fetch_start)
            timed_samples += _batch_sample_count(batch)

    elapsed = float(sum(fetch_times))
    timed_count = int(len(fetch_times))
    result = {
        "run_id": args.run_id,
        "split": args.split,
        "annotation_file": str(split_csv),
        "dataset_rows": int(dataset_len),
        "rank": int(rank),
        "world_size": int(world_size),
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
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
    if rank == 0:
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


def _maybe_init_distributed() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return
    if dist.is_available() and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)


def _dist_barrier() -> None:
    if _is_distributed():
        dist.barrier()


def _dist_all_gather_object(local_obj: Any) -> List[Any]:
    if not _is_distributed():
        return [local_obj]
    world_size = dist.get_world_size()
    gathered: List[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_obj)
    return gathered


def _dist_broadcast_object(obj: Any, *, src: int = 0) -> Any:
    if not _is_distributed():
        return obj
    rank = dist.get_rank()
    holder = [obj if rank == src else None]
    dist.broadcast_object_list(holder, src=src)
    return holder[0]


def _maybe_destroy_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _override_eval_ann_file(cfg: Any, *, ann_file: Path) -> None:
    dataloader_cfg = cfg.get("val_dataloader")
    if dataloader_cfg is None:
        raise KeyError("Config is missing 'val_dataloader'.")

    ds_cfg = _get_dataset_cfg(dataloader_cfg)
    ds_cfg["ann_file"] = str(ann_file.resolve())
    ds_cfg["data_root"] = "."

    if dataloader_cfg.get("sampler") is None:
        dataloader_cfg["sampler"] = dict(type="DefaultSampler", shuffle=False)
    dataloader_cfg["sampler"]["shuffle"] = False
    dataloader_cfg["sampler"]["round_up"] = False


def _parse_rel_path_meta(rel_path: str) -> Tuple[str, int]:
    path_obj = Path(str(rel_path).replace("\\", "/"))
    study_id = path_obj.parent.name if path_obj.parent.name else "unknown"
    frame_idx = extract_frame_number_from_name(path_obj.name)
    return str(study_id), int(frame_idx if frame_idx is not None else -1)


def collect_predictions_distributed(
    runner: Any,
    *,
    checkpoint_path: Path,
    ann_file: Path,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """Run inference with checkpoint and gather rows on rank 0."""
    from mmengine.dist import barrier, is_main_process
    from mmengine.runner.checkpoint import load_checkpoint

    dataloader_cfg = runner.cfg.get("val_dataloader")
    if dataloader_cfg is None:
        raise KeyError("Config is missing 'val_dataloader'.")

    ds_cfg = _get_dataset_cfg(dataloader_cfg)
    data_root_value = ds_cfg.get("data_root", runner.cfg.get("data_root"))
    data_root = Path(data_root_value).resolve() if data_root_value else None

    rel_to_label, basename_to_rel = load_ann_label_map(ann_file)
    LOGGER.info("Loaded %d annotation entries from %s", len(rel_to_label), ann_file)

    model = runner.model
    LOGGER.info("Loading checkpoint for evaluation: %s", checkpoint_path)
    ckpt = load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    ckpt_meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    LOGGER.info("Checkpoint meta: %s", ckpt_meta)

    dataloader = runner.build_dataloader(dataloader_cfg)

    local_rows: List[Dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for data_batch in dataloader:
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

                path_value = extract_img_path(out_sample, src_sample)
                if path_value is None:
                    raise RuntimeError(
                        "Failed to extract image path from output/data sample; "
                        "ensure pipeline includes LoadImageFromFile."
                    )

                rel_path = normalize_rel_path(path_value, data_root=data_root)
                y_true = rel_to_label.get(rel_path)
                if y_true is None:
                    basename = Path(rel_path).name
                    candidates = basename_to_rel.get(basename, [])
                    if len(candidates) == 1:
                        rel_path = candidates[0]
                        y_true = rel_to_label[rel_path]

                if y_true is None:
                    y_true = extract_gt_label(out_sample, src_sample)
                if y_true is None:
                    raise RuntimeError(f"Could not determine y_true for sample path '{rel_path}'.")

                pred_score = _sample_get(out_sample, "pred_score")
                if pred_score is None:
                    pred_score = _sample_get(out_sample, "score")
                if pred_score is None and hasattr(out_sample, "to_dict"):
                    sample_dict = out_sample.to_dict()
                    if isinstance(sample_dict, dict):
                        pred_score = sample_dict.get("pred_score")
                        if pred_score is None:
                            pred_score = sample_dict.get("score")

                if pred_score is None:
                    raise RuntimeError("Model output is missing pred_score/predictions.")

                probs = _normalize_prob_vector(_as_numpy_1d(pred_score)).tolist()
                study_id, frame_idx = _parse_rel_path_meta(rel_path)
                local_rows.append(
                    {
                        "rel_path": rel_path,
                        "study_id": study_id,
                        "frame_idx": int(frame_idx),
                        "y_true": int(y_true),
                        "probs": probs,
                    }
                )

    all_rows = _gather_prediction_rows_across_ranks(local_rows)
    if not is_main_process():
        barrier()
        return None, ckpt_meta

    if not all_rows:
        raise RuntimeError("No evaluation predictions were produced.")

    dedup: Dict[str, Dict[str, Any]] = {}
    for row in all_rows:
        dedup[row["rel_path"]] = row
    all_rows = [dedup[k] for k in sorted(dedup.keys())]

    probs_dim = len(all_rows[0]["probs"])
    for row in all_rows:
        if len(row["probs"]) != probs_dim:
            raise RuntimeError("Inconsistent probability vector lengths across rows.")

    df = pd.DataFrame(all_rows)
    LOGGER.info("Collected predictions: rows=%d classes=%d", len(df), probs_dim)
    barrier()
    return df, ckpt_meta


def _compute_multiclass_summary(
    *,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: List[str],
    prefix: str,
) -> Tuple[Dict[str, float], List[dict]]:
    y_true_np = np.asarray(y_true).reshape(-1).astype(int)
    y_prob_np = np.asarray(y_prob, dtype=float)
    if y_prob_np.ndim != 2:
        raise ValueError(f"Expected multiclass probabilities (N,C), got {y_prob_np.shape}")

    n_classes = int(y_prob_np.shape[1])
    if np.any((y_true_np < 0) | (y_true_np >= n_classes)):
        raise ValueError(
            f"y_true contains out-of-range class ids for C={n_classes}. "
            f"min={int(np.min(y_true_np))}, max={int(np.max(y_true_np))}"
        )

    y_pred = np.argmax(y_prob_np, axis=1).astype(int)
    class_ids = list(range(n_classes))
    if len(label_names) != len(class_ids):
        label_names = [f"class_{i}" for i in class_ids]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_np,
        y_pred,
        labels=class_ids,
        average=None,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true_np,
        y_pred,
        average="macro",
        zero_division=0,
    )
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        y_true_np,
        y_pred,
        average="micro",
        zero_division=0,
    )

    y_true_oh = np.eye(n_classes, dtype=int)[y_true_np]
    y_pred_oh = np.eye(n_classes, dtype=int)[y_pred]

    per_class_specificity = np.full((n_classes,), np.nan, dtype=float)
    per_class_balanced_acc = np.full((n_classes,), np.nan, dtype=float)
    per_class_auroc = np.full((n_classes,), np.nan, dtype=float)
    per_class_auprc = np.full((n_classes,), np.nan, dtype=float)
    for idx in class_ids:
        yt = y_true_oh[:, idx]
        yp = y_pred_oh[:, idx]
        tn_i, fp_i, fn_i, tp_i = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        spec_i = float(tn_i / (tn_i + fp_i)) if (tn_i + fp_i) > 0 else float("nan")
        per_class_specificity[idx] = spec_i
        rec_i = float(recall[idx]) if idx < len(recall) else float("nan")
        per_class_balanced_acc[idx] = (
            float(np.nanmean([spec_i, rec_i])) if np.isfinite(spec_i) or np.isfinite(rec_i) else float("nan")
        )

        if np.unique(yt).size >= 2:
            try:
                per_class_auroc[idx] = float(roc_auc_score(yt, y_prob_np[:, idx]))
            except ValueError:
                per_class_auroc[idx] = float("nan")
        try:
            if np.sum(yt > 0) > 0:
                per_class_auprc[idx] = float(average_precision_score(yt, y_prob_np[:, idx]))
        except ValueError:
            per_class_auprc[idx] = float("nan")

    finite_spec = np.isfinite(per_class_specificity)
    macro_specificity = (
        float(np.nanmean(per_class_specificity[finite_spec])) if np.any(finite_spec) else float("nan")
    )

    finite_auroc = np.isfinite(per_class_auroc)
    macro_auroc = float(np.nanmean(per_class_auroc[finite_auroc])) if np.any(finite_auroc) else float("nan")
    try:
        micro_auroc = float(roc_auc_score(y_true_oh.ravel(), y_prob_np.ravel()))
    except ValueError:
        micro_auroc = float("nan")
    finite_auprc = np.isfinite(per_class_auprc)
    macro_auprc = float(np.nanmean(per_class_auprc[finite_auprc])) if np.any(finite_auprc) else float("nan")
    try:
        micro_auprc = float(average_precision_score(y_true_oh, y_prob_np, average="micro"))
    except ValueError:
        micro_auprc = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true_oh.ravel(), y_pred_oh.ravel(), labels=[0, 1]).ravel()
    mcc = float(matthews_corrcoef(y_true_np, y_pred))

    summary = {
        f"{prefix}_f1": float(macro_f1),
        f"{prefix}_precision": float(macro_precision),
        f"{prefix}_recall": float(macro_recall),
        f"{prefix}_specificity": float(macro_specificity),
        f"{prefix}_accuracy": float(accuracy_score(y_true_np, y_pred)),
        f"{prefix}_balanced_acc": float(np.mean(recall[support > 0])) if np.any(support > 0) else float("nan"),
        f"{prefix}_auroc": float(macro_auroc),
        f"{prefix}_auprc": float(macro_auprc),
        f"{prefix}_macro_precision": float(macro_precision),
        f"{prefix}_macro_recall": float(macro_recall),
        f"{prefix}_macro_f1": float(macro_f1),
        f"{prefix}_macro_auroc": float(macro_auroc),
        f"{prefix}_micro_precision": float(micro_precision),
        f"{prefix}_micro_recall": float(micro_recall),
        f"{prefix}_micro_f1": float(micro_f1),
        f"{prefix}_micro_auroc": float(micro_auroc),
        f"{prefix}_mcc": float(mcc),
        f"{prefix}_threshold": float("nan"),
        f"{prefix}_num_samples": int(y_true_np.shape[0]),
        f"{prefix}_num_positive": int(tp + fn),
        f"{prefix}_num_negative": int(tn + fp),
        f"{prefix}_tp": int(tp),
        f"{prefix}_fp": int(fp),
        f"{prefix}_tn": int(tn),
        f"{prefix}_fn": int(fn),
    }
    if prefix == "frame":
        summary["threshold"] = float("nan")
        summary["num_samples"] = int(y_true_np.shape[0])
        summary["num_positive"] = int(tp + fn)
        summary["num_negative"] = int(tn + fp)
        summary["tp"] = int(tp)
        summary["fp"] = int(fp)
        summary["tn"] = int(tn)
        summary["fn"] = int(fn)

    rows: List[dict] = []
    for idx, name in enumerate(label_names):
        rows.append(
            {
                "class_name": str(name),
                "support_frames": int(support[idx]) if idx < len(support) else 0,
                "precision": float(precision[idx]) if idx < len(precision) else float("nan"),
                "recall": float(recall[idx]) if idx < len(recall) else float("nan"),
                "f1": float(f1[idx]) if idx < len(f1) else float("nan"),
                "auroc": float(per_class_auroc[idx]),
                "balanced_acc": float(per_class_balanced_acc[idx]),
                "auprc": float(per_class_auprc[idx]),
            }
        )
    return summary, rows


def _to_binary_positive_probs(y_prob: np.ndarray) -> np.ndarray:
    probs = np.asarray(y_prob, dtype=float)
    if probs.ndim == 1:
        return probs.reshape(-1)
    if probs.ndim != 2:
        raise ValueError(f"Expected binary probs shape (N,) or (N,C), got {probs.shape}")
    if probs.shape[1] == 1:
        return probs[:, 0]
    return probs[:, 1]


def compute_metrics_for_task(
    *,
    task_spec: Dict[str, Any],
    pred_df: pd.DataFrame,
    threshold: float,
    aggregation: str,
) -> Tuple[Dict[str, Any], List[dict], Dict[str, Any], List[dict], pd.DataFrame, pd.DataFrame]:
    y_true = pred_df["y_true"].to_numpy(dtype=int)
    y_prob = np.vstack([np.asarray(x, dtype=float) for x in pred_df["probs"].tolist()])
    study_ids = pred_df["study_id"].astype(str).tolist()

    if task_spec["task_type"] == "binary":
        y_prob_pos = _to_binary_positive_probs(y_prob)
        frame_summary = compute_binary_frame_metrics(y_true=y_true, y_prob=y_prob_pos, threshold=threshold)
        frame_rows = [
            {
                "class_name": str(task_spec["label_names"][0]),
                "support_frames": int(np.sum(y_true > 0)),
                "precision": float(frame_summary["frame_precision"]),
                "recall": float(frame_summary["frame_recall"]),
                "f1": float(frame_summary["frame_f1"]),
                "auroc": float(frame_summary["frame_auroc"]),
                "balanced_acc": float(frame_summary["frame_balanced_acc"]),
            }
        ]

        frame_pred_df = pd.DataFrame(
            {
                "study_id": pred_df["study_id"].astype(str),
                "frame_idx": pred_df["frame_idx"].astype(int),
                "target": y_true.astype(int),
                "probability": y_prob_pos.astype(float),
                "pred_label": (y_prob_pos >= threshold).astype(int),
                "rel_path": pred_df["rel_path"].astype(str),
            }
        )

        agg = aggregate_probs_by_video(
            probs=y_prob_pos.reshape(-1, 1),
            study_ids=study_ids,
            mode=aggregation,
        )
        sorted_ids = sorted(agg.keys())
        y_prob_video = np.asarray([agg[sid][0] for sid in sorted_ids], dtype=float)
        y_true_video = []
        for sid in sorted_ids:
            mask = np.asarray(study_ids) == sid
            y_true_video.append(int(np.max(y_true[mask])))
        y_true_video = np.asarray(y_true_video, dtype=int)

        video_summary = compute_video_binary_metrics(
            y_true_video=y_true_video,
            y_prob_video=y_prob_video,
            threshold=threshold,
        )
        video_rows = [
            {
                "class_name": str(task_spec["label_names"][0]),
                "support_frames": int(np.sum(y_true_video > 0)),
                "precision": float(video_summary.get("video_precision", np.nan)),
                "recall": float(video_summary.get("video_recall", np.nan)),
                "f1": float(video_summary.get("video_f1", np.nan)),
                "auroc": float(video_summary.get("video_auroc", np.nan)),
                "balanced_acc": float(video_summary.get("video_balanced_acc", np.nan)),
            }
        ]

        video_pred_df = pd.DataFrame(
            {
                "study_id": sorted_ids,
                "target": y_true_video.astype(int),
                "probability": y_prob_video.astype(float),
                "pred_label": (y_prob_video >= threshold).astype(int),
            }
        )
        return frame_summary, frame_rows, video_summary, video_rows, frame_pred_df, video_pred_df

    if task_spec["task_type"] == "multiclass":
        frame_summary, frame_rows = _compute_multiclass_summary(
            y_true=y_true,
            y_prob=y_prob,
            label_names=[str(x) for x in task_spec["label_names"]],
            prefix="frame",
        )

        frame_pred_df = pd.DataFrame(
            {
                "study_id": pred_df["study_id"].astype(str),
                "frame_idx": pred_df["frame_idx"].astype(int),
                "target": y_true.astype(int),
                "probability": [np.asarray(x).tolist() for x in y_prob],
                "pred_label": np.argmax(y_prob, axis=1).astype(int),
                "rel_path": pred_df["rel_path"].astype(str),
            }
        )

        agg = aggregate_probs_by_video(probs=y_prob, study_ids=study_ids, mode=aggregation)
        sorted_ids = sorted(agg.keys())
        y_prob_video = np.vstack([agg[sid] for sid in sorted_ids])

        y_true_video = []
        for sid in sorted_ids:
            mask = np.asarray(study_ids) == sid
            cls = y_true[mask]
            y_true_video.append(int(np.bincount(cls).argmax()) if cls.size > 0 else 0)
        y_true_video = np.asarray(y_true_video, dtype=int)

        video_summary, video_rows = _compute_multiclass_summary(
            y_true=y_true_video,
            y_prob=y_prob_video,
            label_names=[str(x) for x in task_spec["label_names"]],
            prefix="video",
        )
        video_pred_df = pd.DataFrame(
            {
                "study_id": sorted_ids,
                "target": y_true_video.astype(int),
                "probability": [np.asarray(x).tolist() for x in y_prob_video],
                "pred_label": np.argmax(y_prob_video, axis=1).astype(int),
            }
        )
        return frame_summary, frame_rows, video_summary, video_rows, frame_pred_df, video_pred_df

    raise NotImplementedError(
        "eval_galar_2d currently supports binary/multiclass only; "
        f"got task_type={task_spec['task_type']!r}"
    )


def save_eval_outputs(
    *,
    out_dir: Path,
    run_id: str,
    split: str,
    frame_summary: Dict[str, Any],
    frame_rows: List[dict],
    video_summary: Dict[str, Any],
    video_rows: List[dict],
    frame_pred_df: pd.DataFrame,
    video_pred_df: pd.DataFrame,
    eval_manifest: Dict[str, Any],
    save_predictions: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    write_metrics_csv(
        output_dir=str(out_dir),
        run_id=run_id,
        dataset="galar2d",
        split=split,
        summary_dict=frame_summary,
        per_class_rows=frame_rows,
    )
    write_metrics_csv(
        output_dir=str(out_dir),
        run_id=run_id,
        dataset="galar2d",
        split=f"{split}_video",
        summary_dict=video_summary,
        per_class_rows=video_rows,
    )

    if save_predictions:
        pred_dir = out_dir.parent / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        frame_pred_path = pred_dir / f"galar2d_{split}_frames.parquet"
        video_pred_path = pred_dir / f"galar2d_{split}_videos.parquet"
        frame_written = _write_prediction_table(frame_pred_df, frame_pred_path)
        video_written = _write_prediction_table(video_pred_df, video_pred_path)
        LOGGER.info("Saved frame predictions to %s", frame_written)
        LOGGER.info("Saved video predictions to %s", video_written)

    (out_dir / "eval_manifest.json").write_text(
        json.dumps(eval_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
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


def run_multilabel_eval(
    *,
    args: argparse.Namespace,
    cfg: Any,
    task_spec: Dict[str, Any],
    task_name: str,
    config_path: Path,
    checkpoint_path: Path,
    out_dir: Path,
    runtime_dir: Optional[Path],
    anchor_paths: Optional[Dict[str, Any]],
) -> int:
    """Manual multilabel eval path for 2D tasks."""
    _maybe_init_distributed()
    rank, world_size = _rank_world()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    if anchor_paths is not None:
        dataset = build_anchor_2d_dataset(
            cfg=cfg,
            args=args,
            task_spec=task_spec,
            anchor_paths=anchor_paths,
            split=args.split,
        )
        split_csv = anchor_paths["splits"][args.split]["anchors"]
        path_map: Dict[Tuple[str, int], str] = {
            (str(video_id), int(frame_idx)): str(path)
            for video_id, frame_idx, path in zip(
                dataset.df["video_id"].astype(str),
                dataset.df["frame_idx"].astype(int),
                dataset.df["path"].astype(str),
            )
        }
    else:
        if runtime_dir is None:
            raise ValueError("runtime_dir is required when anchor_data is not configured.")
        _, split_csv, split_df = load_prepared_galar_2d_subset(
            runtime_dir=runtime_dir,
            subset=args.split,
            require_ann=False,
        )

        path_map = {
            (str(study_id), int(frame_idx)): str(frame_path)
            for study_id, frame_idx, frame_path in zip(
                split_df["study_id"].astype(str),
                split_df["frame_idx"].astype(int),
                split_df.get("frame_path", pd.Series([""] * len(split_df))).astype(str),
            )
        }

        dataset = Galar2DDataset(
            manifest_csv=split_df,
            task_name=task_name,
            transform=build_frame_transform(cfg=cfg, split="val"),
            return_full_label_vec=False,
        )

    val_loader_cfg = cfg.get("val_dataloader", {}) if isinstance(cfg.get("val_dataloader", {}), dict) else {}
    batch_size = int(val_loader_cfg.get("batch_size", cfg.get("batch_size", 32)))
    num_workers = int(val_loader_cfg.get("num_workers", cfg.get("num_workers", 4)))
    sampler = None
    if world_size > 1:
        if args.val_sampler_mode is not None:
            cfg.val_sampler_mode = str(args.val_sampler_mode)
        if anchor_paths is not None and _use_shard_contiguous_val_sampler(cfg, dataset):
            sampler = PathologyShardContiguousDistributedSampler(
                dataset,
                rank=rank,
                world_size=world_size,
            )
            if rank == 0:
                LOGGER.info("Validation sampler: %s", sampler.summary())
        else:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
            if rank == 0:
                LOGGER.info("Validation sampler: DistributedSampler(shuffle=False)")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **dataloader_worker_kwargs(val_loader_cfg, num_workers=num_workers),
    )

    if bool(args.data_only_benchmark):
        _write_data_only_timing(
            out_dir=out_dir,
            args=args,
            split_csv=split_csv,
            dataset_len=len(dataset),
            batch_size=batch_size,
            num_workers=num_workers,
            sampler=sampler,
            dataloader=dataloader,
            rank=rank,
            world_size=world_size,
        )
        _maybe_destroy_distributed()
        return 0

    # Eval loads the trained checkpoint with strict=True right after building,
    # which fully overwrites every weight. Skip pretrained (ImageNet/HuggingFace)
    # loading during the build: it is redundant and an unwanted network dependency.
    model = build_torchvision_2d_model(cfg=cfg, task_spec=task_spec, load_pretrained=False).to(device)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise RuntimeError(f"Checkpoint missing state_dict: {checkpoint_path}")
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    ckpt_meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}

    max_eval_batches = int(args.max_eval_batches) if args.max_eval_batches is not None else None
    if max_eval_batches is not None and max_eval_batches <= 0:
        raise ValueError(f"--max_eval_batches must be positive when provided, got {max_eval_batches}")
    eval_log_interval = max(1, int(args.eval_log_interval))
    if rank == 0:
        LOGGER.info(
            "Evaluation data: split=%s rows=%d batch_size=%d num_workers=%d max_eval_batches=%s",
            args.split,
            len(dataset),
            batch_size,
            num_workers,
            max_eval_batches,
        )

    local_rows: List[Dict[str, Any]] = []
    eval_start = time.perf_counter()
    last_compute_end = eval_start
    data_wait_total = 0.0
    compute_total = 0.0
    local_batches = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader, start=1):
            data_ready = time.perf_counter()
            inputs = batch["inputs"].to(device, non_blocking=True)
            targets = batch["task_target"].detach().cpu().numpy()
            logits = model(inputs).detach().cpu().numpy()
            if task_spec["task_type"] == "multiclass":
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                exp = np.exp(shifted)
                probs = exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)
            else:
                probs = 1.0 / (1.0 + np.exp(-logits))
            compute_done = time.perf_counter()
            data_wait_total += data_ready - last_compute_end
            compute_total += compute_done - data_ready
            last_compute_end = compute_done
            local_batches = batch_idx

            if targets.ndim == 1:
                targets = targets.reshape(-1, 1)
            if probs.ndim == 1:
                probs = probs.reshape(-1, 1)

            study_ids = [str(x) for x in batch["study_id"]]
            frame_indices = [int(x) for x in batch["frame_idx"]]
            for i in range(len(study_ids)):
                key = (study_ids[i], frame_indices[i])
                target_vec = np.asarray(targets[i], dtype=float).reshape(-1)
                prob_vec = np.asarray(probs[i], dtype=float).reshape(-1)
                logit_vec = np.asarray(logits[i], dtype=float).reshape(-1)
                path_value = str(_batch_value(batch, "path", i, path_map.get(key, "")))
                video_id = str(_batch_value(batch, "video_id", i, study_ids[i]))
                y_blood = int(target_vec[0]) if task_spec["task_type"] != "multiclass" and target_vec.size > 0 else 0
                y_nonblood = int(target_vec[1]) if task_spec["task_type"] != "multiclass" and target_vec.size > 1 else 0
                y_abnormal = int(_batch_value(batch, "y_abnormal_any", i, int(y_blood or y_nonblood)))
                if task_spec["task_type"] == "binary" and target_vec.size > 0:
                    y_abnormal = int(target_vec[0])
                source_values = {
                    f"label_{source}": int(_batch_value(batch, source, i, 0))
                    for source in SOURCE_LABELS
                }
                if not bool(args.timing_only):
                    local_rows.append(
                        {
                            "study_id": study_ids[i],
                            "video_id": video_id,
                            "frame_idx": int(frame_indices[i]),
                            "target": target_vec.tolist(),
                            "probability": prob_vec.tolist(),
                            "rel_path": path_value,
                            "path": path_value,
                            **source_values,
                            "y_blood_related": y_blood,
                            "y_nonblood": y_nonblood,
                            "y_abnormal_any": y_abnormal,
                            "logit_blood_related": float(logit_vec[0]) if logit_vec.size > 0 else float("nan"),
                            "logit_nonblood": float(logit_vec[1]) if logit_vec.size > 1 else float("nan"),
                            "p_blood_related": float(prob_vec[0]) if prob_vec.size > 0 else float("nan"),
                            "p_nonblood": float(prob_vec[1]) if prob_vec.size > 1 else float("nan"),
                            "p_abnormal_any": (
                                float(np.max(prob_vec[:2]))
                                if task_spec["task_type"] != "multiclass" and prob_vec.size >= 2
                                else float(prob_vec[0])
                                if prob_vec.size == 1
                                else float("nan")
                            ),
                        }
                    )
            if rank == 0 and (batch_idx == 1 or batch_idx % eval_log_interval == 0):
                elapsed = max(time.perf_counter() - eval_start, 1e-9)
                LOGGER.info(
                    "Eval progress: split=%s local_batch=%d samples=%d batches_per_sec=%.4f "
                    "avg_data_wait_sec=%.4f avg_compute_sec=%.4f",
                    args.split,
                    batch_idx,
                    batch_idx * batch_size,
                    batch_idx / elapsed,
                    data_wait_total / max(batch_idx, 1),
                    compute_total / max(batch_idx, 1),
                )
            if max_eval_batches is not None and batch_idx >= max_eval_batches:
                break

    if rank == 0:
        elapsed = max(time.perf_counter() - eval_start, 1e-9)
        LOGGER.info(
            "Eval loop complete: split=%s local_batches=%d elapsed_sec=%.1f batches_per_sec=%.4f",
            args.split,
            local_batches,
            elapsed,
            local_batches / elapsed,
        )
    if bool(args.timing_only):
        _maybe_destroy_distributed()
        return 0

    gathered = _dist_all_gather_object(local_rows)
    if rank != 0:
        _maybe_destroy_distributed()
        return 0

    if rank == 0:
        dedup: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for rows in gathered:
            for row in rows:
                key = (str(row["study_id"]), int(row["frame_idx"]))
                dedup[key] = row

        if not dedup:
            raise RuntimeError("No evaluation predictions collected on main process.")

        rows = [dedup[k] for k in sorted(dedup.keys())]
        y_true = np.asarray([r["target"] for r in rows], dtype=float)
        y_prob = np.asarray([r["probability"] for r in rows], dtype=float)
        study_ids = [str(r["study_id"]) for r in rows]

        threshold = float(
            args.threshold
            if args.threshold is not None
            else cfg.get("threshold", cfg.get("metrics", {}).get("threshold", task_spec.get("default_threshold", 0.5)))
        )
        if task_spec["task_type"] == "binary":
            frame_summary = compute_binary_frame_metrics(
                y_true=y_true.reshape(-1),
                y_prob=y_prob.reshape(-1),
                threshold=threshold,
            )
            frame_rows = []
        elif task_spec["task_type"] == "multiclass":
            frame_summary, frame_rows = _compute_multiclass_summary(
                y_true=y_true.reshape(-1).astype(int),
                y_prob=y_prob,
                label_names=[str(x) for x in task_spec["label_names"]],
                prefix="frame",
            )
        else:
            frame_summary = compute_multilabel_frame_metrics(
                y_true=y_true,
                y_prob=y_prob,
                thresholds=threshold,
                label_names=[str(x) for x in task_spec["label_names"]],
            )
            frame_rows = frame_summary.pop("per_class")

        agg = aggregate_probs_by_video(probs=y_prob, study_ids=study_ids, mode=args.aggregation)
        sorted_ids = sorted(agg.keys())
        y_prob_video = np.vstack([np.asarray(agg[sid], dtype=float).reshape(-1) for sid in sorted_ids])
        study_arr = np.asarray(study_ids, dtype=object)
        y_true_video = []
        for sid in sorted_ids:
            mask = study_arr == sid
            if task_spec["task_type"] == "multiclass":
                values, counts = np.unique(y_true[mask].reshape(-1).astype(int), return_counts=True)
                y_true_video.append(int(values[int(np.argmax(counts))]))
            else:
                y_true_video.append(np.max(y_true[mask], axis=0))
        y_true_video = np.asarray(y_true_video, dtype=int if task_spec["task_type"] == "multiclass" else float)

        if task_spec["task_type"] == "binary":
            video_summary = compute_video_binary_metrics(
                y_true_video=y_true_video.reshape(-1),
                y_prob_video=y_prob_video.reshape(-1),
                threshold=threshold,
            )
            video_rows = []
        elif task_spec["task_type"] == "multiclass":
            video_summary, video_rows = _compute_multiclass_summary(
                y_true=y_true_video.reshape(-1).astype(int),
                y_prob=y_prob_video,
                label_names=[str(x) for x in task_spec["label_names"]],
                prefix="video",
            )
        else:
            video_summary = compute_video_multilabel_metrics(
                y_true_video=y_true_video,
                y_prob_video=y_prob_video,
                thresholds=threshold,
            )
            video_rows = video_summary.pop("video_per_class", [])

        frame_pred_df = pd.DataFrame(rows)
        if task_spec["task_type"] == "multiclass":
            frame_pred_df["pred_label"] = [
                int(np.argmax(np.asarray(p, dtype=float)))
                for p in frame_pred_df["probability"].tolist()
            ]
        else:
            frame_pred_df["pred_label"] = [
                (np.asarray(p, dtype=float) >= threshold).astype(int).tolist()
                for p in frame_pred_df["probability"].tolist()
            ]
        video_pred_df = pd.DataFrame(
            {
                "study_id": sorted_ids,
                "target": [int(x) if task_spec["task_type"] == "multiclass" else np.asarray(x, dtype=float).tolist() for x in y_true_video],
                "probability": [np.asarray(x, dtype=float).tolist() for x in y_prob_video],
                "pred_label": [
                    int(np.argmax(np.asarray(x, dtype=float)))
                    if task_spec["task_type"] == "multiclass"
                    else (np.asarray(x, dtype=float) >= threshold).astype(int).tolist()
                    for x in y_prob_video
                ],
            }
        )

        eval_manifest = {
            "run_id": args.run_id,
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_meta": ckpt_meta,
            "metrics_dir": str(out_dir),
            "task_name": task_name,
            "task_type": task_spec["task_type"],
            "split": args.split,
            "threshold": float(threshold),
            "aggregation": args.aggregation,
            "num_frames": int(len(frame_pred_df)),
            "num_videos": int(len(video_pred_df)),
            "annotation_file": str(split_csv),
            "max_eval_batches": max_eval_batches,
        }

        save_eval_outputs(
            out_dir=out_dir,
            run_id=args.run_id,
            split=args.split,
            frame_summary=frame_summary,
            frame_rows=frame_rows,
            video_summary=video_summary,
            video_rows=video_rows,
            frame_pred_df=frame_pred_df,
            video_pred_df=video_pred_df,
            eval_manifest=eval_manifest,
            save_predictions=bool(args.save_predictions),
        )
        if task_name == "pathology_coarse_mvp":
            pathology_pred_df = normalize_prediction_df(pd.DataFrame(rows), split=args.split)
            pathology_pred_df.to_csv(out_dir / f"predictions_{args.split}.csv", index=False)
            write_metrics_outputs(
                out_dir=out_dir,
                run_metadata=_pathology_run_metadata(cfg, args, task_name),
            )
        LOGGER.info("Wrote internal eval CSVs to %s. %s", out_dir, _post_eval_metrics_hint(task_spec))

    LOGGER.info("Completed evaluation for run_id=%s", args.run_id)
    _maybe_destroy_distributed()
    return 0


def main() -> int:
    args = parse_args()
    setup_logging()

    try:
        from mmengine.dist import barrier, is_main_process
        from mmengine.runner import Runner
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: mmengine (and mmpretrain) are required for evaluation."
        ) from exc

    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    out_dir = args.out_dir.resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(config_path)
    ensure_mmpretrain_registry_imports()
    apply_cli_overrides(cfg, args)
    if args.clip_order is not None:
        cfg.clip_order = str(args.clip_order)
    sanitize_test_runtime_cfg(cfg)
    anchor_paths = resolve_anchor_data_paths(cfg, args, required_splits=(args.split,))
    runtime_dir = None
    if anchor_paths is not None:
        LOGGER.info("Using anchor data: root=%s frames_root=%s", anchor_paths.get("root"), anchor_paths.get("frames_root"))
    else:
        runtime_dir = resolve_prepared_runtime_dir(cfg, args)
        LOGGER.info("Using prepared runtime directory: %s", runtime_dir)
    task_name = str(cfg.get("task_name", "anomaly_binary"))
    task_spec = get_task_spec(task_name)
    validate_task_support(task_spec)

    if task_spec["task_type"] == "multilabel" or (
        anchor_paths is not None and task_spec["task_type"] in {"binary", "multiclass"}
    ):
        return run_multilabel_eval(
            args=args,
            cfg=cfg,
            task_spec=task_spec,
            task_name=task_name,
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            out_dir=out_dir,
            runtime_dir=runtime_dir,
            anchor_paths=anchor_paths,
        )

    if anchor_paths is not None:
        raise NotImplementedError(f"Unsupported anchor task_type={task_spec['task_type']!r}.")

    configure_model_for_task(cfg, task_spec=task_spec)

    ann_file, _, split_df = load_prepared_galar_2d_subset(
        runtime_dir=runtime_dir,
        subset=args.split,
        require_ann=True,
    )
    if ann_file is None:
        raise FileNotFoundError(
            f"Prepared annotation file missing for split='{args.split}' under {runtime_dir}."
        )
    _override_eval_ann_file(cfg, ann_file=ann_file)
    cfg.work_dir = str(out_dir.parent)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        cfg.launcher = "pytorch"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        cfg.launcher = "none"

    LOGGER.info(
        "Evaluation split ready: split=%s rows=%d studies=%d ann=%s",
        args.split,
        len(split_df),
        int(split_df["study_id"].nunique()) if "study_id" in split_df.columns else -1,
        ann_file,
    )

    LOGGER.info("Building MMEngine runner for evaluation")
    runner = Runner.from_cfg(cfg)
    pred_df, ckpt_meta = collect_predictions_distributed(
        runner=runner,
        checkpoint_path=checkpoint_path,
        ann_file=ann_file,
    )

    if is_main_process():
        if pred_df is None or pred_df.empty:
            raise RuntimeError("No evaluation predictions collected on main process.")

        threshold = float(
            args.threshold
            if args.threshold is not None
            else cfg.get("threshold", cfg.get("metrics", {}).get("threshold", task_spec.get("default_threshold", 0.5)))
        )
        frame_summary, frame_rows, video_summary, video_rows, frame_pred_df, video_pred_df = compute_metrics_for_task(
            task_spec=task_spec,
            pred_df=pred_df,
            threshold=threshold,
            aggregation=args.aggregation,
        )

        eval_manifest = {
            "run_id": args.run_id,
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_meta": ckpt_meta,
            "metrics_dir": str(out_dir),
            "task_name": task_name,
            "task_type": task_spec["task_type"],
            "split": args.split,
            "threshold": float(threshold),
            "aggregation": args.aggregation,
            "num_frames": int(len(frame_pred_df)),
            "num_videos": int(len(video_pred_df)),
            "annotation_file": str(ann_file),
        }

        save_eval_outputs(
            out_dir=out_dir,
            run_id=args.run_id,
            split=args.split,
            frame_summary=frame_summary,
            frame_rows=frame_rows,
            video_summary=video_summary,
            video_rows=video_rows,
            frame_pred_df=frame_pred_df,
            video_pred_df=video_pred_df,
            eval_manifest=eval_manifest,
            save_predictions=bool(args.save_predictions),
        )
        LOGGER.info("Wrote internal eval CSVs to %s. %s", out_dir, _post_eval_metrics_hint(task_spec))

    barrier()
    LOGGER.info("Completed evaluation for run_id=%s", args.run_id)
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
        LOGGER.exception("Fatal error in eval_galar_2d")
        raise
