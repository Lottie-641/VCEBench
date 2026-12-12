#!/usr/bin/env python3
"""Train 3D MMAction2 models on Galar clip manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vcebench.datasets.galar_tasks import get_task_spec
from vcebench.metrics.galar_binary_metrics import compute_binary_frame_metrics
from vcebench.metrics.galar_multilabel_metrics import compute_multilabel_frame_metrics
from vcebench.utils.galar_schema import get_official_task_schemas, normalize_label_name
from vcebench.utils.runtime_data import (
    load_prepared_galar_3d_info,
    require_prepared_runtime_dir,
    resolve_galar_runtime_dir,
)
from vcebench.utils.train_common import (
    compute_model_complexity_3d_or_params as compute_model_complexity,
    extract_pred_score_and_label as _extract_pred_score_and_label,
    find_checkpoints as _find_checkpoints_common,
    get_dataset_cfg as _get_dataset_cfg,
    read_last_checkpoint_pointer as _read_last_checkpoint_pointer,
    sample_get as _sample_get,
    scalar_to_int as _scalar_to_int,
    set_stop_flag as _set_stop_flag,
    setup_rank_aware_logging,
    unwrap_model as _unwrap_model,
    write_model_complexity,
)

LOGGER = logging.getLogger("train_galar_3d")
TRAIN_SUPPORTED_TASK_TYPES = {"binary", "multiclass", "multilabel"}
MODEL_SUPPORTED_TASK_TYPES = {"binary", "multiclass", "multilabel"}


def _rank_tag() -> str:
    return f"rank={os.environ.get('RANK', '0')}/local_rank={os.environ.get('LOCAL_RANK', '0')}"


def apply_global_batch_size(cfg: Any) -> None:
    global_batch = cfg.get("global_batch_size", None)
    if global_batch is None:
        return
    global_batch = int(global_batch)
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    if global_batch % world_size != 0:
        raise ValueError(
            f"global_batch_size={global_batch} must be divisible by WORLD_SIZE={world_size}."
        )
    local_batch = max(1, global_batch // world_size)
    cfg.batch_size = int(local_batch)
    cfg.eval_batch_size = int(local_batch)
    for loader_key in ("train_dataloader", "val_dataloader", "test_dataloader"):
        if cfg.get(loader_key) is None:
            if loader_key == "train_dataloader":
                cfg[loader_key] = {}
            else:
                continue
        loader_cfg = cfg.get(loader_key)
        if isinstance(loader_cfg, dict):
            loader_cfg["batch_size"] = int(local_batch)


def setup_logging() -> None:
    setup_rank_aware_logging("train_galar_3d")


def register_mmaction_modules() -> None:
    """Ensure MMAction2 registries are initialized before building Runner.

    Uses ``register_mmaction_modules_compat`` so that MMAction2 1.2.0 wheels that
    omit the optional DRN localizer (which ``register_all_modules`` imports even
    though VCEbench only builds recognizers) do not crash registration.
    """
    from vcebench.utils.mmaction_compat import register_mmaction_modules_compat

    register_mmaction_modules_compat(init_default_scope=True)


def _extract_tensor_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "module"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type for X3D pretraining: {type(checkpoint)!r}")
    return {str(key): value for key, value in checkpoint.items() if torch.is_tensor(value)}


def prepare_x3d_backbone_pretrained_checkpoint(cfg: Any) -> None:
    """Convert MMAction full-model X3D checkpoints to backbone-only checkpoints.

    MMAction2 v1.2 X3D accepts ``pretrained=...`` but loads it inside the
    backbone, where parameter names must not include the outer ``backbone.``
    prefix. Official X3D checkpoints are full recognizer checkpoints and do
    include that prefix, so normalize them before Runner builds the model.
    """
    model_cfg = cfg.get("model", None)
    if not isinstance(model_cfg, dict):
        return
    backbone_cfg = model_cfg.get("backbone", None)
    if not isinstance(backbone_cfg, dict) or str(backbone_cfg.get("type", "")) != "X3D":
        return
    pretrained = str(backbone_cfg.get("pretrained", "") or "").strip()
    if not pretrained:
        return

    try:
        from mmengine.runner.checkpoint import CheckpointLoader
    except ImportError as exc:
        raise RuntimeError("mmengine is required to prepare X3D pretrained checkpoints.") from exc

    cache_dir = Path(os.environ.get("VCEBENCH_PRETRAIN_CACHE", Path.home() / ".cache" / "vcebench" / "pretrained"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(pretrained.encode("utf-8")).hexdigest()[:16]
    out_path = cache_dir / f"x3d_backbone_only_{digest}.pth"
    if not out_path.exists():
        checkpoint = CheckpointLoader.load_checkpoint(pretrained, map_location="cpu")
        state_dict = _extract_tensor_state_dict(checkpoint)
        stripped: Dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.startswith("backbone."):
                stripped[key[len("backbone.") :]] = value
        if not stripped:
            # Already backbone-only, or a non-standard checkpoint.
            stripped = {key: value for key, value in state_dict.items() if not key.startswith("cls_head.")}
        if not stripped:
            raise RuntimeError(f"No tensor weights found in X3D checkpoint: {pretrained}")
        tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
        torch.save({"state_dict": stripped, "meta": {"source_checkpoint": pretrained, "backbone_only": True}}, tmp_path)
        os.replace(tmp_path, out_path)
        LOGGER.info("Prepared X3D backbone-only pretrained checkpoint: %s", out_path)
    backbone_cfg["pretrained"] = str(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Galar 3D model with MMAction2.")
    parser.add_argument("--config", type=Path, required=True, help="MMAction2 config file.")
    parser.add_argument("--run_id", type=str, default=None, help="Optional run identifier.")
    parser.add_argument("--work_dir", type=Path, default=None, help="Optional work dir override.")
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
        help=(
            "Whether loaded images are already image_size x image_size. When set, "
            "temporal datasets use no-crop resize-or-skip transforms."
        ),
    )
    parser.add_argument(
        "--auto_input_image_size",
        action="store_true",
        help="Sample a few loaded images and skip resize only when they are already image_size x image_size.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable strict deterministic behavior when possible. Disabled by default because "
            "MMAction 3D backbones can use CUDA ops such as max_pool3d backward that do not "
            "have deterministic implementations in PyTorch."
        ),
    )
    parser.add_argument("--amp", action="store_true", help="Enable AMP training.")
    parser.add_argument("--resume_from", type=Path, default=None, help="Resume checkpoint.")
    parser.add_argument(
        "--auto_resume",
        action="store_true",
        help="Resume from the latest training checkpoint in work_dir/checkpoints when available.",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        default=None,
        help="Optional task override (e.g., anomaly_binary, active_bleeding, section).",
    )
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
        "--early_stop_patience",
        type=int,
        default=None,
        help="Stop if validation loss does not improve for this many validations.",
    )
    parser.add_argument(
        "--input_shape",
        type=int,
        nargs=4,
        default=[3, 8, 224, 224],
        metavar=("C", "T", "H", "W"),
        help="Input shape for model complexity calculation. Default: 3 8 224 224",
    )
    parser.add_argument(
        "--allow-task-split-mismatch",
        action="store_true",
        help="Allow task_name and official_splits.task mismatch (debug only).",
    )
    parser.add_argument(
        "--debug-find-unused-parameters",
        action="store_true",
        help="Enable DDP find_unused_parameters=True for diagnosis.",
    )
    parser.add_argument(
        "--debug-num-workers",
        type=int,
        default=None,
        help="Override train/val/test num_workers for diagnosis.",
    )
    parser.add_argument(
        "--sampler_mode",
        type=str,
        default=None,
        help="Optional training sampler override, e.g. shuffled_no_replacement or shard_local_shuffled_no_replacement.",
    )
    parser.add_argument(
        "--val_sampler_mode",
        type=str,
        default=None,
        help=(
            "Optional validation sampler override. Use distributed for the old "
            "DefaultSampler behavior, or shard_contiguous for tar-local validation."
        ),
    )
    parser.add_argument(
        "--num_passes",
        type=float,
        default=None,
        help="Override total_steps as ceil(num_passes * train_samples / global_batch_size).",
    )
    parser.add_argument(
        "--debug-max-samples-per-split",
        type=int,
        default=0,
        help="Deprecated in train/eval phase. Build debug anchor inputs before training instead.",
    )
    parser.add_argument(
        "--debug-disable-monitor-hook",
        action="store_true",
        help="Disable Galar3DValMonitorHook for diagnosis.",
    )
    parser.add_argument(
        "--debug-skip-complexity",
        action="store_true",
        help="Skip model complexity tracing for diagnosis.",
    )
    parser.add_argument(
        "--debug-log-sync",
        action="store_true",
        help="Log before/after each explicit distributed synchronization point.",
    )
    parser.add_argument(
        "--debug-check-train-finite",
        action="store_true",
        help="Enable per-iteration finite checks for training loss/gradients.",
    )
    parser.add_argument(
        "--debug-train-log-interval",
        type=int,
        default=50,
        help="Iteration interval for debug finite-check logging.",
    )
    return parser.parse_args()


def find_checkpoints(work_dir: Path, checkpoints_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    return _find_checkpoints_common(
        work_dir=work_dir,
        checkpoints_dir=checkpoints_dir,
        best_name="best_primary.pth",
    )


def _checkpoint_file_is_readable(path: Path) -> bool:
    """Cheap integrity check: torch checkpoints are zip archives; a write interrupted by a crash is not."""
    try:
        import zipfile

        if not path.is_file() or path.stat().st_size == 0:
            return False
        with zipfile.ZipFile(str(path)) as zf:
            return zf.testzip() is None
    except Exception:
        return False


def find_auto_resume_checkpoint(work_dir: Path, checkpoints_dir: Path) -> Optional[Path]:
    candidates: List[Path] = []
    for pointer in (checkpoints_dir / "last_checkpoint", work_dir / "last_checkpoint"):
        resume_ckpt = _read_last_checkpoint_pointer(pointer)
        if resume_ckpt is not None:
            candidates.append(Path(resume_ckpt).resolve())
    for root in (checkpoints_dir, work_dir):
        if not root.exists():
            continue
        for path in root.rglob("*.pth"):
            if path.name.startswith("best_"):
                continue
            candidates.append(path.resolve())
    if not candidates:
        return None
    # newest first; skip files that are truncated/corrupt (e.g. the process died while writing them)
    ordered = sorted(set(candidates), key=lambda p: p.stat().st_mtime if p.exists() else -1.0, reverse=True)
    for path in ordered:
        if not path.exists():
            continue
        if _checkpoint_file_is_readable(path):
            return path
        LOGGER.warning("auto_resume: skipping unreadable/truncated checkpoint %s", path)
    return None


def _binary_positive_prob(prob_vec: np.ndarray) -> float:
    vec = np.asarray(prob_vec, dtype=float).reshape(-1)
    if vec.size == 0:
        raise ValueError("Empty probability vector for binary task.")
    if vec.size == 1:
        return float(vec[0])
    return float(vec[1])


def _sample_metainfo(sample: Any) -> Dict[str, Any]:
    if sample is None:
        return {}
    meta = getattr(sample, "metainfo", None)
    if isinstance(meta, dict):
        return meta
    if hasattr(sample, "to_dict"):
        maybe = sample.to_dict()
        if isinstance(maybe, dict):
            inner = maybe.get("metainfo")
            if isinstance(inner, dict):
                return inner
    return {}


def _to_numpy_1d(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.reshape(-1)
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().reshape(-1)
    if isinstance(value, (list, tuple)):
        return np.asarray(value).reshape(-1)
    if hasattr(value, "item"):
        maybe_item = getattr(value, "item")
        if callable(maybe_item):
            try:
                maybe_item = maybe_item()
            except Exception:
                maybe_item = None
        if isinstance(maybe_item, (np.ndarray, list, tuple)) or torch.is_tensor(maybe_item):
            return _to_numpy_1d(maybe_item)
    return np.asarray([value]).reshape(-1)


def _to_float_vector(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        return value.detach().cpu().numpy().astype(float).reshape(-1)
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        return value.astype(float).reshape(-1)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        return np.asarray(value, dtype=float).reshape(-1)
    if hasattr(value, "item"):
        maybe_item = getattr(value, "item")
        if callable(maybe_item):
            try:
                maybe_item = maybe_item()
            except Exception:
                maybe_item = None
        if isinstance(maybe_item, (np.ndarray, list, tuple)) or torch.is_tensor(maybe_item):
            return _to_float_vector(maybe_item)
    return None


def _normalize_multilabel_prob_vector(score: np.ndarray) -> np.ndarray:
    vec = np.asarray(score, dtype=float).reshape(-1)
    if vec.size == 0:
        raise ValueError("Empty multilabel score vector.")
    if np.all(vec >= 0.0) and np.all(vec <= 1.0):
        return vec
    return 1.0 / (1.0 + np.exp(-vec))


def _extract_multilabel_target(*samples: Any, expected_dim: int) -> Optional[np.ndarray]:
    for sample in samples:
        vec = _to_float_vector(_sample_get(sample, "gt_label"))
        if vec is not None and vec.size == int(expected_dim):
            return (vec > 0).astype(np.float32)

        meta = _sample_metainfo(sample)
        vec = _to_float_vector(meta.get("task_target"))
        if vec is not None and vec.size == int(expected_dim):
            return (vec > 0).astype(np.float32)
    return None


def _extract_multilabel_pred_and_target(pred: Any, *, expected_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    pred_score = _sample_get(pred, "pred_score")
    if pred_score is None:
        pred_score = _sample_get(pred, "score")
    if pred_score is None:
        raise ValueError("Prediction object does not contain pred_score/score for multilabel task.")

    prob_vec = _normalize_multilabel_prob_vector(_to_numpy_1d(pred_score))
    if not np.all(np.isfinite(prob_vec)):
        raise ValueError(f"Non-finite multilabel prediction score vector detected ({_rank_tag()}).")
    if int(prob_vec.size) != int(expected_dim):
        raise ValueError(
            f"Multilabel prediction size mismatch: got={int(prob_vec.size)}, expected={int(expected_dim)}."
        )

    gt_vec = _extract_multilabel_target(pred, expected_dim=int(expected_dim))
    if gt_vec is None:
        raise ValueError("Prediction object does not contain multilabel gt target.")
    return prob_vec.astype(float), gt_vec.astype(float)


def _compute_multiclass_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: List[str],
) -> Dict[str, float]:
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
    if len(label_names) != n_classes:
        label_names = [f"class_{i}" for i in range(n_classes)]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_np,
        y_pred,
        labels=list(range(n_classes)),
        average=None,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true_np, y_pred, average="macro", zero_division=0
    )
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        y_true_np, y_pred, average="micro", zero_division=0
    )

    y_true_oh = np.eye(n_classes, dtype=int)[y_true_np]
    y_pred_oh = np.eye(n_classes, dtype=int)[y_pred]

    per_class_specificity = np.full((n_classes,), np.nan, dtype=float)
    per_class_balanced_acc = np.full((n_classes,), np.nan, dtype=float)
    per_class_auroc = np.full((n_classes,), np.nan, dtype=float)
    per_class_auprc = np.full((n_classes,), np.nan, dtype=float)
    for idx in range(n_classes):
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
        if np.sum(yt > 0) > 0:
            try:
                per_class_auprc[idx] = float(average_precision_score(yt, y_prob_np[:, idx]))
            except ValueError:
                per_class_auprc[idx] = float("nan")

    finite_spec = np.isfinite(per_class_specificity)
    macro_specificity = float(np.nanmean(per_class_specificity[finite_spec])) if np.any(finite_spec) else float("nan")

    finite_auroc = np.isfinite(per_class_auroc)
    macro_auroc = float(np.nanmean(per_class_auroc[finite_auroc])) if np.any(finite_auroc) else float("nan")
    try:
        micro_auroc = float(roc_auc_score(y_true_oh.ravel(), y_prob_np.ravel()))
    except ValueError:
        micro_auroc = float("nan")
    finite_auprc = np.isfinite(per_class_auprc)
    macro_auprc = float(np.nanmean(per_class_auprc[finite_auprc])) if np.any(finite_auprc) else float("nan")

    mcc = float(matthews_corrcoef(y_true_np, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true_oh.ravel(), y_pred_oh.ravel(), labels=[0, 1]).ravel()

    summary: Dict[str, float] = {
        "frame_f1": float(macro_f1),
        "frame_precision": float(macro_precision),
        "frame_recall": float(macro_recall),
        "frame_specificity": float(macro_specificity),
        "frame_accuracy": float(accuracy_score(y_true_np, y_pred)),
        "frame_balanced_acc": float(np.mean(recall[support > 0])) if np.any(support > 0) else float("nan"),
        "frame_auroc": float(macro_auroc),
        "frame_auprc": float(macro_auprc),
        "frame_macro_precision": float(macro_precision),
        "frame_macro_recall": float(macro_recall),
        "frame_macro_f1": float(macro_f1),
        "frame_macro_auroc": float(macro_auroc),
        "frame_micro_precision": float(micro_precision),
        "frame_micro_recall": float(micro_recall),
        "frame_micro_f1": float(micro_f1),
        "frame_micro_auroc": float(micro_auroc),
        "frame_mcc": float(mcc),
        "threshold": float("nan"),
        "num_samples": float(y_true_np.shape[0]),
        "num_positive": float(tp + fn),
        "num_negative": float(tn + fp),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }
    for idx, name in enumerate(label_names):
        summary[f"class_{name}_precision"] = float(precision[idx]) if idx < len(precision) else float("nan")
        summary[f"class_{name}_recall"] = float(recall[idx]) if idx < len(recall) else float("nan")
        summary[f"class_{name}_f1"] = float(f1[idx]) if idx < len(f1) else float("nan")
        summary[f"class_{name}_support"] = float(support[idx]) if idx < len(support) else 0.0
        summary[f"class_{name}_specificity"] = float(per_class_specificity[idx])
        summary[f"class_{name}_balanced_acc"] = float(per_class_balanced_acc[idx])
        summary[f"class_{name}_auroc"] = float(per_class_auroc[idx])
        summary[f"class_{name}_auprc"] = float(per_class_auprc[idx])
    return summary


def _compute_frame_summary(
    *,
    task_spec: Dict[str, Any],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    if not np.all(np.isfinite(y_prob)):
        raise ValueError(f"Non-finite y_prob detected before metric computation ({_rank_tag()}).")
    if task_spec["task_type"] == "binary":
        out = compute_binary_frame_metrics(y_true=y_true, y_prob=y_prob, threshold=threshold)
        return {k: float(v) if isinstance(v, (np.floating, float, int)) else v for k, v in out.items()}
    if task_spec["task_type"] == "multilabel":
        out = compute_multilabel_frame_metrics(
            y_true=y_true,
            y_prob=y_prob,
            thresholds=threshold,
            label_names=[str(x) for x in task_spec["label_names"]],
        )
        # Keep a compatible primary metric key with binary/multiclass summaries.
        if "frame_f1" not in out and "frame_macro_f1" in out:
            out["frame_f1"] = float(out["frame_macro_f1"])
        return out

    return _compute_multiclass_summary(
        y_true=y_true,
        y_prob=y_prob,
        label_names=[str(x) for x in task_spec["label_names"]],
    )


def _select_primary_metric(summary: Dict[str, Any], primary_key: str) -> float:
    candidates = [str(primary_key).strip(), "frame_f1", "frame_macro_f1", "frame_balanced_acc", "frame_accuracy"]
    for key in candidates:
        if key in summary:
            return float(summary[key])
    raise KeyError(f"Primary metric '{primary_key}' not found. Available keys={sorted(summary.keys())}")


def _enable_amp_if_requested(cfg: Any, enabled: bool) -> None:
    if not enabled:
        return
    if cfg.get("optim_wrapper") is None:
        raise KeyError("Config is missing 'optim_wrapper', cannot enable AMP.")

    optim_wrapper = cfg.optim_wrapper
    wrapper_type = str(optim_wrapper.get("type", "OptimWrapper"))
    if wrapper_type == "AmpOptimWrapper":
        return
    if wrapper_type != "OptimWrapper":
        raise ValueError(
            f"Unsupported optim_wrapper type for AMP conversion: {wrapper_type}. "
            "Expected OptimWrapper or AmpOptimWrapper."
        )
    optim_wrapper["type"] = "AmpOptimWrapper"
    optim_wrapper.setdefault("loss_scale", "dynamic")


def configure_runtime(
    cfg: Any,
    *,
    work_dir: Path,
    checkpoints_dir: Path,
    seed: int,
    deterministic: bool,
) -> None:
    cfg.work_dir = str(work_dir)
    cfg.seed = int(seed)
    cfg.randomness = dict(seed=int(seed), deterministic=bool(deterministic))

    if cfg.get("train_cfg") is None:
        cfg.train_cfg = {}
    cfg.train_cfg.setdefault("val_interval", 1)

    if cfg.get("default_hooks") is None:
        cfg.default_hooks = {}
    default_hooks = cfg.default_hooks
    if default_hooks.get("checkpoint") is None:
        default_hooks["checkpoint"] = dict(type="CheckpointHook")

    ckpt_hook = default_hooks["checkpoint"]
    ckpt_hook["out_dir"] = str(checkpoints_dir)
    train_cfg = cfg.get("train_cfg", {})
    by_epoch = str(train_cfg.get("type", "EpochBasedTrainLoop")) != "IterBasedTrainLoop"
    ckpt_hook["by_epoch"] = bool(by_epoch)
    if bool(cfg.get("skip_validation", False)):
        ckpt_hook["interval"] = 1 if by_epoch else int(train_cfg.get("val_interval", 1000))
        ckpt_hook["save_last"] = True
        ckpt_hook["max_keep_ckpts"] = 1
    else:
        # Save a full (model + optimizer + scheduler + iter) checkpoint at every validation interval so
        # an interrupted run can be continued with --auto_resume. The `last_checkpoint` pointer written
        # by MMEngine is what find_auto_resume_checkpoint() reads. Only the newest periodic checkpoint
        # is kept, which leaves each run with two checkpoints, matching the 2D trainer:
        #   checkpoints/<run_id>/iter_<n>.pth  - latest, resumable (weights + optimizer + scheduler)
        #   checkpoints/best_primary.pth       - best validation primary metric, weights only,
        #                                        written separately by Galar3DValMonitorHook.
        resume_interval = int(cfg.get("resume_checkpoint_interval", 0) or 0)
        if resume_interval <= 0:
            resume_interval = 1 if by_epoch else int(train_cfg.get("val_interval", 1000))
        ckpt_hook["interval"] = int(resume_interval)
        ckpt_hook["save_last"] = True
        ckpt_hook["max_keep_ckpts"] = int(cfg.get("resume_max_keep_ckpts", 1) or 1)
        ckpt_hook["save_optimizer"] = True
        ckpt_hook["save_param_scheduler"] = True
    ckpt_hook.pop("save_best", None)
    ckpt_hook.pop("rule", None)
    default_hooks["visualization"] = dict(type="VisualizationHook", enable=False)

    if cfg.get("val_dataloader") is not None:
        if cfg.val_dataloader.get("sampler") is None:
            cfg.val_dataloader["sampler"] = dict(type="DefaultSampler", shuffle=False)
        cfg.val_dataloader["sampler"]["shuffle"] = False
        cfg.val_dataloader["sampler"]["round_up"] = False

    if cfg.get("env_cfg") is None:
        cfg.env_cfg = {}
    if deterministic:
        cfg.env_cfg["cudnn_benchmark"] = False


def _validate_split_task_alignment(cfg: Any, official_cfg: Dict[str, Any]) -> None:
    """Validate task_name and split task alignment to prevent silent protocol drift."""
    task_name = normalize_label_name(str(cfg.get("task_name", "")).strip())
    split_task = normalize_label_name(str(official_cfg.get("task", "")).strip())
    if not task_name or not split_task:
        return

    official_tasks = set(get_official_task_schemas().keys())
    if task_name in official_tasks and split_task in official_tasks and task_name != split_task:
        raise ValueError(
            "Task/split mismatch: "
            f"task_name='{task_name}' but official_splits.task='{split_task}'. "
            "For official publication tasks these must match. "
            "Fix config or pass --official_task to align with task_name."
        )

    if task_name in {"anomaly_binary", "pathology_multilabel"} and split_task != task_name:
        allow = bool(cfg.get("allow_task_split_mismatch", False))
        msg = (
            f"Task/split mismatch for internal task: task_name='{task_name}' but "
            f"official_splits.task='{split_task}'. For this pipeline they should match "
            "(e.g. anomaly_binary -> anomaly_binary)."
        )
        if allow:
            LOGGER.warning("[ALLOW_MISMATCH] %s", msg)
        else:
            raise ValueError(msg)


def apply_cli_overrides(cfg: Any, args: argparse.Namespace) -> None:
    if getattr(args, "task_name", None) is not None:
        cfg.task_name = str(args.task_name)
    if bool(getattr(args, "allow_task_split_mismatch", False)):
        cfg.allow_task_split_mismatch = True
    if getattr(args, "sampler_mode", None):
        if cfg.get("sampler") is None or not isinstance(cfg.get("sampler"), dict):
            cfg.sampler = {}
        cfg.sampler["mode"] = str(args.sampler_mode)
        cfg.sampler_mode = str(args.sampler_mode)
    if getattr(args, "val_sampler_mode", None):
        cfg.val_sampler_mode = str(args.val_sampler_mode)
    if getattr(args, "num_passes", None) is not None:
        cfg.num_passes = float(args.num_passes)
        cfg.total_steps = 0
    if getattr(args, "context_block_root", None) is not None:
        cfg.context_block_root = str(Path(args.context_block_root).resolve())
    if getattr(args, "context_block_cache_size", None) is not None:
        cfg.context_block_cache_size = int(args.context_block_cache_size)
    if getattr(args, "max_open_archives", None) is not None:
        cfg.max_open_archives = int(args.max_open_archives)
    if getattr(args, "temporal_storage", None):
        cfg.temporal_storage = str(args.temporal_storage)
    if bool(getattr(args, "auto_input_image_size", False)):
        cfg.input_already_image_size = "auto"
    elif getattr(args, "input_already_image_size", None) is not None:
        cfg.input_already_image_size = bool(args.input_already_image_size)

    split_keys = ("official_task", "official_split", "splits_root", "frame_manifest", "validate_disjoint")
    has_split_override = any(getattr(args, k, None) is not None for k in split_keys)
    if not has_split_override:
        return

    official_cfg = cfg.get("official_splits", None)
    if official_cfg is None:
        official_cfg = {}
    if not isinstance(official_cfg, dict):
        raise ValueError("Config field 'official_splits' must be a dict when using split overrides.")

    if args.official_task is not None:
        official_cfg["task"] = str(args.official_task)
    if args.official_split is not None:
        official_cfg["split_id"] = str(args.official_split)
    if args.splits_root is not None:
        official_cfg["splits_root"] = str(Path(args.splits_root).resolve())
    if args.frame_manifest is not None:
        official_cfg["frame_manifest"] = str(Path(args.frame_manifest).resolve())
    if args.validate_disjoint is not None:
        official_cfg["validate_disjoint"] = bool(args.validate_disjoint)

    cfg.official_splits = official_cfg


def resolve_prepared_runtime_dir(cfg: Any, args: argparse.Namespace) -> Path:
    official_cfg = cfg.get("official_splits", {})
    if not isinstance(official_cfg, dict):
        official_cfg = {}
    split_task = str(official_cfg.get("task") or cfg.get("task_name", "")).strip()
    split_id = str(official_cfg.get("split_id") or "split_0").strip()
    if not split_task:
        raise ValueError(
            "Cannot resolve runtime directory because official_splits.task (or task_name) is empty."
        )
    _validate_split_task_alignment(cfg=cfg, official_cfg={"task": split_task, "split_id": split_id})
    runtime_dir = resolve_galar_runtime_dir(
        modality="3d",
        task_name=split_task,
        split_id=split_id,
        runtime_dir=args.runtime_dir,
        runtime_root=args.runtime_root,
    )
    return require_prepared_runtime_dir(runtime_dir, dataset="galar", modality="3d")


def _cfg_mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _resolve_optional_path(value: Any, *, base_dir: Optional[Path] = None) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def resolve_anchor_data_paths(
    cfg: Any,
    args: argparse.Namespace,
    *,
    required_splits: Sequence[str] = ("train", "val", "test"),
) -> Optional[Dict[str, Any]]:
    anchor_cfg = _cfg_mapping(cfg.get("anchor_data", None))
    has_cli_anchor = any(
        getattr(args, name, None) is not None
        for name in (
            "anchor_root",
            "train_anchors",
            "val_anchors",
            "test_anchors",
            "train_frame_index",
            "val_frame_index",
            "test_frame_index",
            "frames_root",
        )
    )
    root_value = args.anchor_root or anchor_cfg.get("root") or cfg.get("anchor_root", None)
    if not anchor_cfg and not has_cli_anchor and root_value is None:
        return None

    root = _resolve_optional_path(root_value)
    frames_root = _resolve_optional_path(
        args.frames_root or anchor_cfg.get("frames_root") or cfg.get("frames_root", None)
    )

    required_set = set(str(x) for x in required_splits)
    splits: Dict[str, Dict[str, Optional[Path]]] = {}
    for split in ("train", "val", "test"):
        anchor_value = (
            getattr(args, f"{split}_anchors", None)
            or anchor_cfg.get(f"{split}_anchors")
            or anchor_cfg.get(f"{split}_anchor_csv")
        )
        if anchor_value is None and root is not None:
            anchor_value = f"{split}_anchors.csv"
        frame_index_value = (
            getattr(args, f"{split}_frame_index", None)
            or anchor_cfg.get(f"{split}_frame_index")
            or anchor_cfg.get(f"{split}_frame_index_csv")
        )
        if frame_index_value is None and root is not None:
            frame_index_value = f"{split}_frame_index.csv"
        anchor_path = _resolve_optional_path(anchor_value, base_dir=root)
        frame_index_path = _resolve_optional_path(frame_index_value, base_dir=root)
        if split not in required_set:
            if anchor_path is not None and not anchor_path.exists():
                anchor_path = None
            if frame_index_path is not None and not frame_index_path.exists():
                frame_index_path = None
        splits[split] = {
            "anchors": anchor_path,
            "frame_index": frame_index_path,
        }

    missing = []
    for split in required_splits:
        path = splits.get(split, {}).get("anchors")
        if path is None or not Path(path).exists():
            missing.append(f"{split}_anchors={path}")
        frame_index = splits.get(split, {}).get("frame_index")
        if frame_index is not None and not Path(frame_index).exists():
            splits[split]["frame_index"] = None
    if missing:
        raise FileNotFoundError("Missing required anchor inputs for Galar 3D: " + ", ".join(missing))

    return {"root": root, "frames_root": frames_root, "splits": splits}


def _clip_settings(cfg: Any) -> Dict[str, Any]:
    clip_cfg = cfg.get("clip", {})
    return {
        "clip_len": int(cfg.get("clip_len", clip_cfg.get("clip_len", 8))),
        "temporal_stride": int(cfg.get("temporal_stride", clip_cfg.get("temporal_stride", 1))),
        "anchor_stride": int(clip_cfg.get("anchor_stride", 1)),
        "train_sample_mode": str(clip_cfg.get("train_sample_mode", clip_cfg.get("sample_mode", "stride"))),
        "eval_sample_mode": str(clip_cfg.get("eval_sample_mode", clip_cfg.get("sample_mode", "stride"))),
        "pad_mode": str(cfg.get("pad_mode", clip_cfg.get("pad_mode", "edge"))),
    }


def _override_dataset_cfg(
    cfg: Any,
    *,
    subset: str,
    clip_csv: Path,
    frame_csv: Path,
    task_name: str,
) -> None:
    key = "train_dataloader" if subset == "train" else "val_dataloader" if subset == "val" else "test_dataloader"
    dataloader_cfg = cfg.get(key)
    if dataloader_cfg is None:
        if subset == "test":
            return
        raise KeyError(f"Config missing '{key}'.")
    ds_cfg = _get_dataset_cfg(dataloader_cfg)

    clip_cfg = _clip_settings(cfg)
    ds_cfg["type"] = "Galar3DDataset"
    ds_cfg["manifest_csv"] = str(clip_csv.resolve())
    ds_cfg["full_frame_manifest_csv"] = str(frame_csv.resolve())
    ds_cfg["task_name"] = str(task_name)
    ds_cfg["clip_len"] = int(clip_cfg["clip_len"])
    ds_cfg["temporal_stride"] = int(clip_cfg["temporal_stride"])
    ds_cfg["pad_mode"] = str(clip_cfg["pad_mode"])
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
    ds_cfg["validation_samples"] = int(cfg.get("validation_samples", 8 if subset == "train" else 4))

    for obsolete in ("ann_file", "data_prefix", "pipeline", "filename_tmpl", "start_index", "test_mode"):
        ds_cfg.pop(obsolete, None)


def _override_anchor_dataset_cfg(
    cfg: Any,
    *,
    subset: str,
    anchor_csv: Path,
    frame_index_csv: Optional[Path],
    frames_root: Optional[Path],
    dataloader_subset: Optional[str] = None,
) -> None:
    """Point one dataloader config at one split's data.

    `subset` selects the *data*: the context target manifest, the anchor CSV and the dataset's own
    split flag. `dataloader_subset` selects which dataloader config slot receives it, and defaults
    to `subset`. They differ during evaluation: the MMEngine runner always evaluates through
    `val_dataloader`, so evaluating the test split means writing test data into the val slot.
    """
    slot = str(dataloader_subset if dataloader_subset is not None else subset)
    key = "train_dataloader" if slot == "train" else "val_dataloader" if slot == "val" else "test_dataloader"
    dataloader_cfg = cfg.get(key)
    if dataloader_cfg is None:
        if slot == "test":
            return
        raise KeyError(f"Config missing '{key}'.")

    ds_cfg = _get_dataset_cfg(dataloader_cfg)
    clip_cfg = _clip_settings(cfg)
    target_columns = cfg.get("target_columns", None)
    if target_columns is None:
        anchor_cfg = cfg.get("anchor_data", {})
        target_columns = anchor_cfg.get("target_columns", None) if isinstance(anchor_cfg, dict) else None
    temporal_storage = str(cfg.get("temporal_storage", "") or "").strip().lower()
    if temporal_storage == "context_block_wds":
        context_root = cfg.get("context_block_root", None)
        if context_root is None:
            raise ValueError("temporal_storage=context_block_wds requires --context_block_root or cfg.context_block_root.")
        target_manifest = anchor_csv.parent / f"{subset}_context_targets.csv"
        if not target_manifest.exists():
            raise FileNotFoundError(f"Missing context target manifest for split='{subset}': {target_manifest}")
        ds_cfg.clear()
        task_name = str(cfg.get("task_name", "pathology_coarse_mvp"))
        task_type = str(get_task_spec(task_name)["task_type"])
        ds_cfg.update(
            dict(
                type="GalarContextBlockDataset",
                target_manifest_csv=str(target_manifest.resolve()),
                context_block_root=str(Path(str(context_root)).resolve()),
                mode="clip",
                clip_len=int(clip_cfg["clip_len"]),
                temporal_stride=int(clip_cfg["temporal_stride"]),
                clip_order=str(cfg.get("clip_order", clip_cfg.get("clip_order", "normal"))),
                relative_offsets=(
                    [int(v) for v in cfg.get("relative_offsets")] if cfg.get("relative_offsets", None) is not None else None
                ),
                split=str(subset),
                output_mode="mmaction",
                image_size=int(cfg.get("image_size", 224)),
                resize_short=int(cfg.get("resize_short", 256)),
                pre_resized_input=bool(cfg.get("pre_resized_input", True)),
                input_already_image_size=cfg.get("input_already_image_size", None),
                normalize=bool(cfg.get("dataset_normalize", False)),
                target_columns=list(target_columns) if target_columns is not None else None,
                task_type=task_type,
                class_column=str(cfg.get("class_column", "section_id")),
                max_open_archives=int(cfg.get("max_open_archives", 128)),
                max_cached_blocks=int(cfg.get("context_block_cache_size", 16)),
            )
        )
        return
    ds_cfg.clear()
    task_name = str(cfg.get("task_name", "pathology_coarse_mvp"))
    task_type = str(get_task_spec(task_name)["task_type"])
    ds_cfg.update(
        dict(
            type="PathologyCoarseAnchorDataset",
            anchor_csv=str(anchor_csv.resolve()),
            full_frame_index_csv=str(frame_index_csv.resolve()) if frame_index_csv is not None else None,
            frames_root=str(frames_root.resolve()) if frames_root is not None else None,
            mode="clip",
            clip_len=int(clip_cfg["clip_len"]),
            temporal_stride=int(clip_cfg["temporal_stride"]),
            clip_order=str(cfg.get("clip_order", clip_cfg.get("clip_order", "normal"))),
            split=str(subset),
            output_mode="mmaction",
            image_size=int(cfg.get("image_size", 224)),
            resize_short=int(cfg.get("resize_short", 256)),
            pre_resized_input=bool(cfg.get("pre_resized_input", False)),
            input_already_image_size=cfg.get("input_already_image_size", None),
            normalize=bool(cfg.get("dataset_normalize", False)),
            target_columns=list(target_columns) if target_columns is not None else None,
            task_type=task_type,
            class_column=str(cfg.get("class_column", "section_class")),
            max_open_archives=int(cfg.get("max_open_archives", 128)),
        )
    )


def _sampler_mode(cfg: Any) -> str:
    sampler_cfg = cfg.get("sampler", {})
    if not isinstance(sampler_cfg, dict):
        sampler_cfg = {}
    return str(sampler_cfg.get("mode", cfg.get("sampler_mode", "random"))).strip().lower()


def _effective_global_batch_size(cfg: Any, *, batch_size: int) -> int:
    global_batch = cfg.get("global_batch_size", None)
    if global_batch is not None and int(global_batch) > 0:
        return int(global_batch)
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    return int(batch_size) * world_size


def _csv_data_row_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _retarget_iter_schedulers(cfg: Any, *, total_steps: int) -> None:
    schedulers = cfg.get("param_scheduler", None)
    if not isinstance(schedulers, list):
        return
    for item in schedulers:
        if not isinstance(item, dict) or bool(item.get("by_epoch", False)):
            continue
        sched_type = str(item.get("type", "")).strip().lower()
        if sched_type in {"cosineannealinglr", "polylr"}:
            item["end"] = int(total_steps)
        elif sched_type == "linearlr" and int(item.get("end", 0) or 0) > int(total_steps):
            item["end"] = int(total_steps)


def _check_no_replacement_pass_coverage(
    *,
    dataset_len: int,
    batch_size: int,
    total_steps: int,
    num_passes: float,
    sampler_mode: str,
) -> None:
    if num_passes <= 0:
        return
    if sampler_mode not in {
        "shuffled_no_replacement",
        "global_shuffled_no_replacement",
        "shuffle_no_replacement",
        "no_replacement",
        "shard_local_shuffled_no_replacement",
        "tar_local_shuffled_no_replacement",
        "shard_local_no_replacement",
    }:
        return
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    rank = int(os.environ.get("RANK", "0"))
    global_slots = int(total_steps) * int(batch_size) * world_size
    required_global = int(math.ceil(float(num_passes) * float(dataset_len)))
    if global_slots < required_global:
        raise ValueError(
            f"Sampler coverage check failed: global_slots={global_slots} < required={required_global} "
            f"for num_passes={num_passes} dataset_len={dataset_len}."
        )
    assigned_this_rank = len(range(rank, int(dataset_len), world_size))
    local_slots = int(total_steps) * int(batch_size)
    required_local = int(math.ceil(float(num_passes) * float(assigned_this_rank)))
    if local_slots < required_local:
        raise ValueError(
            f"Sampler coverage check failed on rank={rank}: local_slots={local_slots} < required={required_local}."
        )
    if rank == 0:
        LOGGER.info(
            "Sampler coverage check passed: mode=%s num_passes=%.3f train_samples=%d global_slots=%d extra_slots=%d",
            sampler_mode,
            float(num_passes),
            int(dataset_len),
            int(global_slots),
            int(global_slots - required_global),
        )


def configure_anchor_training_sampler(
    cfg: Any,
    *,
    train_samples: Optional[int] = None,
    seed: Optional[int] = None,
) -> Tuple[str, int, int]:
    """Use the same anchor sampler contract as the 2D MVP trainer for MMAction."""
    train_loader = cfg.get("train_dataloader")
    if not isinstance(train_loader, dict):
        raise KeyError("Config missing train_dataloader for anchor sampler setup.")

    batch_size = int(train_loader.get("batch_size", cfg.get("batch_size", 1)))
    if batch_size <= 0:
        raise ValueError(f"train_dataloader.batch_size must be positive, got {batch_size}.")

    effective_batch = _effective_global_batch_size(cfg, batch_size=batch_size)
    steps_per_epoch = int(cfg.get("steps_per_epoch", 0))
    if steps_per_epoch <= 0 and train_samples is not None:
        steps_per_epoch = int(math.ceil(float(train_samples) / float(max(effective_batch, 1))))
    total_steps = int(cfg.get("total_steps", 0))
    num_passes = float(cfg.get("num_passes", 0) or 0)
    if num_passes > 0:
        if train_samples is None:
            raise ValueError("num_passes requires train anchor sample count.")
        total_steps = int(math.ceil(float(num_passes) * float(train_samples) / float(max(effective_batch, 1))))
        cfg.total_steps = int(total_steps)
        _retarget_iter_schedulers(cfg, total_steps=total_steps)
    if steps_per_epoch <= 0:
        raise ValueError("Anchor MMAction training requires steps_per_epoch > 0.")
    if total_steps <= 0:
        raise ValueError("Anchor MMAction training requires total_steps > 0.")

    mode = _sampler_mode(cfg)
    if mode in {"random", "random_replacement", "natural"}:
        sampler_type = "PathologyRandomReplacementSampler"
        mode = "random"
        replacement = True
    elif mode in {"balanced", "balanced_sampler"}:
        sampler_type = "PathologyBalancedSampler"
        mode = "balanced"
        replacement = True
    elif mode in {"shuffled_no_replacement", "shuffle_no_replacement", "no_replacement"}:
        sampler_type = "PathologyShuffledNoReplacementSampler"
        mode = "shuffled_no_replacement"
        replacement = False
    elif mode in {"global_shuffled_no_replacement"}:
        sampler_type = "PathologyShuffledNoReplacementSampler"
        mode = "shuffled_no_replacement"
        replacement = False
    elif mode in {"shard_local_shuffled_no_replacement", "tar_local_shuffled_no_replacement", "shard_local_no_replacement"}:
        sampler_type = "PathologyShardLocalNoReplacementSampler"
        mode = "shard_local_shuffled_no_replacement"
        replacement = False
    else:
        raise ValueError(f"Unsupported pathology anchor sampler mode for MMAction: {mode!r}")

    train_loader["sampler"] = dict(
        type=sampler_type,
        batch_size=batch_size,
        num_batches=total_steps,
        replacement=bool(replacement),
    )
    if seed is not None:
        train_loader["sampler"]["seed"] = int(seed)
    train_loader.pop("shuffle", None)

    val_mode = str(cfg.get("val_sampler_mode", "auto")).strip().lower()
    if val_mode not in {"default", "distributed", "interleaved", "none"}:
        val_loader = cfg.get("val_dataloader")
        if isinstance(val_loader, dict):
            if val_mode not in {"auto", "shard_contiguous", "shard_contiguous_distributed", "tar_contiguous"}:
                raise ValueError(f"Unsupported val_sampler_mode: {val_mode!r}")
            if mode == "shard_local_shuffled_no_replacement" or val_mode != "auto":
                val_loader["sampler"] = dict(type="PathologyShardContiguousDistributedValSampler")
                val_loader.pop("shuffle", None)

    validation_count = int(cfg.get("validation_count", 0) or 0)
    if validation_count > 0:
        val_interval = int(math.ceil(float(total_steps) / float(validation_count)))
    else:
        val_interval = int(cfg.get("val_interval_steps", steps_per_epoch))
    cfg.train_cfg = dict(
        type="IterBasedTrainLoop",
        max_iters=total_steps,
        val_interval=val_interval,
    )
    if cfg.get("log_processor") is None:
        cfg.log_processor = {}
    cfg.log_processor["by_epoch"] = False
    if train_samples is not None:
        _check_no_replacement_pass_coverage(
            dataset_len=int(train_samples),
            batch_size=batch_size,
            total_steps=total_steps,
            num_passes=float(cfg.get("num_passes", 0) or 0),
            sampler_mode=mode,
        )
    return mode, total_steps, steps_per_epoch


def _configure_model_for_task(cfg: Any, task_spec: Dict[str, Any]) -> int:
    task_type = str(task_spec["task_type"])
    if task_type not in MODEL_SUPPORTED_TASK_TYPES:
        raise NotImplementedError(
            "Galar 3D MMAction model config supports task types "
            f"{sorted(MODEL_SUPPORTED_TASK_TYPES)}, got '{task_type}'."
        )

    binary_output_mode = str(cfg.get("binary_output_mode", "ce")).strip().lower()
    binary_sigmoid = task_type == "binary" and binary_output_mode in {"sigmoid", "bce", "one_head", "single_output"}
    num_classes = 1 if binary_sigmoid else 2 if task_type == "binary" else int(task_spec["num_outputs"])
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise KeyError("Config missing model dict.")
    cls_head = model_cfg.get("cls_head")
    if not isinstance(cls_head, dict):
        raise KeyError("Config model is missing cls_head dict.")
    cls_head["num_classes"] = int(num_classes)
    if task_type == "multilabel" or binary_sigmoid:
        cls_head["multi_class"] = True
        loss_cfg = cfg.get("multilabel_loss", None)
        if isinstance(loss_cfg, dict):
            model_loss_cfg = dict(loss_cfg)
            model_loss_cfg.pop("max_pos_weight", None)
            if isinstance(model_loss_cfg.get("pos_weight"), str):
                if str(model_loss_cfg["pos_weight"]).strip().lower() == "auto":
                    model_loss_cfg.pop("pos_weight", None)
            cls_head["loss_cls"] = model_loss_cfg
        else:
            cls_head["loss_cls"] = dict(type="MultiLabelBCELoss", loss_weight=1.0)
        # Average logits first for sigmoid BCE tasks; probabilities are sigmoid-ed downstream.
        cls_head["average_clips"] = "score"
    elif task_type == "multiclass":
        cls_head["multi_class"] = False
        loss_cfg = cfg.get("loss", None)
        if not isinstance(loss_cfg, dict):
            loss_cfg = cls_head.get("loss_cls", None)
        if isinstance(loss_cfg, dict):
            model_loss_cfg = dict(loss_cfg)
            model_loss_cfg.pop("min_class_weight", None)
            model_loss_cfg.pop("max_class_weight", None)
            if isinstance(model_loss_cfg.get("class_weight"), str):
                if str(model_loss_cfg["class_weight"]).strip().lower() == "auto":
                    model_loss_cfg.pop("class_weight", None)
            cls_head["loss_cls"] = model_loss_cfg
        else:
            cls_head["loss_cls"] = dict(type="CrossEntropyLoss", loss_weight=1.0)
        cls_head["average_clips"] = "prob"
    cfg.num_classes = int(num_classes)
    return int(num_classes)


def _auto_multilabel_pos_weight(
    anchor_csv: Path,
    *,
    target_columns: Sequence[str],
    max_pos_weight: float,
) -> List[float]:
    columns = [str(col) for col in target_columns]
    if not columns:
        raise ValueError("Auto positive class weights require at least one target column.")
    df = pd.read_csv(anchor_csv, usecols=columns)
    weights: List[float] = []
    for col in columns:
        values = df[col].astype(float).to_numpy()
        pos = float(np.sum(values > 0))
        neg = float(values.size - pos)
        weight = neg / max(pos, 1.0)
        weights.append(float(min(max(weight, 1.0), float(max_pos_weight))))
    return weights


def _target_columns_from_cfg(cfg: Any, task_spec: Dict[str, Any]) -> List[str]:
    target_columns = cfg.get("target_columns", None)
    if target_columns is None:
        anchor_cfg = cfg.get("anchor_data", {})
        target_columns = anchor_cfg.get("target_columns", None) if isinstance(anchor_cfg, dict) else None
    if target_columns is None:
        target_columns = task_spec.get("label_names", [])
    return [str(col) for col in target_columns]


def _auto_multiclass_class_weight(
    anchor_csv: Path,
    *,
    class_column: str,
    num_classes: int,
    min_class_weight: float,
    max_class_weight: float,
) -> List[float]:
    df = pd.read_csv(anchor_csv, usecols=[class_column])
    labels = df[class_column].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=int(num_classes)).astype(float)
    total = float(np.sum(counts))
    weights: List[float] = []
    for count in counts[: int(num_classes)]:
        raw = total / (float(num_classes) * max(float(count), 1.0))
        weights.append(float(min(max(raw, float(min_class_weight)), float(max_class_weight))))
    return weights


def _multiclass_loss_cfg_from_cfg(cfg: Any) -> Optional[Dict[str, Any]]:
    loss_cfg = cfg.get("loss", None)
    if isinstance(loss_cfg, dict):
        return loss_cfg
    model_cfg = cfg.get("model", None)
    if isinstance(model_cfg, dict):
        cls_head = model_cfg.get("cls_head", None)
        if isinstance(cls_head, dict):
            head_loss = cls_head.get("loss_cls", None)
            if isinstance(head_loss, dict):
                return head_loss
    return None


def _resolve_auto_loss_weights(
    cfg: Any,
    *,
    anchor_paths: Optional[Dict[str, Any]],
    task_spec: Dict[str, Any],
) -> None:
    if str(task_spec["task_type"]) == "multiclass":
        loss_cfg = _multiclass_loss_cfg_from_cfg(cfg)
        if not isinstance(loss_cfg, dict):
            return
        class_weight = loss_cfg.get("class_weight", None)
        if not (isinstance(class_weight, str) and class_weight.strip().lower() == "auto"):
            return
        if anchor_paths is None:
            raise ValueError("loss.class_weight='auto' requires anchor training data.")
        train_anchor = Path(anchor_paths["splits"]["train"]["anchors"])
        class_column = str(cfg.get("class_column", "section_id"))
        weights = _auto_multiclass_class_weight(
            train_anchor,
            class_column=class_column,
            num_classes=int(task_spec["num_outputs"]),
            min_class_weight=float(loss_cfg.get("min_class_weight", 0.1)),
            max_class_weight=float(loss_cfg.get("max_class_weight", 20.0)),
        )
        loss_cfg["class_weight"] = weights
        loss_cfg.pop("min_class_weight", None)
        loss_cfg.pop("max_class_weight", None)
        LOGGER.info(
            "Auto multiclass CE class weights from '%s': %s",
            class_column,
            ", ".join(f"{idx}={weight:.4f}" for idx, weight in enumerate(weights)),
        )
        return

    loss_cfg = cfg.get("multilabel_loss", None)
    if not isinstance(loss_cfg, dict):
        return
    pos_weight = loss_cfg.get("pos_weight", None)
    if not (isinstance(pos_weight, str) and pos_weight.strip().lower() == "auto"):
        return
    if anchor_paths is None:
        raise ValueError("multilabel_loss.pos_weight='auto' requires anchor training data.")
    train_anchor = Path(anchor_paths["splits"]["train"]["anchors"])
    target_columns = _target_columns_from_cfg(cfg, task_spec)
    weights = _auto_multilabel_pos_weight(
        train_anchor,
        target_columns=target_columns,
        max_pos_weight=float(loss_cfg.get("max_pos_weight", 20.0)),
    )
    loss_cfg["pos_weight"] = weights
    loss_cfg.pop("max_pos_weight", None)
    LOGGER.info(
        "Auto positive class weights: %s",
        ", ".join(f"{col}={weight:.4f}" for col, weight in zip(target_columns, weights)),
    )


def _binary_sigmoid_enabled(cfg: Any, task_spec: Dict[str, Any]) -> bool:
    mode = str(cfg.get("binary_output_mode", "ce")).strip().lower()
    return str(task_spec["task_type"]) == "binary" and mode in {"sigmoid", "bce", "one_head", "single_output"}


def _sigmoid_scalar(value: Any) -> float:
    score = np.asarray(_to_numpy_1d(value), dtype=float).reshape(-1)
    if score.size == 0:
        raise ValueError("Empty score vector for sigmoid binary prediction.")
    # The single-output head returns a logit.
    raw = float(score[0])
    return float(1.0 / (1.0 + np.exp(-raw)))


def _extract_sigmoid_binary_pred_and_target(pred: Any) -> Tuple[float, int]:
    pred_score = _sample_get(pred, "pred_score")
    if pred_score is None:
        pred_score = _sample_get(pred, "score")
    if pred_score is None:
        raise ValueError("Prediction object does not contain pred_score/score.")

    gt_label = _sample_get(pred, "gt_label")
    if gt_label is None:
        gt_label = _sample_get(pred, "label")
    if gt_label is None:
        raise ValueError("Prediction object does not contain gt_label/label.")

    gt = _scalar_to_int(gt_label)
    if gt is None:
        target = np.asarray(_to_numpy_1d(gt_label), dtype=float).reshape(-1)
        if target.size == 0:
            raise ValueError("Prediction gt_label is empty.")
        gt = int(float(target[0]) > 0)
    return _sigmoid_scalar(pred_score), int(gt > 0)


def _extract_batch_gt_labels(data_batch: Any, *, task_spec: Dict[str, Any]) -> List[Any]:
    """Extract gt labels from one mmengine batch for preflight validation."""
    samples: Sequence[Any] = []
    if isinstance(data_batch, dict):
        maybe = data_batch.get("data_samples")
        if isinstance(maybe, (list, tuple)):
            samples = maybe

    task_type = str(task_spec["task_type"])
    labels: List[Any] = []
    for sample in samples:
        if task_type == "multilabel":
            expected_dim = int(len(task_spec["label_names"]))
            vec = _extract_multilabel_target(sample, expected_dim=expected_dim)
            if vec is None:
                raise RuntimeError("Failed to read multilabel gt_target from data_samples during preflight check.")
            labels.append(vec.astype(float).reshape(-1))
        else:
            gt_label = getattr(sample, "gt_label", None)
            if gt_label is None:
                getter = getattr(sample, "get", None)
                if callable(getter):
                    gt_label = getter("gt_label")
            if gt_label is None:
                raise RuntimeError("Failed to read gt_label from data_samples during preflight check.")

            if torch.is_tensor(gt_label):
                if gt_label.numel() == 0:
                    raise RuntimeError("Empty gt_label tensor in data_samples during preflight check.")
                labels.append(int(gt_label.reshape(-1)[0].item()))
            else:
                labels.append(int(gt_label))

    if not labels:
        raise RuntimeError("No gt labels found in preflight data batch.")
    return labels


def _infer_inputs_shape_ncthw(inputs: Any) -> Tuple[int, int, int, int, int]:
    """Infer logical (N,C,T,H,W) from mmengine batch `inputs`."""
    if torch.is_tensor(inputs):
        if inputs.ndim == 5:
            return tuple(int(x) for x in inputs.shape)
        if inputs.ndim == 6:
            n, s, c, t, h, w = [int(x) for x in inputs.shape]
            if s <= 0:
                raise RuntimeError(f"Invalid num_views dimension in inputs shape: {tuple(inputs.shape)}")
            return n * s, c, t, h, w
        raise RuntimeError(f"Expected inputs tensor shape (N,C,T,H,W) or (N,S,C,T,H,W), got {tuple(inputs.shape)}")

    if isinstance(inputs, (list, tuple)):
        if not inputs:
            raise RuntimeError("Train batch inputs list is empty.")

        # Some collate paths may wrap a single batched tensor in a list.
        if len(inputs) == 1 and torch.is_tensor(inputs[0]) and inputs[0].ndim == 5:
            return tuple(int(x) for x in inputs[0].shape)

        first = inputs[0]
        if not torch.is_tensor(first):
            raise RuntimeError(
                f"Train batch inputs must be tensor or list[Tensor], got list[{type(first).__name__}]."
            )
        if first.ndim == 5:
            s, c, t, h, w = [int(x) for x in first.shape]
            if s <= 0:
                raise RuntimeError(
                    f"For list-form inputs with 5D samples, num_views must be > 0, got {tuple(first.shape)}."
                )
            for idx, sample in enumerate(inputs):
                if not torch.is_tensor(sample):
                    raise RuntimeError(f"Train batch inputs[{idx}] is not a tensor: {type(sample).__name__}")
                if sample.ndim != 5:
                    raise RuntimeError(
                        f"Train batch inputs[{idx}] must be 5D (S,C,T,H,W), got shape={tuple(sample.shape)}."
                    )
                if tuple(int(x) for x in sample.shape) != (s, c, t, h, w):
                    raise RuntimeError(
                        "Inconsistent per-sample input shapes in list-form batch: "
                        f"first={(s, c, t, h, w)}, sample[{idx}]={tuple(int(x) for x in sample.shape)}."
                    )
            return int(len(inputs)) * s, c, t, h, w

        if first.ndim != 4:
            raise RuntimeError(
                "For list-form inputs, each sample must be (C,T,H,W), "
                f"got first sample shape={tuple(first.shape)}."
            )

        c, t, h, w = [int(x) for x in first.shape]
        for idx, sample in enumerate(inputs):
            if not torch.is_tensor(sample):
                raise RuntimeError(f"Train batch inputs[{idx}] is not a tensor: {type(sample).__name__}")
            if sample.ndim != 4:
                raise RuntimeError(
                    f"Train batch inputs[{idx}] must be 4D (C,T,H,W), got shape={tuple(sample.shape)}."
                )
            if tuple(int(x) for x in sample.shape) != (c, t, h, w):
                raise RuntimeError(
                    "Inconsistent per-sample input shapes in list-form batch: "
                    f"first={(c, t, h, w)}, sample[{idx}]={tuple(int(x) for x in sample.shape)}."
                )
        return int(len(inputs)), c, t, h, w

    raise RuntimeError(f"Expected tensor or list/tuple inputs in train batch, got {type(inputs).__name__}.")


def validate_train_batch_io(
    runner: Any,
    *,
    task_spec: Dict[str, Any],
    num_classes: int,
    expected_clip_len: int,
) -> None:
    """Preflight validation: dataset->batch->model path for one train batch."""
    dataloader_cfg = runner.cfg.get("train_dataloader")
    if dataloader_cfg is None:
        raise KeyError("Config missing train_dataloader for preflight validation.")

    dataloader = runner.build_dataloader(dataloader_cfg)
    try:
        LOGGER.info("[%s] Preflight dataloader fetch start", _rank_tag())
        data_batch = next(iter(dataloader))
        LOGGER.info("[%s] Preflight dataloader fetch end", _rank_tag())
    except StopIteration as exc:
        raise RuntimeError("Train dataloader produced zero batches in preflight validation.") from exc

    if not isinstance(data_batch, dict):
        raise RuntimeError(f"Unexpected train batch type: {type(data_batch).__name__}")
    if "inputs" not in data_batch:
        raise RuntimeError("Train batch is missing 'inputs'.")

    inputs = data_batch["inputs"]
    n, c, t, h, w = _infer_inputs_shape_ncthw(inputs)
    if n <= 0 or c <= 0 or t <= 0 or h <= 0 or w <= 0:
        raise RuntimeError(f"Invalid non-positive input shape in preflight: {(n, c, t, h, w)}")
    if t != int(expected_clip_len):
        raise RuntimeError(
            f"Clip length mismatch in preflight: expected T={expected_clip_len}, got T={t}. "
            "Check clip_len/temporal sampling config."
        )
    # Finite check for preflight inputs.
    if torch.is_tensor(inputs):
        if not torch.isfinite(inputs).all():
            raise RuntimeError(f"Non-finite values found in preflight inputs tensor ({_rank_tag()}).")
    elif isinstance(inputs, (list, tuple)):
        for idx, x in enumerate(inputs):
            if torch.is_tensor(x) and not torch.isfinite(x).all():
                raise RuntimeError(
                    f"Non-finite values found in preflight inputs[{idx}] ({_rank_tag()})."
                )

    task_type = str(task_spec["task_type"])
    labels = _extract_batch_gt_labels(data_batch, task_spec=task_spec)
    binary_sigmoid = _binary_sigmoid_enabled(runner.cfg, task_spec)
    if task_type == "multilabel":
        expected_dim = int(len(task_spec["label_names"]))
        for label_vec in labels:
            vec = np.asarray(label_vec, dtype=float).reshape(-1)
            if vec.size != expected_dim:
                raise RuntimeError(
                    f"Multilabel target size mismatch in preflight: expected={expected_dim}, got={vec.size}."
                )
            if not np.all(np.isfinite(vec)):
                raise RuntimeError("Non-finite values found in multilabel preflight targets.")
    elif binary_sigmoid:
        for label in labels:
            if int(label) not in {0, 1}:
                raise RuntimeError(f"Binary sigmoid label must be 0/1, got {label}.")
    else:
        for label in labels:
            if label < 0 or label >= int(num_classes):
                raise RuntimeError(
                    f"Label out of range in preflight batch: label={label}, num_classes={num_classes}."
                )

    model = _unwrap_model(runner.model)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        LOGGER.info("[%s] Preflight model.test_step start", _rank_tag())
        preds = model.test_step(data_batch)
        LOGGER.info("[%s] Preflight model.test_step end", _rank_tag())
        if not isinstance(preds, (list, tuple)):
            raise RuntimeError(
                f"Preflight predict output must be list/tuple, got {type(preds).__name__}."
            )
        if len(preds) != len(labels):
            raise RuntimeError(
                f"Preflight batch size mismatch: preds={len(preds)}, labels={len(labels)}."
            )
        expected_out_dim = (
            int(len(task_spec["label_names"]))
            if task_type == "multilabel"
            else 1
            if binary_sigmoid
            else int(num_classes)
        )
        for idx, pred in enumerate(preds):
            if task_type == "multilabel":
                prob_vec, _ = _extract_multilabel_pred_and_target(pred, expected_dim=expected_out_dim)
            elif binary_sigmoid:
                prob, _ = _extract_sigmoid_binary_pred_and_target(pred)
                prob_vec = np.asarray([prob], dtype=float)
            else:
                prob_vec, _ = _extract_pred_score_and_label(pred)
            if not np.all(np.isfinite(np.asarray(prob_vec, dtype=float).reshape(-1))):
                raise RuntimeError(
                    f"Non-finite prediction vector in preflight (sample={idx}, {_rank_tag()})."
                )
            out_dim = int(np.asarray(prob_vec).reshape(-1).size)
            if out_dim != expected_out_dim:
                raise RuntimeError(
                    "Preflight output dimension mismatch: "
                    f"sample={idx}, got={out_dim}, expected={expected_out_dim}. "
                    "Check model cls_head.num_classes and task configuration."
                )
    if was_training:
        model.train()

    if task_type == "multilabel":
        LOGGER.info(
            "Preflight batch check passed: shape=(%d,%d,%d,%d,%d) task_type=%s batch=%d num_outputs=%d",
            n,
            c,
            t,
            h,
            w,
            task_type,
            len(labels),
            int(len(task_spec["label_names"])),
        )
    else:
        LOGGER.info(
            "Preflight batch check passed: shape=(%d,%d,%d,%d,%d) labels=[min=%d max=%d] num_classes=%d",
            n,
            c,
            t,
            h,
            w,
            int(min(labels)),
            int(max(labels)),
            int(num_classes),
        )


def _save_best_checkpoint(
    runner: Any,
    checkpoint_path: Path,
    *,
    epoch: int,
    val_primary: float,
    val_loss: float,
) -> None:
    model = _unwrap_model(runner.model)
    state = {
        "meta": {
            "epoch": int(epoch),
            "iter": int(getattr(runner, "iter", -1)),
            "val_primary": float(val_primary),
            "val_loss": float(val_loss),
        },
        "state_dict": model.state_dict(),
    }
    torch.save(state, str(checkpoint_path))


def _multilabel_score_bce_loss(
    score_vec: Any,
    target_vec: Any,
    *,
    loss_cfg: Optional[Dict[str, Any]],
    from_logits: bool,
) -> float:
    """Compute validation BCE from emitted model scores without a second val pass.

    ``from_logits`` states whether ``score_vec`` holds logits or probabilities. The values
    themselves cannot tell: a logit may lie in [0, 1].
    """
    score = np.asarray(_to_numpy_1d(score_vec), dtype=float).reshape(-1)
    target = np.asarray(_to_float_vector(target_vec), dtype=float).reshape(-1)
    if score.size == 0 or target.size == 0 or score.size != target.size:
        return float("nan")
    if not np.all(np.isfinite(score)) or not np.all(np.isfinite(target)):
        return float("nan")

    cfg = dict(loss_cfg or {})
    loss_weight = float(cfg.get("loss_weight", 1.0))
    pos_weight_value = cfg.get("pos_weight", None)
    pos_weight_np: Optional[np.ndarray] = None
    if pos_weight_value is not None and not isinstance(pos_weight_value, str):
        pos_weight_np = np.asarray(pos_weight_value, dtype=float).reshape(-1)
        if pos_weight_np.size != score.size:
            pos_weight_np = None

    if not from_logits:
        prob = np.clip(score, 1e-7, 1.0 - 1e-7)
        positive_weight = np.ones_like(prob)
        if pos_weight_np is not None:
            positive_weight = pos_weight_np
        loss = -(
            positive_weight * target * np.log(prob)
            + (1.0 - target) * np.log(1.0 - prob)
        )
        return float(np.mean(loss) * loss_weight)

    score_t = torch.as_tensor(score.reshape(1, -1), dtype=torch.float32)
    target_t = torch.as_tensor(target.reshape(1, -1), dtype=torch.float32)
    pos_weight_t = (
        torch.as_tensor(pos_weight_np, dtype=torch.float32)
        if pos_weight_np is not None
        else None
    )
    loss_t = torch.nn.functional.binary_cross_entropy_with_logits(
        score_t,
        target_t,
        pos_weight=pos_weight_t,
        reduction="mean",
    )
    return float(loss_t.item() * loss_weight)


def configure_galar_multilabel_evaluator(
    cfg: Any,
    *,
    task_spec: Dict[str, Any],
    threshold: float,
    primary_metric_key: str,
    loss_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Use a BCE-aware MMEngine evaluator during 3D training validation."""
    task_type = str(task_spec["task_type"])
    if task_type not in {"binary", "multilabel"}:
        return

    from mmengine.evaluator import BaseMetric
    try:
        from mmaction.registry import METRICS
    except Exception:  # pragma: no cover - registry fallback for local checks.
        from mmengine.registry import METRICS

    class_name = "Galar3DBceMetric"
    label_names = [str(x) for x in task_spec.get("label_names", [])]
    expected_dim = 1 if task_type == "binary" else int(len(label_names))

    @METRICS.register_module(name=class_name, force=True)
    class Galar3DBceMetric(BaseMetric):
        def __init__(
            self,
            *,
            task_type: str,
            expected_dim: int,
            label_names: List[str],
            threshold: float = 0.5,
            primary_metric: str = "frame_macro_auprc",
            loss_cfg: Optional[Dict[str, Any]] = None,
            collect_device: str = "cpu",
            prefix: Optional[str] = None,
        ) -> None:
            super().__init__(collect_device=collect_device, prefix=prefix)
            self.task_type = str(task_type)
            self.expected_dim = int(expected_dim)
            self.label_names = [str(x) for x in label_names]
            self.threshold = float(threshold)
            self.primary_metric = str(primary_metric)
            self.loss_cfg = dict(loss_cfg or {})

        def process(self, data_batch: Any, data_samples: Sequence[Any]) -> None:
            for sample in data_samples:
                raw_score = _sample_get(sample, "pred_score")
                if raw_score is None:
                    raw_score = _sample_get(sample, "score")
                if self.task_type == "binary":
                    prob, gt = _extract_sigmoid_binary_pred_and_target(sample)
                    prob_vec = np.asarray([prob], dtype=float)
                    gt_vec = np.asarray([gt], dtype=float)
                else:
                    prob_vec, gt_vec = _extract_multilabel_pred_and_target(
                        sample,
                        expected_dim=self.expected_dim,
                    )
                val_loss = _multilabel_score_bce_loss(
                    raw_score if raw_score is not None else prob_vec,
                    gt_vec,
                    loss_cfg=self.loss_cfg,
                    from_logits=raw_score is not None,
                )
                self.results.append(
                    (
                        np.asarray(gt_vec, dtype=float).tolist(),
                        np.asarray(prob_vec, dtype=float).tolist(),
                        float(val_loss),
                    )
                )

        def compute_metrics(self, results: List[Any]) -> Dict[str, float]:
            if not results:
                return {"val_primary": float("nan")}
            y_true = np.asarray([row[0] for row in results], dtype=float)
            y_prob = np.asarray([row[1] for row in results], dtype=float)
            loss_values = np.asarray(
                [
                    float(row[2])
                    for row in results
                    if len(row) > 2 and math.isfinite(float(row[2]))
                ],
                dtype=float,
            )
            if self.task_type == "binary":
                metric_spec = {
                    "task_type": "binary",
                    "label_names": ["positive"],
                    "num_outputs": 1,
                }
                y_true_metric = y_true.reshape(-1).astype(int)
                y_prob_metric = y_prob.reshape(-1)
            else:
                metric_spec = {
                    "task_type": "multilabel",
                    "label_names": self.label_names,
                    "num_outputs": self.expected_dim,
                }
                y_true_metric = y_true
                y_prob_metric = y_prob
            summary = _compute_frame_summary(
                task_spec=metric_spec,
                y_true=y_true_metric,
                y_prob=y_prob_metric,
                threshold=self.threshold,
            )
            metrics: Dict[str, float] = {}
            for key, value in summary.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    metrics[str(key)] = float(value)
            metrics["val_loss"] = (
                float(np.mean(loss_values)) if loss_values.size > 0 else float("nan")
            )
            metrics["val_primary"] = _select_primary_metric(
                summary,
                primary_key=self.primary_metric,
            )
            return metrics

    metric_cfg = dict(
        type=class_name,
        task_type=task_type,
        expected_dim=int(expected_dim),
        label_names=label_names,
        threshold=float(threshold),
        primary_metric=str(primary_metric_key),
        loss_cfg=dict(loss_cfg or {}),
    )
    cfg.val_evaluator = dict(metric_cfg)
    cfg.test_evaluator = dict(metric_cfg)


def _distributed_validate_one_epoch(
    runner: Any,
    *,
    task_spec: Dict[str, Any],
    threshold: float,
    primary_metric_key: str,
) -> Tuple[float, float]:
    from mmengine.dist import all_gather_object, broadcast_object_list, is_main_process

    if getattr(runner, "val_loop", None) is None:
        raise RuntimeError("runner.val_loop is not available. A val_dataloader is required.")

    dataloader = runner.val_loop.dataloader
    model = _unwrap_model(runner.model)
    binary_sigmoid = _binary_sigmoid_enabled(runner.cfg, task_spec)

    y_true_rows: List[Any] = []
    y_prob_rows: List[Any] = []
    total_loss = 0.0
    total_samples = 0

    was_training = model.training
    model.eval()

    with torch.no_grad():
        for data_batch in dataloader:
            processed = model.data_preprocessor(data_batch, training=False)

            loss_outputs = model._run_forward(processed, mode="loss")
            if isinstance(loss_outputs, dict):
                loss_tensor, _ = model.parse_losses(loss_outputs)
            elif torch.is_tensor(loss_outputs):
                loss_tensor = loss_outputs
            else:
                raise TypeError(
                    "Unsupported loss output type during validation: "
                    f"{type(loss_outputs).__name__}"
                )
            if not torch.isfinite(loss_tensor):
                raise RuntimeError(f"Non-finite validation loss tensor detected ({_rank_tag()}).")

            preds = model._run_forward(processed, mode="predict")
            if not isinstance(preds, (list, tuple)):
                raise TypeError(f"Expected prediction outputs to be list/tuple, got {type(preds).__name__}")

            batch_size = len(preds)
            if batch_size == 0:
                continue

            total_loss += float(loss_tensor.detach().cpu().item()) * batch_size
            total_samples += batch_size

            for pred in preds:
                if task_spec["task_type"] == "multilabel":
                    expected_dim = int(len(task_spec["label_names"]))
                    prob_vec, gt_vec = _extract_multilabel_pred_and_target(pred, expected_dim=expected_dim)
                    if not np.all(np.isfinite(prob_vec)):
                        raise RuntimeError(f"Non-finite multilabel probs during validation ({_rank_tag()}).")
                    y_true_rows.append(np.asarray(gt_vec, dtype=float).tolist())
                    y_prob_rows.append(np.asarray(prob_vec, dtype=float).tolist())
                else:
                    if binary_sigmoid:
                        prob, gt = _extract_sigmoid_binary_pred_and_target(pred)
                        prob_vec = np.asarray([prob], dtype=float)
                    else:
                        prob_vec, gt = _extract_pred_score_and_label(pred)
                    if not np.all(np.isfinite(np.asarray(prob_vec, dtype=float).reshape(-1))):
                        raise RuntimeError(f"Non-finite probs during validation ({_rank_tag()}).")
                    y_true_rows.append(int(gt))
                    if task_spec["task_type"] == "binary":
                        y_prob_rows.append(float(prob_vec[0]) if binary_sigmoid else _binary_positive_prob(prob_vec))
                    else:
                        y_prob_rows.append(np.asarray(prob_vec, dtype=float).tolist())

    if was_training:
        model.train()

    if task_spec["task_type"] == "multilabel":
        y_true_payload = [np.asarray(x, dtype=float).tolist() for x in y_true_rows]
        y_prob_payload = [np.asarray(x, dtype=float).tolist() for x in y_prob_rows]
    else:
        y_true_payload = [int(x) for x in y_true_rows]
        y_prob_payload = [float(x) for x in y_prob_rows] if task_spec["task_type"] == "binary" else y_prob_rows

    local_payload: Dict[str, Any] = {
        "loss_sum": float(total_loss),
        "count": int(total_samples),
        "y_true": y_true_payload,
        "y_prob": y_prob_payload,
    }
    if bool(getattr(runner.cfg, "debug_log_sync", False)):
        LOGGER.warning(
            "[rank=%s] before all_gather_object(val_payload): local_count=%d",
            os.environ.get("RANK", "0"),
            int(total_samples),
        )
    gathered = all_gather_object(local_payload)
    if bool(getattr(runner.cfg, "debug_log_sync", False)):
        LOGGER.warning("[rank=%s] after  all_gather_object(val_payload)", os.environ.get("RANK", "0"))
    result_holder: List[Optional[Dict[str, float]]] = [None]

    if is_main_process():
        global_loss_sum = 0.0
        global_count = 0
        global_y_true: List[Any] = []
        global_y_prob: List[Any] = []
        for part in gathered:
            if part is None:
                continue
            global_loss_sum += float(part["loss_sum"])
            global_count += int(part["count"])
            if task_spec["task_type"] == "multilabel":
                global_y_true.extend(part["y_true"])
            else:
                global_y_true.extend(int(x) for x in part["y_true"])
            global_y_prob.extend(part["y_prob"])

        if global_count == 0:
            raise RuntimeError("Validation produced zero samples globally.")

        if task_spec["task_type"] == "binary":
            y_true = np.asarray(global_y_true, dtype=int)
            y_prob = np.asarray(global_y_prob, dtype=float).reshape(-1)
        elif task_spec["task_type"] == "multilabel":
            y_true = np.asarray(global_y_true, dtype=float)
            y_prob = np.asarray(global_y_prob, dtype=float)
        else:
            y_true = np.asarray(global_y_true, dtype=int)
            y_prob = np.asarray(global_y_prob, dtype=float)

        val_loss = float(global_loss_sum / global_count)
        summary = _compute_frame_summary(
            task_spec=task_spec,
            y_true=y_true,
            y_prob=y_prob,
            threshold=threshold,
        )
        val_primary = _select_primary_metric(summary, primary_key=primary_metric_key)
        result_holder[0] = {"val_loss": val_loss, "val_primary": val_primary}

    if bool(getattr(runner.cfg, "debug_log_sync", False)):
        LOGGER.warning("[rank=%s] before broadcast_object_list(val_result)", os.environ.get("RANK", "0"))
    broadcast_object_list(result_holder, src=0)
    if bool(getattr(runner.cfg, "debug_log_sync", False)):
        LOGGER.warning("[rank=%s] after  broadcast_object_list(val_result)", os.environ.get("RANK", "0"))
    result = result_holder[0]
    if result is None:
        raise RuntimeError("Failed to broadcast validation results.")
    return float(result["val_loss"]), float(result["val_primary"])


def register_monitor_hook(
    cfg: Any,
    *,
    checkpoints_dir: Path,
    task_spec: Dict[str, Any],
    threshold: float,
    primary_metric_key: str,
    early_stop_patience: int,
    enable_early_stopping: bool,
    force_final_validation: bool,
    resuming: bool = False,
) -> None:
    from mmengine.dist import is_main_process
    from mmengine.hooks import Hook
    from mmengine.registry import HOOKS

    @HOOKS.register_module(force=True)
    class Galar3DValMonitorHook(Hook):
        priority = "LOW"

        def __init__(self) -> None:
            super().__init__()
            self.best_primary = float("-inf")
            self.best_val_loss = float("inf")
            self.bad_epochs = 0
            self.best_ckpt_path = checkpoints_dir / "best_primary.pth"
            self.last_val_iter: Optional[int] = None
            if resuming and self.best_ckpt_path.exists():
                try:
                    meta = torch.load(str(self.best_ckpt_path), map_location="cpu", weights_only=False).get("meta", {})
                    if "val_primary" in meta:
                        self.best_primary = float(meta["val_primary"])
                    if "val_loss" in meta:
                        self.best_val_loss = float(meta["val_loss"])
                    LOGGER.info(
                        "[Galar3DMonitor] Resuming: restored best_primary=%.6f (val_loss=%.6f) from %s",
                        self.best_primary,
                        self.best_val_loss,
                        self.best_ckpt_path,
                    )
                except Exception as exc:  # pragma: no cover - best file unreadable; keep fresh tracking
                    LOGGER.warning("[Galar3DMonitor] Could not restore best metric from %s: %s", self.best_ckpt_path, exc)

        def _validation_position(self, runner: Any) -> Tuple[int, int]:
            iter_num = int(getattr(runner, "iter", 0))
            train_cfg = {}
            runner_cfg = getattr(runner, "cfg", None)
            if runner_cfg is not None and hasattr(runner_cfg, "get"):
                train_cfg = runner_cfg.get("train_cfg", {}) or {}
            val_interval = int(train_cfg.get("val_interval", 0) or 0)
            if val_interval > 0 and iter_num > 0:
                validation_num = int(math.ceil(float(iter_num) / float(val_interval)))
                return iter_num, max(1, validation_num)
            return iter_num, int(getattr(runner, "epoch", 0)) + 1

        def after_val_epoch(self, runner: Any, metrics: Optional[Dict[str, Any]] = None) -> None:
            iter_num, validation_num = self._validation_position(runner)
            self.last_val_iter = iter_num
            metrics = dict(metrics or {})
            if "val_primary" in metrics:
                val_primary = float(metrics["val_primary"])
                val_loss = float(metrics.get("val_loss", float("nan")))
            else:
                val_loss, val_primary = _distributed_validate_one_epoch(
                    runner=runner,
                    task_spec=task_spec,
                    threshold=threshold,
                    primary_metric_key=primary_metric_key,
                )

            val_loss_text = f"{val_loss:.6f}" if math.isfinite(val_loss) else "n/a"
            LOGGER.info(
                "[Galar3DMonitor] step=%d validation=%d val_loss=%s val_primary=%.6f",
                iter_num,
                validation_num,
                val_loss_text,
                val_primary,
            )

            if val_primary > self.best_primary:
                self.best_primary = float(val_primary)
                if is_main_process():
                    _save_best_checkpoint(
                        runner=runner,
                        checkpoint_path=self.best_ckpt_path,
                        epoch=validation_num,
                        val_primary=val_primary,
                        val_loss=val_loss,
                    )
                    LOGGER.info(
                        "[Galar3DMonitor] New best_primary at validation %d step %d: %.6f -> saved %s",
                        validation_num,
                        iter_num,
                        val_primary,
                        self.best_ckpt_path,
                    )

            if math.isfinite(val_loss) and val_loss < self.best_val_loss:
                self.best_val_loss = float(val_loss)
                if enable_early_stopping:
                    self.bad_epochs = 0
            elif math.isfinite(val_loss) and enable_early_stopping:
                self.bad_epochs += 1
                if enable_early_stopping and self.bad_epochs >= early_stop_patience:
                    LOGGER.info(
                        "[Galar3DMonitor] Early stopping triggered at validation %d "
                        "because val_loss did not improve for %d validations.",
                        validation_num,
                        early_stop_patience,
                    )
                    _set_stop_flag(runner)

        def after_train(self, runner: Any) -> None:
            if not force_final_validation:
                return
            final_iter = int(getattr(runner, "iter", 0))
            if final_iter <= 0 or self.last_val_iter == final_iter:
                return

            LOGGER.info(
                "[Galar3DMonitor] Running final training validation at iter=%d "
                "because the final step was not covered by val_interval.",
                final_iter,
            )
            val_loss, val_primary = _distributed_validate_one_epoch(
                runner=runner,
                task_spec=task_spec,
                threshold=threshold,
                primary_metric_key=primary_metric_key,
            )
            self.last_val_iter = final_iter
            if val_primary > self.best_primary:
                self.best_primary = float(val_primary)
                _, validation_num = self._validation_position(runner)
                if is_main_process():
                    _save_best_checkpoint(
                        runner=runner,
                        checkpoint_path=self.best_ckpt_path,
                        epoch=validation_num,
                        val_primary=val_primary,
                        val_loss=val_loss,
                    )
                    LOGGER.info(
                        "[Galar3DMonitor] New best_primary at final iter %d: %.6f -> saved %s",
                        final_iter,
                        val_primary,
                        self.best_ckpt_path,
                    )

    if cfg.get("custom_hooks") is None:
        cfg.custom_hooks = []
    cfg.custom_hooks.append(dict(type="Galar3DValMonitorHook"))


def register_debug_finite_hook(cfg: Any, *, log_interval: int = 50) -> None:
    """Register a debug hook that fails fast on non-finite train loss/gradients."""
    from mmengine.hooks import Hook
    from mmengine.registry import HOOKS

    class_name = "Galar3DDebugFiniteHook"

    @HOOKS.register_module(name=class_name, force=True)
    class Galar3DDebugFiniteHook(Hook):
        priority = "VERY_HIGH"

        def __init__(self, log_interval: int = 50) -> None:
            super().__init__()
            self.log_interval = max(1, int(log_interval))

        def after_train_iter(
            self,
            runner: Any,
            batch_idx: int,
            data_batch: Optional[Dict[str, Any]] = None,
            outputs: Optional[Any] = None,
        ) -> None:
            iter_id = int(getattr(runner, "iter", -1))
            rank = os.environ.get("RANK", "0")
            local_rank = os.environ.get("LOCAL_RANK", "0")

            loss_tensor: Optional[torch.Tensor] = None
            if torch.is_tensor(outputs):
                loss_tensor = outputs
            elif isinstance(outputs, dict):
                if torch.is_tensor(outputs.get("loss", None)):
                    loss_tensor = outputs["loss"]
                elif isinstance(outputs.get("log_vars", None), dict):
                    lv = outputs["log_vars"]
                    for key in ("loss", "loss_cls", "loss_total"):
                        if key in lv:
                            try:
                                val = float(lv[key])
                            except Exception as exc:
                                raise RuntimeError(
                                    f"[rank={rank}/local_rank={local_rank}] "
                                    f"Cannot parse log_vars['{key}'] at iter={iter_id}: {exc}"
                                ) from exc
                            if not math.isfinite(val):
                                raise RuntimeError(
                                    f"[rank={rank}/local_rank={local_rank}] "
                                    f"Non-finite train loss in log_vars['{key}']={val} at iter={iter_id}."
                                )
                            break

            if loss_tensor is not None:
                if not torch.isfinite(loss_tensor.detach()).all():
                    loss_dbg = float(loss_tensor.detach().float().mean().cpu().item())
                    raise RuntimeError(
                        f"[rank={rank}/local_rank={local_rank}] "
                        f"Non-finite train loss tensor at iter={iter_id} (mean={loss_dbg})."
                    )

            model = _unwrap_model(runner.model)
            bad_grad_name: Optional[str] = None
            bad_grad_stats: Optional[Tuple[float, float]] = None
            for name, param in model.named_parameters():
                grad = param.grad
                if grad is None:
                    continue
                if not torch.isfinite(grad).all():
                    g = grad.detach().float()
                    bad_grad_name = str(name)
                    bad_grad_stats = (
                        float(torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0).mean().cpu().item()),
                        float(torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0).abs().max().cpu().item()),
                    )
                    break
            if bad_grad_name is not None:
                mean_val, max_val = bad_grad_stats if bad_grad_stats is not None else (float("nan"), float("nan"))
                raise RuntimeError(
                    f"[rank={rank}/local_rank={local_rank}] Non-finite gradient detected at iter={iter_id}: "
                    f"param={bad_grad_name}, grad_mean={mean_val:.6g}, grad_abs_max={max_val:.6g}."
                )

            if (iter_id + 1) % self.log_interval == 0:
                LOGGER.info(
                    "[rank=%s/local_rank=%s] train_iter=%d finite-check passed",
                    rank,
                    local_rank,
                    iter_id + 1,
                )

    if cfg.get("custom_hooks") is None:
        cfg.custom_hooks = []
    cfg.custom_hooks.append(dict(type=class_name, log_interval=int(log_interval)))


def write_selected_checkpoint_info(
    out_dir: Path,
    *,
    run_id: str,
    checkpoint_path: Path,
    seed: int,
    task_name: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "seed": int(seed),
        "task_name": str(task_name),
        "selected_checkpoint": str(checkpoint_path.resolve()),
    }
    (out_dir / "selected_checkpoint.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _runner_train_sampler_summary(runner: Any) -> Optional[Dict[str, Any]]:
    train_loop = getattr(runner, "train_loop", None)
    dataloader = getattr(train_loop, "dataloader", None)
    candidates = []
    if dataloader is not None:
        candidates.append(getattr(dataloader, "sampler", None))
        batch_sampler = getattr(dataloader, "batch_sampler", None)
        candidates.append(batch_sampler)
        candidates.append(getattr(batch_sampler, "sampler", None))

    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "summary"):
            summary = candidate.summary()
            if isinstance(summary, dict):
                return dict(summary)
    return None


def main() -> int:
    args = parse_args()
    setup_logging()
    if args.debug_log_sync:
        # In sync-debug mode, show INFO logs on every rank.
        logging.getLogger().setLevel(logging.INFO)
        logging.getLogger("mmengine").setLevel(logging.INFO)
        logging.getLogger("train_galar_3d").setLevel(logging.INFO)
    register_mmaction_modules()

    try:
        from mmengine.config import Config
        from mmengine.dist import all_gather_object, barrier, broadcast_object_list, is_main_process
        from mmengine.runner import Runner
    except ImportError as exc:
        raise RuntimeError("Missing dependency: mmengine (and mmaction2) are required.") from exc

    config_path = args.config.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = Config.fromfile(str(config_path))
    apply_cli_overrides(cfg, args)
    apply_global_batch_size(cfg)
    if int(args.debug_max_samples_per_split) > 0:
        LOGGER.warning(
            "debug_max_samples_per_split=%d is ignored in train/eval phase. "
            "Build a debug anchor set before training.",
            int(args.debug_max_samples_per_split),
        )
    if args.debug_log_sync:
        cfg.debug_log_sync = True

    task_name = str(cfg.get("task_name", "anomaly_binary"))
    task_spec = get_task_spec(task_name)
    if task_spec["task_type"] not in TRAIN_SUPPORTED_TASK_TYPES:
        raise NotImplementedError(
            "Galar 3D MMAction training currently supports task types "
            f"{sorted(TRAIN_SUPPORTED_TASK_TYPES)}, got '{task_spec['task_type']}'."
        )
    num_classes = _configure_model_for_task(cfg, task_spec)

    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
    elif cfg.get("work_dir") is not None:
        work_dir = Path(str(cfg.work_dir)).resolve()
    else:
        work_dir = (PROJECT_ROOT / "outputs" / "galar3d_default").resolve()

    run_id = args.run_id or work_dir.name
    checkpoints_dir = work_dir / "checkpoints"
    metrics_dir = work_dir / "metrics"
    anchor_paths = resolve_anchor_data_paths(cfg, args, required_splits=("train", "val"))
    runtime_dir = None
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    sampler_mode = "natural"
    configured_total_steps = 0
    configured_steps_per_epoch = 0
    if anchor_paths is not None:
        runtime_info = {}
        for subset in ("train", "val"):
            split_info = anchor_paths["splits"][subset]
            _override_anchor_dataset_cfg(
                cfg,
                subset=subset,
                anchor_csv=Path(split_info["anchors"]),
                frame_index_csv=Path(split_info["frame_index"]) if split_info.get("frame_index") is not None else None,
                frames_root=anchor_paths.get("frames_root"),
            )
            runtime_info[subset] = {
                "frame_csv": Path(split_info["frame_index"]) if split_info.get("frame_index") is not None else Path(""),
                "clip_csv": Path(split_info["anchors"]),
                "num_rows": -1,
                "num_studies": -1,
            }
        train_samples = _csv_data_row_count(Path(anchor_paths["splits"]["train"]["anchors"]))
        sampler_mode, configured_total_steps, configured_steps_per_epoch = configure_anchor_training_sampler(
            cfg,
            train_samples=train_samples,
            seed=int(args.seed),
        )
    else:
        runtime_dir = resolve_prepared_runtime_dir(cfg, args)
        runtime_info = load_prepared_galar_3d_info(runtime_dir)
        _override_dataset_cfg(
            cfg,
            subset="train",
            clip_csv=runtime_info["train"]["clip_csv"],
            frame_csv=runtime_info["train"]["frame_csv"],
            task_name=task_name,
        )
        _override_dataset_cfg(
            cfg,
            subset="val",
            clip_csv=runtime_info["val"]["clip_csv"],
            frame_csv=runtime_info["val"]["frame_csv"],
            task_name=task_name,
        )
        _override_dataset_cfg(
            cfg,
            subset="test",
            clip_csv=runtime_info["test"]["clip_csv"],
            frame_csv=runtime_info["test"]["frame_csv"],
            task_name=task_name,
        )

    _resolve_auto_loss_weights(cfg, anchor_paths=anchor_paths, task_spec=task_spec)
    _configure_model_for_task(cfg, task_spec)

    LOGGER.info("Using config: %s", config_path)
    LOGGER.info("Task: %s (type=%s, num_classes=%d)", task_name, task_spec["task_type"], num_classes)
    LOGGER.info("Work directory: %s", work_dir)
    if anchor_paths is not None:
        LOGGER.info("Anchor data root: %s", anchor_paths.get("root"))
    else:
        LOGGER.info("Prepared runtime directory: %s", runtime_dir)
    LOGGER.info(
        "Runtime manifests: train=%s (%d rows) val=%s (%d rows)",
        runtime_info["train"]["clip_csv"],
        runtime_info["train"]["num_rows"],
        runtime_info["val"]["clip_csv"],
        runtime_info["val"]["num_rows"],
    )
    if anchor_paths is not None:
        LOGGER.info(
            "Training sampler: mode=%s total_steps=%d steps_per_epoch=%d",
            sampler_mode,
            configured_total_steps,
            configured_steps_per_epoch,
        )

    configure_runtime(
        cfg,
        work_dir=work_dir,
        checkpoints_dir=checkpoints_dir,
        seed=args.seed,
        deterministic=args.deterministic,
    )
    if bool(cfg.get("skip_validation", False)):
        cfg.val_cfg = None
        cfg.val_dataloader = None
        cfg.val_evaluator = None
        LOGGER.warning("skip_validation=True: disabled MMEngine validation during training.")
    _enable_amp_if_requested(cfg, enabled=bool(args.amp))
    if args.debug_num_workers is not None:
        debug_workers = int(args.debug_num_workers)
        if debug_workers < 0:
            raise ValueError("--debug-num-workers must be >= 0.")
        for key in ("train_dataloader", "val_dataloader", "test_dataloader"):
            loader_cfg = cfg.get(key)
            if not isinstance(loader_cfg, dict):
                continue
            loader_cfg["num_workers"] = debug_workers
            loader_cfg["persistent_workers"] = bool(debug_workers > 0)
    if args.debug_find_unused_parameters:
        cfg.model_wrapper_cfg = dict(
            type="MMDistributedDataParallel",
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
    prepare_x3d_backbone_pretrained_checkpoint(cfg)

    resume_ckpt = None
    if args.resume_from is not None:
        resume_ckpt = args.resume_from.resolve()
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"resume_from checkpoint not found: {resume_ckpt}")
    elif bool(args.auto_resume):
        resume_ckpt = find_auto_resume_checkpoint(work_dir=work_dir, checkpoints_dir=checkpoints_dir)
        if resume_ckpt is not None:
            LOGGER.info("Auto-resuming 3D training from %s", resume_ckpt)
        else:
            LOGGER.info(
                "auto_resume=True but no training checkpoint was found under %s or %s; starting from scratch.",
                checkpoints_dir,
                work_dir,
            )

    if resume_ckpt is not None:
        cfg.resume = True
        cfg.load_from = str(resume_ckpt)
        # MMEngine resume checkpoints hold optimizer/scheduler/message-hub state (numpy objects), which
        # torch>=2.6's default weights_only=True refuses to unpickle. These are our own local files.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        LOGGER.info("Resume checkpoint detected; set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 for this process.")

    metrics_cfg = cfg.get("metrics", {})
    threshold = float(metrics_cfg.get("threshold", cfg.get("threshold", 0.5)))
    primary_metric = str(metrics_cfg.get("primary_metric", "frame_f1"))
    early_stop_patience = int(args.early_stop_patience or cfg.get("early_stop_patience", 10))
    enable_early_stopping = bool(cfg.get("enable_early_stopping", anchor_paths is None))
    force_final_validation = bool(cfg.get("force_final_validation", anchor_paths is not None))

    configure_galar_multilabel_evaluator(
        cfg,
        task_spec=task_spec,
        threshold=threshold,
        primary_metric_key=primary_metric,
        loss_cfg=cfg.get("multilabel_loss", None),
    )

    if not args.debug_disable_monitor_hook:
        register_monitor_hook(
            cfg,
            checkpoints_dir=checkpoints_dir,
            task_spec=task_spec,
            threshold=threshold,
            primary_metric_key=primary_metric,
            early_stop_patience=early_stop_patience,
            enable_early_stopping=enable_early_stopping,
            force_final_validation=force_final_validation,
            resuming=resume_ckpt is not None,
        )
    else:
        LOGGER.warning("Debug mode: Galar3DValMonitorHook is disabled.")
    if args.debug_check_train_finite:
        register_debug_finite_hook(cfg, log_interval=int(args.debug_train_log_interval))
        LOGGER.warning(
            "Debug mode: enabled per-iteration finite checks (log_interval=%d).",
            int(args.debug_train_log_interval),
        )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        cfg.launcher = "pytorch"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        cfg.launcher = "none"

    LOGGER.info("Building MMEngine runner")
    runner = Runner.from_cfg(cfg)

    LOGGER.info("Running preflight train-batch validation")
    validate_train_batch_io(
        runner=runner,
        task_spec=task_spec,
        num_classes=num_classes,
        expected_clip_len=int(_clip_settings(cfg)["clip_len"]),
    )

    _complexity_enabled = bool(cfg.get("compute_complexity", True))
    if is_main_process() and not args.debug_skip_complexity and _complexity_enabled:
        LOGGER.info("Computing model complexity")
        try:
            complexity = compute_model_complexity(
                model=runner.model,
                input_shape=tuple(int(x) for x in args.input_shape),
            )
            write_model_complexity(metrics_dir, run_id=run_id, complexity=complexity)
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
        except Exception as exc:
            LOGGER.warning("Model complexity computation failed (%s). Continue training.", exc)
    elif is_main_process():
        if not _complexity_enabled:
            LOGGER.info("Model complexity calculation skipped by config.")
        else:
            LOGGER.warning("Debug mode: skipped model complexity tracing.")
    barrier()

    LOGGER.info("Starting training")
    runner.train()
    LOGGER.info("Training complete")
    barrier()

    local_sampler_summary = _runner_train_sampler_summary(runner) if anchor_paths is not None else None
    gathered_sampler_summaries = all_gather_object(local_sampler_summary)
    if is_main_process() and anchor_paths is not None and local_sampler_summary is not None:
        sampler_payload: Dict[str, Any] = {
            "sampler": sampler_mode,
            "replacement": sampler_mode not in {"shuffled_no_replacement", "shard_local_shuffled_no_replacement"},
            "batch_size": int(cfg.train_dataloader.get("batch_size", 0)),
            "configured_total_steps": int(configured_total_steps),
            "steps_per_epoch": int(configured_steps_per_epoch),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "per_rank": [x for x in gathered_sampler_summaries if isinstance(x, dict)],
        }
        if sampler_payload["world_size"] == 1 and sampler_payload["per_rank"]:
            sampler_payload.update(sampler_payload["per_rank"][0])
        (metrics_dir / "sampler_summary.json").write_text(
            json.dumps(sampler_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    elif is_main_process() and anchor_paths is not None:
        LOGGER.warning("Anchor sampler summary was unavailable after MMAction training.")

    ckpt_holder: List[Optional[str]] = [None]
    if is_main_process():
        last_ckpt, best_ckpt = find_checkpoints(work_dir=work_dir, checkpoints_dir=checkpoints_dir)
        if last_ckpt is None and best_ckpt is None:
            raise RuntimeError(f"No checkpoint file found under {checkpoints_dir} or {work_dir} after training.")
        selected_ckpt = best_ckpt if best_ckpt is not None else last_ckpt
        LOGGER.info(
            "Checkpoint selection: best=%s last=%s selected=%s",
            best_ckpt,
            last_ckpt,
            selected_ckpt,
        )
        ckpt_holder[0] = str(selected_ckpt)

    if bool(cfg.get("debug_log_sync", False)):
        LOGGER.warning("[rank=%s] before broadcast_object_list(ckpt)", os.environ.get("RANK", "0"))
    broadcast_object_list(ckpt_holder, src=0)
    if bool(cfg.get("debug_log_sync", False)):
        LOGGER.warning("[rank=%s] after  broadcast_object_list(ckpt)", os.environ.get("RANK", "0"))
    if ckpt_holder[0] is None:
        raise RuntimeError("Failed to broadcast selected checkpoint path.")
    selected_ckpt = Path(ckpt_holder[0]).resolve()

    if is_main_process():
        write_selected_checkpoint_info(
            out_dir=metrics_dir,
            run_id=run_id,
            checkpoint_path=selected_ckpt,
            seed=args.seed,
            task_name=task_name,
        )
        runtime_manifest = {
            "run_id": run_id,
            "task_name": task_name,
            "task_type": task_spec["task_type"],
            "num_classes": int(num_classes),
            "sampler": sampler_mode,
            "total_steps": int(configured_total_steps) if configured_total_steps else None,
            "steps_per_epoch": int(configured_steps_per_epoch) if configured_steps_per_epoch else None,
            "runtime_manifests": {
                subset: {
                    "frame_csv": str(info["frame_csv"]),
                    "clip_csv": str(info["clip_csv"]),
                    "num_rows": int(info["num_rows"]),
                    "num_studies": int(info["num_studies"]),
                }
                for subset, info in runtime_info.items()
            },
        }
        (metrics_dir / "runtime_manifest.json").write_text(
            json.dumps(runtime_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        LOGGER.info("Selected checkpoint for final eval: %s", selected_ckpt)

    barrier()
    LOGGER.info("Completed training for run_id=%s", run_id)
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
        LOGGER.exception("Fatal error in train_galar_3d")
        raise
