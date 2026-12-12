#!/usr/bin/env python3
"""Train Galar 2D models."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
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
from torchvision import models, transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vcebench.datasets.galar_tasks import get_task_spec
from vcebench.metrics.galar_binary_metrics import compute_binary_frame_metrics
from vcebench.metrics.galar_multilabel_metrics import compute_multilabel_frame_metrics
from vcebench.metrics.galar_video_metrics import (
    aggregate_probs_by_video,
    compute_video_binary_metrics,
    compute_video_multilabel_metrics,
)
from vcebench.metrics.io import write_metrics_csv
from vcebench.datasets.galar_2d import Galar2DDataset
from vcebench.datasets.galar_context_block import GalarContextBlockDataset
from vcebench.datasets.pathology_coarse_anchor import PathologyCoarseAnchorDataset
from vcebench.datasets.pathology_samplers import (
    PathologyBalancedBatchSampler,
    PathologyRandomReplacementBatchSampler,
    PathologyShardContiguousDistributedSampler,
    PathologyShardLocalNoReplacementBatchSampler,
    PathologyShuffledNoReplacementBatchSampler,
)
from vcebench.utils.galar_schema import get_official_task_schemas, normalize_label_name
from vcebench.utils.runtime_data import (
    load_prepared_galar_2d_subset,
    require_prepared_runtime_dir,
    resolve_galar_runtime_dir,
)
from vcebench.utils.train_common import (
    as_numpy_1d as _as_numpy_1d,
    compute_model_complexity_2d as compute_model_complexity,
    compute_model_complexity_3d,
    extract_pred_score_and_label as _extract_pred_score_and_label,
    find_checkpoints as _find_checkpoints_common,
    get_dataset_cfg as _get_dataset_cfg,
    set_stop_flag as _set_stop_flag,
    setup_rank_aware_logging,
    unwrap_model as _unwrap_model,
    write_model_complexity,
)
from vcebench.models.pathology_temporal import build_pathology_temporal_model

LOGGER = logging.getLogger("train_galar_2d")
SUPPORTED_TASK_TYPES = {"binary", "multiclass", "multilabel"}


def _state_dict_from_checkpoint(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "module", "model_state"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")
    state_dict = {str(key): value for key, value in checkpoint.items() if torch.is_tensor(value)}
    for _ in range(4):
        changed = False
        for prefix in ("module.", "model.", "backbone.", "encoder."):
            if any(key.startswith(prefix) for key in state_dict):
                state_dict = {
                    key[len(prefix) :] if key.startswith(prefix) else key: value
                    for key, value in state_dict.items()
                }
                changed = True
        if not changed:
            break
    return state_dict


def _drop_classifier_state(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    drop_prefixes = ("head.", "fc.", "classifier.", "cls_head.", "decode_head.")
    drop_suffixes = (".head.weight", ".head.bias", ".fc.weight", ".fc.bias")
    return {
        key: value
        for key, value in state_dict.items()
        if not any(key.startswith(prefix) for prefix in drop_prefixes)
        and not any(key.endswith(suffix) for suffix in drop_suffixes)
    }


def _resolve_vmamba_checkpoint(backbone_cfg: Any, init_cfg: Any) -> str:
    env_name = str(backbone_cfg.get("checkpoint_env", "VMAMBA_T_CHECKPOINT")).strip()
    checkpoint = ""
    if isinstance(init_cfg, dict):
        checkpoint = str(init_cfg.get("checkpoint", "") or "").strip()
    if checkpoint.startswith("env://"):
        env_name = checkpoint[len("env://") :].strip() or env_name
        checkpoint = ""
    if not checkpoint and env_name:
        checkpoint = str(os.environ.get(env_name, "")).strip()
    if checkpoint.lower() in {"", "none", "null"}:
        return ""
    if checkpoint.startswith("timm://"):
        return ""
    return checkpoint


def _load_vmamba_checkpoint(model: nn.Module, checkpoint_path: str) -> None:
    path = Path(checkpoint_path).expanduser()
    if path.exists():
        checkpoint_obj: Any = torch.load(path, map_location="cpu")
    else:
        try:
            from torch.hub import load_state_dict_from_url
        except Exception as exc:
            raise RuntimeError(f"Cannot load VMamba checkpoint: {checkpoint_path}") from exc
        checkpoint_obj = load_state_dict_from_url(checkpoint_path, map_location="cpu", check_hash=False)
    state_dict = _drop_classifier_state(_state_dict_from_checkpoint(checkpoint_obj))
    incompatible = model.load_state_dict(state_dict, strict=False)
    LOGGER.info("Loaded VMamba checkpoint from %s; incompatible=%s", checkpoint_path, incompatible)


def _torch_load_trusted_checkpoint(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _prepare_vmamba_import_paths(backbone_cfg: Any) -> List[str]:
    candidates: List[Path] = []
    for key in ("root", "official_root", "vmamba_root"):
        value = str(backbone_cfg.get(key, "") or "").strip()
        if value:
            candidates.append(Path(value).expanduser())
    for env_name in ("VMAMBA_ROOT", "VCEBENCH_VMAMBA_ROOT"):
        value = str(os.environ.get(env_name, "") or "").strip()
        if value:
            candidates.append(Path(value).expanduser())

    added: List[str] = []
    for root in candidates:
        possible_paths = [
            root,
            root / "classification" / "models",
            root / "classification",
        ]
        for path in possible_paths:
            if not path.exists():
                continue
            resolved = path.resolve().as_posix()
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
                added.append(resolved)
    return added


def _resolve_vim_checkpoint(backbone_cfg: Any, init_cfg: Any) -> str:
    env_name = str(backbone_cfg.get("checkpoint_env", "VIM_T_CHECKPOINT")).strip()
    env_checkpoint = str(os.environ.get(env_name, "")).strip() if env_name else ""
    if env_checkpoint:
        return env_checkpoint

    checkpoint = ""
    if isinstance(init_cfg, dict):
        checkpoint = str(init_cfg.get("checkpoint", "") or "").strip()
    if checkpoint.startswith("env://"):
        env_name = checkpoint[len("env://") :].strip() or env_name
        checkpoint = str(os.environ.get(env_name, "")).strip()
    if checkpoint.lower() in {"", "none", "null"}:
        return ""
    return checkpoint


def _download_hf_checkpoint(checkpoint_ref: str) -> Path:
    raw = str(checkpoint_ref)[len("hf://") :].strip("/")
    parts = raw.split("/")
    if len(parts) < 3:
        raise ValueError(
            "HuggingFace checkpoint refs must look like "
            "hf://namespace/repo/filename.pth"
        )
    repo_id = "/".join(parts[:2])
    filename = "/".join(parts[2:])
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Vim HuggingFace checkpoint loading requires huggingface_hub. "
            "Install it with `python -m pip install huggingface_hub>=0.20`."
        ) from exc
    return Path(hf_hub_download(repo_id=repo_id, filename=filename)).resolve()


def _load_vim_checkpoint(model: nn.Module, checkpoint_ref: str) -> None:
    checkpoint_label = str(checkpoint_ref)
    if checkpoint_label.startswith(("hf://", "huggingface://")):
        if checkpoint_label.startswith("huggingface://"):
            checkpoint_label = "hf://" + checkpoint_label[len("huggingface://") :]
        path = _download_hf_checkpoint(checkpoint_label)
        checkpoint_obj: Any = _torch_load_trusted_checkpoint(path)
        checkpoint_label = f"{checkpoint_ref} ({path})"
    else:
        path = Path(checkpoint_ref).expanduser()
        if path.exists():
            checkpoint_obj = _torch_load_trusted_checkpoint(path)
        elif not str(checkpoint_ref).startswith(("http://", "https://")):
            raise FileNotFoundError(f"Vim checkpoint path not found: {checkpoint_ref}")
        else:
            try:
                from torch.hub import load_state_dict_from_url
            except Exception as exc:
                raise RuntimeError(f"Cannot load Vim checkpoint: {checkpoint_ref}") from exc
            checkpoint_obj = load_state_dict_from_url(
                str(checkpoint_ref),
                map_location="cpu",
                check_hash=False,
            )
    state_dict = _drop_classifier_state(_state_dict_from_checkpoint(checkpoint_obj))
    incompatible = model.load_state_dict(state_dict, strict=False)
    LOGGER.info("Loaded Vim checkpoint from %s; incompatible=%s", checkpoint_label, incompatible)


def _prepare_vim_import_paths(backbone_cfg: Any) -> List[str]:
    candidates: List[Path] = []
    for key in ("root", "official_root", "vim_root"):
        value = str(backbone_cfg.get(key, "") or "").strip()
        if value:
            candidates.append(Path(value).expanduser())
    for env_name in ("VIM_ROOT", "VCEBENCH_VIM_ROOT"):
        value = str(os.environ.get(env_name, "") or "").strip()
        if value:
            candidates.append(Path(value).expanduser())
    if not candidates:
        candidates.append(PROJECT_ROOT / "vendor" / "Vim")

    added: List[str] = []
    seen = set()
    for root in candidates:
        root_key = root.resolve().as_posix() if root.exists() else root.as_posix()
        if root_key in seen:
            continue
        seen.add(root_key)
        possible_paths = [
            root / "vim",
            root,
        ]
        for path in possible_paths:
            if not path.exists():
                continue
            resolved = path.resolve().as_posix()
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
                added.append(resolved)
    return added


def setup_logging() -> None:
    """Configure rank-aware logging consistent with train scripts."""
    setup_rank_aware_logging("train_galar_2d")


def ensure_mmpretrain_registry_imports() -> None:
    """Eagerly import registry owners used by MMPreTrain-based 2D training."""
    try:
        import mmpretrain  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "mmpretrain is not installed in the current environment. "
            "Install it in the same Python env used to run train_galar_2d.py."
        ) from exc

    # Registers LoadGalarImageFromFile into the transform registry.
    import vcebench.datasets  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Galar 2D model.")
    parser.add_argument("--config", type=Path, required=True, help="MMPreTrain config file.")
    parser.add_argument("--run_id", type=str, required=True, help="Run identifier.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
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
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable deterministic behavior when possible.",
    )
    parser.add_argument(
        "--outputs_root",
        type=Path,
        default=Path("outputs"),
        help="Root output directory.",
    )
    parser.add_argument(
        "--work_dir",
        type=Path,
        default=None,
        help="Optional explicit work directory override.",
    )
    parser.add_argument(
        "--resume_from",
        type=Path,
        default=None,
        help="Resume from a training checkpoint. latest_resume.pth restores optimizer/scheduler state when available.",
    )
    parser.add_argument(
        "--auto_resume",
        action="store_true",
        help="Resume from <work_dir>/checkpoints/latest_resume.pth if it exists.",
    )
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
        help=(
            "Whether loaded images are already image_size x image_size. When set, "
            "the no-crop transform path uses either no resize or Resize((image_size,image_size))."
        ),
    )
    parser.add_argument(
        "--auto_input_image_size",
        action="store_true",
        help="Sample a few loaded images and skip resize only when they are already image_size x image_size.",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=10,
        help="Stop if validation loss does not improve for this many validations.",
    )
    parser.add_argument(
        "--input_shape",
        type=int,
        nargs=3,
        default=[3, 224, 224],
        metavar=("C", "H", "W"),
        help="Input shape for model complexity calculation. Default: 3 224 224",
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
            "DistributedSampler(shuffle=False), or shard_contiguous for tar-local validation."
        ),
    )
    parser.add_argument(
        "--num_passes",
        type=float,
        default=None,
        help="Override total_steps as ceil(num_passes * train_samples / global_batch_size).",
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
    return parser.parse_args()


def load_config(config_path: Path) -> Any:
    try:
        from mmengine.config import Config
    except ImportError as exc:
        raise RuntimeError("mmengine is required to load config files.") from exc

    return Config.fromfile(str(config_path))


def apply_cli_overrides(cfg: Any, args: argparse.Namespace) -> None:
    """Apply optional CLI overrides to config without editing config files."""
    if getattr(args, "task_name", None):
        cfg.task_name = str(args.task_name)

    if getattr(args, "batch_size", None) is not None:
        batch_size = int(args.batch_size)
        cfg.batch_size = int(batch_size)
        for loader_key in ("train_dataloader", "val_dataloader", "test_dataloader"):
            loader_cfg = cfg.get(loader_key, None)
            if isinstance(loader_cfg, dict):
                loader_cfg["batch_size"] = int(batch_size)

    if getattr(args, "eval_batch_size", None) is not None:
        eval_batch_size = int(args.eval_batch_size)
        cfg.eval_batch_size = int(eval_batch_size)
        for loader_key in ("val_dataloader", "test_dataloader"):
            loader_cfg = cfg.get(loader_key, None)
            if isinstance(loader_cfg, dict):
                loader_cfg["batch_size"] = int(eval_batch_size)

    if getattr(args, "num_workers", None) is not None:
        num_workers = int(args.num_workers)
        cfg.num_workers = int(num_workers)
        for loader_key in ("train_dataloader", "val_dataloader", "test_dataloader"):
            loader_cfg = cfg.get(loader_key, None)
            if isinstance(loader_cfg, dict):
                loader_cfg["num_workers"] = int(num_workers)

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

    if getattr(args, "temporal_storage", None):
        cfg.temporal_storage = str(args.temporal_storage)

    if bool(getattr(args, "auto_input_image_size", False)):
        cfg.input_already_image_size = "auto"
    elif getattr(args, "input_already_image_size", None) is not None:
        cfg.input_already_image_size = bool(args.input_already_image_size)

    if getattr(args, "prefetch_factor", None) is not None:
        prefetch_factor = int(args.prefetch_factor)
        for loader_key in ("train_dataloader", "val_dataloader", "test_dataloader"):
            loader_cfg = cfg.get(loader_key, None)
            if isinstance(loader_cfg, dict):
                loader_cfg["prefetch_factor"] = int(prefetch_factor)

    if getattr(args, "max_open_archives", None) is not None:
        max_open_archives = int(args.max_open_archives)
        for loader_key in ("train_dataloader", "val_dataloader", "test_dataloader"):
            loader_cfg = cfg.get(loader_key, None)
            if not isinstance(loader_cfg, dict):
                continue
            # Anchor-based runs build their datasets in code, so the dataloader configs carry no
            # 'dataset' block and no pipeline to patch; build_anchor_2d_dataset() reads
            # args.max_open_archives directly instead.
            if loader_cfg.get("dataset") is None:
                continue
            ds_cfg = _get_dataset_cfg(loader_cfg)
            pipeline = ds_cfg.get("pipeline", None)
            if not isinstance(pipeline, list):
                continue
            for step in pipeline:
                if not isinstance(step, dict):
                    continue
                if str(step.get("type", "")).strip() == "LoadGalarImageFromFile":
                    step["max_open_archives"] = int(max_open_archives)

    if getattr(args, "positive_class_weight", None) is not None:
        pos_weight = float(args.positive_class_weight)
        task_name = str(cfg.get("task_name", "anomaly_binary")).strip()
        try:
            task_spec = get_task_spec(task_name)
            is_binary = str(task_spec.get("task_type", "")).lower() == "binary"
        except Exception:
            is_binary = False
        if not is_binary:
            LOGGER.warning(
                "--positive_class_weight is ignored because task_name='%s' is not binary.",
                task_name,
            )
        else:
            cfg.positive_class_weight = float(pos_weight)
            model_cfg = cfg.get("model", None)
            if isinstance(model_cfg, dict):
                head_cfg = model_cfg.get("head", None)
                if isinstance(head_cfg, dict):
                    loss_cfg = head_cfg.get("loss", None)
                    if not isinstance(loss_cfg, dict):
                        loss_cfg = dict(type="CrossEntropyLoss", loss_weight=1.0)
                    loss_type = str(loss_cfg.get("type", "CrossEntropyLoss")).strip().lower()
                    if loss_type not in {"crossentropyloss", "ce", "cross_entropy"}:
                        LOGGER.warning(
                            "--positive_class_weight is ignored because current loss type is '%s', not CrossEntropyLoss.",
                            loss_cfg.get("type", "unknown"),
                        )
                    else:
                        loss_cfg["class_weight"] = [1.0, float(pos_weight)]
                    head_cfg["loss"] = loss_cfg
                    model_cfg["head"] = head_cfg
                    cfg.model = model_cfg

    if getattr(args, "data_root", None) is not None:
        LOGGER.warning(
            "--data_root is ignored for Galar 2D runtime splits. "
            "Frame paths are read from FRAME_MANIFEST and written as absolute paths."
        )
        cfg.data_root = "."
        for loader_key in ("train_dataloader", "val_dataloader", "test_dataloader"):
            loader_cfg = cfg.get(loader_key, None)
            if loader_cfg is None:
                continue
            ds_cfg = _get_dataset_cfg(loader_cfg)
            ds_cfg["data_root"] = "."

    split_keys = ("official_task", "official_split", "splits_root", "frame_manifest", "validate_disjoint")
    has_split_override = any(getattr(args, k, None) is not None for k in split_keys)
    if not has_split_override:
        return

    official_cfg = cfg.get("official_splits", None)
    if official_cfg is None:
        official_cfg = {}
    if not isinstance(official_cfg, dict):
        raise ValueError("Config field 'official_splits' must be a dict when using CLI split overrides.")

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


def sanitize_test_runtime_cfg(cfg: Any) -> None:
    """Ensure MMEngine runner does not fail on partial test_* config."""
    test_dataloader = cfg.get("test_dataloader", None)
    test_cfg = cfg.get("test_cfg", None)
    test_evaluator = cfg.get("test_evaluator", None)

    # MMEngine requires test_dataloader/test_cfg/test_evaluator to be all-None
    # or all-not-None. For train/eval scripts here, test loop is not used.
    if not (test_dataloader is None and test_cfg is None and test_evaluator is None):
        if not (test_dataloader is not None and test_cfg is not None and test_evaluator is not None):
            cfg.test_dataloader = None
            cfg.test_cfg = None
            cfg.test_evaluator = None


def validate_task_support(task_spec: Dict[str, Any]) -> None:
    task_type = str(task_spec["task_type"])
    if task_type not in SUPPORTED_TASK_TYPES:
        raise NotImplementedError(
            "train_galar_2d currently supports task types "
            f"{sorted(SUPPORTED_TASK_TYPES)} only, got '{task_type}'."
        )


def _validate_split_task_alignment(cfg: Any, official_cfg: Dict[str, Any]) -> None:
    """Validate task_name and split task alignment to avoid silent protocol drift."""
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

    if task_name in {"anomaly_binary", "pathology_multilabel"} and split_task in official_tasks:
        LOGGER.warning(
            "Using official split task '%s' to build internal train task '%s'. "
            "This is allowed, but make sure this is intentional for benchmark comparability.",
            split_task,
            task_name,
        )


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
        modality="2d",
        task_name=split_task,
        split_id=split_id,
        runtime_dir=args.runtime_dir,
        runtime_root=args.runtime_root,
    )
    return require_prepared_runtime_dir(runtime_dir, dataset="galar", modality="2d")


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
    required_splits: Sequence[str] = ("train", "val"),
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

    split_paths: Dict[str, Dict[str, Optional[Path]]] = {}
    disable_full_frame_index = bool(getattr(args, "no_full_frame_index", False))
    for split in ("train", "val", "test"):
        anchor_value = (
            getattr(args, f"{split}_anchors", None)
            or anchor_cfg.get(f"{split}_anchors")
            or anchor_cfg.get(f"{split}_anchor_csv")
        )
        if anchor_value is None and root is not None:
            anchor_value = f"{split}_anchors.csv"
        anchor_path = _resolve_optional_path(anchor_value, base_dir=root)
        if split not in required_splits and anchor_path is not None and not anchor_path.exists():
            anchor_path = None

        if disable_full_frame_index:
            frame_index_value = None
            frame_index_was_explicit = False
        else:
            frame_index_value = (
                getattr(args, f"{split}_frame_index", None)
                or anchor_cfg.get(f"{split}_frame_index")
                or anchor_cfg.get(f"{split}_frame_index_csv")
            )
            frame_index_was_explicit = frame_index_value is not None
            if frame_index_value is None and root is not None:
                frame_index_value = f"{split}_frame_index.csv"
        frame_index_path = _resolve_optional_path(frame_index_value, base_dir=root)
        if (
            frame_index_path is not None
            and not frame_index_path.exists()
            and (split not in required_splits or not frame_index_was_explicit)
        ):
            frame_index_path = None

        split_paths[split] = {
            "anchors": anchor_path,
            "frame_index": frame_index_path,
        }

    missing_required = [
        f"{split}_anchors={split_paths[split]['anchors']}"
        for split in required_splits
        if split_paths.get(split, {}).get("anchors") is None
        or not Path(split_paths[split]["anchors"]).exists()
    ]
    if missing_required:
        raise FileNotFoundError(
            "Missing required anchor CSVs for 2D multilabel training/eval: "
            + ", ".join(missing_required)
        )

    for split in required_splits:
        frame_index = split_paths[split].get("frame_index")
        if frame_index is not None and not Path(frame_index).exists():
            raise FileNotFoundError(f"{split}_frame_index not found: {frame_index}")

    return {
        "root": root,
        "frames_root": frames_root,
        "splits": split_paths,
    }


def build_anchor_2d_dataset(
    *,
    cfg: Any,
    args: argparse.Namespace,
    task_spec: Dict[str, Any],
    anchor_paths: Dict[str, Any],
    split: str,
):
    split_info = anchor_paths["splits"][split]
    anchor_csv = split_info["anchors"]
    if anchor_csv is None:
        raise FileNotFoundError(f"No anchor CSV configured for split='{split}'.")

    max_open_archives = int(
        args.max_open_archives
        if getattr(args, "max_open_archives", None) is not None
        else cfg.get("max_open_archives", 128)
    )
    input_mode = str(cfg.get("anchor_input_mode", cfg.get("input_mode", "image"))).strip().lower()
    if input_mode in {"frame", "2d"}:
        input_mode = "image"
    if input_mode in {"temporal", "class2"}:
        input_mode = "clip"
    clip_cfg = cfg.get("clip", {}) if isinstance(cfg.get("clip", {}), dict) else {}
    full_frame_index_csv = split_info.get("frame_index")
    if input_mode == "image" and not bool(cfg.get("use_full_frame_index_for_image", True)):
        full_frame_index_csv = None
    target_columns = cfg.get("target_columns", None)
    if target_columns is None:
        anchor_cfg = cfg.get("anchor_data", {})
        target_columns = anchor_cfg.get("target_columns", None) if isinstance(anchor_cfg, dict) else None
    temporal_storage = str(cfg.get("temporal_storage", "") or "").strip().lower()
    if input_mode == "clip" and temporal_storage == "context_block_wds":
        context_root = cfg.get("context_block_root", None)
        if context_root is None:
            raise ValueError("temporal_storage=context_block_wds requires --context_block_root or cfg.context_block_root.")
        root = anchor_paths.get("root")
        target_manifest = Path(root) / f"{split}_context_targets.csv" if root is not None else None
        if target_manifest is None or not target_manifest.exists():
            raise FileNotFoundError(f"Missing context target manifest for split='{split}': {target_manifest}")
        return GalarContextBlockDataset(
            target_manifest_csv=target_manifest,
            context_block_root=context_root,
            mode=input_mode,
            clip_len=int(cfg.get("clip_len", clip_cfg.get("clip_len", 8))),
            temporal_stride=int(cfg.get("temporal_stride", clip_cfg.get("temporal_stride", 1))),
            clip_order=str(cfg.get("clip_order", clip_cfg.get("clip_order", "normal"))),
            transform=None,
            split=split,
            image_size=int(cfg.get("image_size", 224)),
            resize_short=int(cfg.get("resize_short", 256)),
            pre_resized_input=bool(cfg.get("pre_resized_input", True)),
            input_already_image_size=cfg.get("input_already_image_size", None),
            normalize=True,
            mean=[m / 255.0 if m > 1 else m for m in cfg.get("img_mean", [123.675, 116.28, 103.53])],
            std=[s / 255.0 if s > 1 else s for s in cfg.get("img_std", [58.395, 57.12, 57.375])],
            target_columns=list(target_columns) if target_columns is not None else None,
            task_type=str(task_spec["task_type"]),
            class_column=str(cfg.get("class_column", "section_id")),
            max_open_archives=max_open_archives,
            max_cached_blocks=int(cfg.get("context_block_cache_size", 16)),
        )
    return PathologyCoarseAnchorDataset(
        anchor_csv=anchor_csv,
        frames_root=anchor_paths.get("frames_root"),
        full_frame_index_csv=full_frame_index_csv,
        mode=input_mode,
        clip_len=int(cfg.get("clip_len", clip_cfg.get("clip_len", 8))),
        temporal_stride=int(cfg.get("temporal_stride", clip_cfg.get("temporal_stride", 1))),
        clip_order=str(cfg.get("clip_order", clip_cfg.get("clip_order", "normal"))),
        transform=(
            build_frame_transform(cfg=cfg, split="train" if split == "train" else "val")
            if input_mode == "image" and str(cfg.get("input_already_image_size", "")).strip().lower() != "auto"
            else None
        ),
        split=split,
        image_size=int(cfg.get("image_size", 224)),
        resize_short=int(cfg.get("resize_short", 256)),
        pre_resized_input=bool(cfg.get("pre_resized_input", False)),
        input_already_image_size=cfg.get("input_already_image_size", None),
        normalize=True,
        mean=[m / 255.0 if m > 1 else m for m in cfg.get("img_mean", [123.675, 116.28, 103.53])],
        std=[s / 255.0 if s > 1 else s for s in cfg.get("img_std", [58.395, 57.12, 57.375])],
        target_columns=list(target_columns) if target_columns is not None else None,
        task_type=str(task_spec["task_type"]),
        class_column=str(cfg.get("class_column", "section_class")),
        max_open_archives=max_open_archives,
    )


def _sampler_cfg(cfg: Any) -> Dict[str, Any]:
    sampler_cfg = cfg.get("sampler", {})
    if not isinstance(sampler_cfg, dict):
        sampler_cfg = {}
    return sampler_cfg


def _effective_global_batch_size(cfg: Any, *, batch_size: int, world_size: int) -> int:
    global_batch = cfg.get("global_batch_size", None)
    if global_batch is not None and int(global_batch) > 0:
        return int(global_batch)
    return int(batch_size) * max(1, int(world_size))


def _training_step_plan(cfg: Any, *, dataset_len: int, batch_size: int, world_size: int = 1) -> Tuple[int, int]:
    effective_batch = _effective_global_batch_size(cfg, batch_size=batch_size, world_size=world_size)
    steps_per_epoch = int(cfg.get("steps_per_epoch", 0) or 0)
    if steps_per_epoch <= 0:
        steps_per_epoch = int(math.ceil(float(dataset_len) / float(max(effective_batch, 1))))
    num_passes = float(cfg.get("num_passes", 0) or 0)
    total_steps = int(cfg.get("total_steps", 0) or 0)
    if num_passes > 0:
        total_steps = int(math.ceil((float(num_passes) * float(dataset_len)) / float(max(effective_batch, 1))))
    elif total_steps <= 0:
        max_epochs = int(cfg.get("max_epochs", cfg.get("train_cfg", {}).get("max_epochs", 30)))
        total_steps = int(max_epochs * steps_per_epoch)
    validation_count = int(cfg.get("validation_count", 0) or 0)
    if validation_count > 0:
        steps_per_epoch = int(math.ceil(float(total_steps) / float(validation_count)))
    max_epochs = int(math.ceil(float(total_steps) / float(max(steps_per_epoch, 1))))
    return int(total_steps), int(steps_per_epoch if max_epochs > 0 else total_steps)


def _check_no_replacement_pass_coverage(
    *,
    dataset_len: int,
    batch_size: int,
    world_size: int,
    rank: int,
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
    global_slots = int(total_steps) * int(batch_size) * max(1, int(world_size))
    required_global = int(math.ceil(float(num_passes) * float(dataset_len)))
    if global_slots < required_global:
        raise ValueError(
            f"Sampler coverage check failed: global_slots={global_slots} < required={required_global} "
            f"for num_passes={num_passes} dataset_len={dataset_len}."
        )
    assigned_this_rank = len(range(int(rank), int(dataset_len), max(1, int(world_size))))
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


def build_train_batch_sampler(
    *,
    cfg: Any,
    dataset,
    batch_size: int,
    seed: int,
    rank: int,
    world_size: int,
    num_batches: Optional[int] = None,
) -> Tuple[object, str, int, int]:
    sampler_cfg = _sampler_cfg(cfg)
    mode = str(sampler_cfg.get("mode", cfg.get("sampler_mode", "random"))).strip().lower()
    total_steps, steps_per_epoch = _training_step_plan(
        cfg,
        dataset_len=len(dataset),
        batch_size=batch_size,
        world_size=world_size,
    )
    sampler_batches = int(num_batches if num_batches is not None else steps_per_epoch)
    if mode in {"balanced", "balanced_sampler"}:
        sampler = PathologyBalancedBatchSampler(
            dataset,
            batch_size=batch_size,
            num_batches=sampler_batches,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )
        return sampler, "balanced", total_steps, steps_per_epoch
    if mode in {"random", "natural", "random_replacement"}:
        sampler = PathologyRandomReplacementBatchSampler(
            dataset,
            batch_size=batch_size,
            num_batches=sampler_batches,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )
        return sampler, "random", total_steps, steps_per_epoch
    if mode in {"shuffled_no_replacement", "global_shuffled_no_replacement", "shuffle_no_replacement", "no_replacement"}:
        sampler = PathologyShuffledNoReplacementBatchSampler(
            dataset,
            batch_size=batch_size,
            num_batches=sampler_batches,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )
        return sampler, "shuffled_no_replacement", total_steps, steps_per_epoch
    if mode in {"shard_local_shuffled_no_replacement", "tar_local_shuffled_no_replacement", "shard_local_no_replacement"}:
        sampler = PathologyShardLocalNoReplacementBatchSampler(
            dataset,
            batch_size=batch_size,
            num_batches=sampler_batches,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )
        return sampler, "shard_local_shuffled_no_replacement", total_steps, steps_per_epoch
    raise ValueError(f"Unsupported sampler mode: {mode!r}")


def dataloader_worker_kwargs(loader_cfg: Dict[str, Any], *, num_workers: int) -> Dict[str, Any]:
    """Runtime DataLoader worker knobs for network-backed image datasets."""
    if int(num_workers) <= 0:
        return {}
    kwargs: Dict[str, Any] = {
        "persistent_workers": bool(loader_cfg.get("persistent_workers", True)),
    }
    if "prefetch_factor" in loader_cfg and loader_cfg.get("prefetch_factor") is not None:
        kwargs["prefetch_factor"] = int(loader_cfg["prefetch_factor"])
    return kwargs


def _use_shard_contiguous_val_sampler(cfg: Any, dataset) -> bool:
    val_mode = str(cfg.get("val_sampler_mode", "auto")).strip().lower()
    if val_mode in {"default", "distributed", "interleaved", "none"}:
        return False
    if val_mode in {"shard_contiguous", "shard_contiguous_distributed", "tar_contiguous"}:
        return True
    if val_mode != "auto":
        raise ValueError(f"Unsupported val_sampler_mode: {val_mode!r}")
    if not hasattr(dataset, "df"):
        return False
    df = dataset.df
    if "storage_backend" in df.columns and (df["storage_backend"].astype(str) == "compressed_tar").any():
        return True
    return any(column in df.columns for column in ("sampling_group", "context_block_key", "source_tar", "shard"))


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _rank_world() -> Tuple[int, int]:
    if _is_distributed():
        return int(dist.get_rank()), int(dist.get_world_size())
    return 0, 1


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
    if cfg.get("train_dataloader") is None:
        cfg.train_dataloader = {}
    cfg.train_dataloader["batch_size"] = int(local_batch)


def build_frame_transform(
    *,
    cfg: Any,
    split: str,
):
    """Build torchvision transform matching current 2D config defaults."""
    image_size = int(cfg.get("image_size", 224))
    resize_short = int(cfg.get("resize_short", 256))
    pre_resized_input = bool(cfg.get("pre_resized_input", False))
    mean = [float(x) for x in cfg.get("img_mean", [123.675, 116.28, 103.53])]
    std = [float(x) for x in cfg.get("img_std", [58.395, 57.12, 57.375])]
    mean = [m / 255.0 if m > 1 else m for m in mean]
    std = [s / 255.0 if s > 1 else s for s in std]

    input_already_image_size = cfg.get("input_already_image_size", None)
    if isinstance(input_already_image_size, str) and input_already_image_size.strip().lower() == "auto":
        raise ValueError("build_frame_transform cannot auto-detect image size without a dataset. Pass transform=None.")
    if input_already_image_size is not None:
        spatial = [] if bool(input_already_image_size) else [T.Resize((image_size, image_size))]
        if str(split).strip().lower() == "train":
            return T.Compose(
                [
                    *spatial,
                    T.RandomHorizontalFlip(p=0.5),
                    T.ToTensor(),
                    T.Normalize(mean=mean, std=std),
                ]
            )
        return T.Compose(
            [
                *spatial,
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ]
        )

    if str(split).strip().lower() == "train":
        spatial = [T.CenterCrop(image_size)] if pre_resized_input else [T.RandomResizedCrop(image_size)]
        return T.Compose(
            [
                *spatial,
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ]
        )

    spatial = [T.CenterCrop(image_size)] if pre_resized_input else [T.Resize(resize_short), T.CenterCrop(image_size)]
    return T.Compose(
        [
            *spatial,
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def build_torchvision_2d_model(
    cfg: Any,
    task_spec: Dict[str, Any],
    *,
    load_pretrained: bool = True,
) -> nn.Module:
    """Build an image model for manual multilabel 2D training/eval.

    ``load_pretrained`` defaults to True for training, where pretrained weights
    are the initialization. Evaluation passes ``load_pretrained=False``: the
    trained checkpoint is loaded with ``strict=True`` immediately afterwards and
    fully overwrites every weight, so fetching ImageNet/Kinetics/HuggingFace
    pretrained weights during the build is redundant work and an unwanted
    network dependency (e.g. Vim/VMamba pulling from HuggingFace).
    """
    model_cfg = cfg.get("model", {})
    backbone_cfg = model_cfg.get("backbone", {}) if isinstance(model_cfg, dict) else {}

    backbone_type = str(backbone_cfg.get("type", "ResNet")).strip().lower()
    depth = int(backbone_cfg.get("depth", 50))
    init_cfg = backbone_cfg.get("init_cfg", {})
    pretrained = True
    if isinstance(init_cfg, dict):
        checkpoint = str(init_cfg.get("checkpoint", "")).strip().lower()
        if checkpoint in {"", "none", "null"}:
            pretrained = False
    if not load_pretrained:
        pretrained = False

    num_outputs = int(task_spec["num_outputs"])
    if task_spec["task_type"] == "binary":
        num_outputs = 1

    temporal_types = {
        "tsmresnet",
        "tsmresnet50",
        "tsm_resnet50",
        "resnettsm",
        "tdnresnet",
        "tdnresnet50",
        "tdn_resnet50",
        "resnettdn",
        "tdn-resnet50",
        "swintinytcn",
        "swin_tiny_tcn",
        "swin-tiny-tcn",
        "uniformerv2b",
        "uniformerv2_b",
        "uniformer_v2_b",
        "uniformer-v2-b",
        "uniformerv2-base",
    }
    if backbone_type in temporal_types:
        return build_pathology_temporal_model(cfg=cfg, task_spec=task_spec)

    if backbone_type in {"resnet", "resnet50"}:
        if backbone_type == "resnet50":
            depth = 50
        if depth == 18:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
        elif depth == 34:
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            model = models.resnet34(weights=weights)
        elif depth == 50:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unsupported ResNet depth for manual 2D path: {depth}")

        model.fc = nn.Linear(int(model.fc.in_features), int(num_outputs))
        return model

    if backbone_type in {"swintransformer", "swin", "swin_t", "swin-t", "swin_tiny", "swintiny"}:
        arch = str(backbone_cfg.get("arch", "tiny")).strip().lower()
        if arch not in {"tiny", "t"}:
            raise ValueError(f"Manual 2D Swin path currently supports arch='tiny' only, got {arch!r}.")
        if not hasattr(models, "swin_t"):
            raise RuntimeError("This torchvision version does not provide models.swin_t.")
        weights_cls = getattr(models, "Swin_T_Weights", None)
        weights = weights_cls.DEFAULT if pretrained and weights_cls is not None else None
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(int(model.head.in_features), int(num_outputs))
        return model

    if backbone_type in {"convnextv2", "convnext_v2", "convnext-v2"}:
        model_name = str(backbone_cfg.get("model_name", "convnextv2_tiny.fcmae_ft_in1k")).strip()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "ConvNeXt V2 requires timm. Install timm in the training environment "
                "or use a config whose backbone is supported by torchvision."
            ) from exc

        drop_path_rate = backbone_cfg.get("drop_path_rate", None)
        kwargs: Dict[str, Any] = {}
        if drop_path_rate is not None:
            kwargs["drop_path_rate"] = float(drop_path_rate)
        return timm.create_model(
            model_name,
            pretrained=bool(pretrained),
            num_classes=int(num_outputs),
            **kwargs,
        )

    if backbone_type in {"mobilenetv4", "mobilenet_v4", "mobilenet-v4", "mobilenetv4_small"}:
        model_name = str(backbone_cfg.get("model_name", "mobilenetv4_conv_small.e2400_r224_in1k")).strip()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "MobileNetV4 requires timm. Install timm in the training environment "
                "or use a config whose backbone is supported by torchvision."
            ) from exc

        kwargs: Dict[str, Any] = {}
        for key in ("drop_rate", "drop_path_rate"):
            if backbone_cfg.get(key, None) is not None:
                kwargs[key] = float(backbone_cfg[key])
        try:
            return timm.create_model(
                model_name,
                pretrained=bool(pretrained),
                num_classes=int(num_outputs),
                **kwargs,
            )
        except Exception as exc:
            available = []
            try:
                available = list(timm.list_models("*mobilenetv4*"))
            except Exception:
                available = []
            hint = f" Available timm MobileNetV4 models include: {available[:20]}." if available else ""
            raise RuntimeError(
                f"Failed to build MobileNetV4 timm model '{model_name}'. "
                "Check that the installed timm version provides this model name."
                f"{hint}"
            ) from exc

    if backbone_type in {"efficientnet", "efficientnet_b7", "efficientnet-b7"}:
        model_name = str(backbone_cfg.get("model_name", "tf_efficientnet_b7.ns_jft_in1k")).strip()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "EfficientNet-B7 requires timm. Install timm in the training environment "
                "or use a config whose backbone is supported by torchvision."
            ) from exc

        kwargs: Dict[str, Any] = {}
        for key in ("drop_rate", "drop_path_rate"):
            if backbone_cfg.get(key, None) is not None:
                kwargs[key] = float(backbone_cfg[key])
        try:
            return timm.create_model(
                model_name,
                pretrained=bool(pretrained),
                num_classes=int(num_outputs),
                **kwargs,
            )
        except Exception as exc:
            available = []
            try:
                available = list(timm.list_models("*efficientnet*b7*"))
            except Exception:
                available = []
            hint = f" Available timm EfficientNet-B7 models include: {available[:20]}." if available else ""
            raise RuntimeError(
                f"Failed to build EfficientNet-B7 timm model '{model_name}'. "
                "Check that the installed timm version provides this model name."
                f"{hint}"
            ) from exc

    if backbone_type in {"repvit", "repvit_m1", "repvit-m1"}:
        model_name = str(backbone_cfg.get("model_name", "repvit_m1.dist_in1k")).strip()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "RepViT requires timm. Install timm in the training environment "
                "or use a config whose backbone is supported by torchvision."
            ) from exc

        kwargs = {}
        for key in ("drop_rate", "drop_path_rate"):
            if backbone_cfg.get(key, None) is not None:
                kwargs[key] = float(backbone_cfg[key])
        try:
            return timm.create_model(
                model_name,
                pretrained=bool(pretrained),
                num_classes=int(num_outputs),
                **kwargs,
            )
        except Exception as exc:
            available = []
            try:
                available = list(timm.list_models("*repvit*"))
            except Exception:
                available = []
            hint = f" Available timm RepViT models include: {available[:20]}." if available else ""
            raise RuntimeError(
                f"Failed to build RepViT timm model '{model_name}'. "
                "Check that the installed timm version provides this model name."
                f"{hint}"
            ) from exc

    if backbone_type in {"dinov2", "dino_v2", "dino-v2", "vit_dinov2", "vit-dinov2"}:
        model_name = str(backbone_cfg.get("model_name", "vit_base_patch14_dinov2.lvd142m")).strip()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "DINOv2 requires timm. Install timm in the training environment "
                "or use a config whose backbone is supported by torchvision."
            ) from exc

        kwargs = {}
        img_size = backbone_cfg.get("img_size", cfg.get("image_size", None))
        if img_size is not None:
            kwargs["img_size"] = int(img_size)
        for key in ("drop_rate", "drop_path_rate"):
            if backbone_cfg.get(key, None) is not None:
                kwargs[key] = float(backbone_cfg[key])
        for key in ("global_pool",):
            if backbone_cfg.get(key, None) is not None:
                kwargs[key] = str(backbone_cfg[key])
        if backbone_cfg.get("dynamic_img_size", None) is not None:
            kwargs["dynamic_img_size"] = bool(backbone_cfg["dynamic_img_size"])

        try:
            return timm.create_model(
                model_name,
                pretrained=bool(pretrained),
                num_classes=int(num_outputs),
                **kwargs,
            )
        except Exception as exc:
            available = []
            try:
                available = list(timm.list_models("*dinov2*"))
            except Exception:
                available = []
            hint = f" Available timm DINOv2 models include: {available[:10]}." if available else ""
            raise RuntimeError(
                f"Failed to build DINOv2 timm model '{model_name}'. "
                "Check that the installed timm version provides this model name."
                f"{hint}"
            ) from exc

    if backbone_type in {"dinov3", "dino_v3", "dino-v3", "vit_dinov3", "vit-dinov3"}:
        model_name = str(
            backbone_cfg.get("model_name", "vit_base_patch16_dinov3.lvd1689m")
        ).strip()
        hf_hub_id_value = backbone_cfg.get("hf_hub_id", None)
        hf_hub_id = str(hf_hub_id_value).strip() if hf_hub_id_value else ""
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "DINOv3 requires timm>=1.0.20. Install/upgrade timm in the training environment "
                "or use a config whose backbone is supported by torchvision."
            ) from exc

        kwargs = {}
        img_size = backbone_cfg.get("img_size", cfg.get("image_size", None))
        if img_size is not None:
            kwargs["img_size"] = int(img_size)
        for key in ("drop_rate", "drop_path_rate"):
            if backbone_cfg.get(key, None) is not None:
                kwargs[key] = float(backbone_cfg[key])
        for key in ("global_pool",):
            if backbone_cfg.get(key, None) is not None:
                kwargs[key] = str(backbone_cfg[key])
        if backbone_cfg.get("dynamic_img_size", None) is not None:
            kwargs["dynamic_img_size"] = bool(backbone_cfg["dynamic_img_size"])
        if hf_hub_id:
            kwargs["pretrained_cfg_overlay"] = {"hf_hub_id": hf_hub_id}

        try:
            return timm.create_model(
                model_name,
                pretrained=bool(pretrained),
                num_classes=int(num_outputs),
                **kwargs,
            )
        except Exception as exc:
            available = []
            try:
                available = list(timm.list_models("*dinov3*"))
            except Exception:
                available = []
            hint = f" Available timm DINOv3 models include: {available[:10]}." if available else ""
            raise RuntimeError(
                f"Failed to build DINOv3 timm model '{model_name}'. "
                "Check that the installed timm version is >=1.0.20 and provides DINOv3 support."
                f"{hint}"
            ) from exc

    if backbone_type in {"vim", "visionmamba", "vision_mamba", "vim_t", "vim_tiny", "vim-tiny"}:
        model_name = str(
            backbone_cfg.get(
                "model_name",
                "vim_tiny_patch16_stride8_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2",
            )
        ).strip()
        module_name = str(backbone_cfg.get("official_module", "models_mamba")).strip()
        errors: List[str] = []
        try:
            import importlib

            added_paths = _prepare_vim_import_paths(backbone_cfg)
            if added_paths:
                LOGGER.info("Added Vim import paths: %s", added_paths)
            module = importlib.import_module(module_name)
            build_fn = getattr(module, model_name)
        except Exception as exc:
            errors.append(f"official_import:{type(exc).__name__}: {exc}")
        else:
            official_kwargs = dict(backbone_cfg.get("official_kwargs", {}))
            official_kwargs["num_classes"] = int(num_outputs)
            img_size = backbone_cfg.get("img_size", cfg.get("image_size", None))
            if img_size is not None:
                official_kwargs["img_size"] = int(img_size)
            for key in ("drop_rate", "drop_path_rate"):
                if backbone_cfg.get(key, None) is not None:
                    official_kwargs[key] = float(backbone_cfg[key])
            try:
                model = build_fn(pretrained=False, **official_kwargs)
            except Exception as exc:
                errors.append(f"official_build:{type(exc).__name__}: {exc}")
            else:
                checkpoint_path = _resolve_vim_checkpoint(backbone_cfg, init_cfg) if load_pretrained else ""
                if checkpoint_path:
                    _load_vim_checkpoint(model, checkpoint_path)
                elif pretrained:
                    LOGGER.warning(
                        "Vim official module was built without pretrained weights. "
                        "Set model.backbone.init_cfg.checkpoint or VIM_T_CHECKPOINT "
                        "to a Vim-Tiny ImageNet checkpoint."
                    )
                return model

        raise RuntimeError(
            "Failed to build Vim-Tiny. Vim uses official VisionMamba layers, so the "
            "training environment must provide the cloned hustvl/Vim repository and "
            "its mamba-ssm/causal-conv1d dependencies. Clone Vim to vendor/Vim, "
            "set VIM_ROOT or VCEBENCH_VIM_ROOT to the cloned Vim repository root, "
            "or add Vim/vim to PYTHONPATH. Errors: "
            + " | ".join(errors)
        )

    if backbone_type in {"vmamba", "v_mamba", "vssm", "vmamba_t", "vmamba_tiny", "vmamba-t"}:
        model_name = str(backbone_cfg.get("model_name", "vmamba_tiny_0230s")).strip()
        source = str(backbone_cfg.get("source", "auto")).strip().lower()
        errors: List[str] = []

        if source in {"auto", "timm"}:
            try:
                import timm

                kwargs = {}
                img_size = backbone_cfg.get("img_size", cfg.get("image_size", None))
                if img_size is not None:
                    kwargs["img_size"] = int(img_size)
                for key in ("drop_rate", "drop_path_rate"):
                    if backbone_cfg.get(key, None) is not None:
                        kwargs[key] = float(backbone_cfg[key])
                return timm.create_model(
                    model_name,
                    pretrained=bool(pretrained),
                    num_classes=int(num_outputs),
                    **kwargs,
                )
            except Exception as exc:
                errors.append(f"timm:{type(exc).__name__}: {exc}")
                if source == "timm":
                    available = []
                    try:
                        import timm

                        available = list(timm.list_models("*vmamba*")) + list(timm.list_models("*vssm*"))
                    except Exception:
                        available = []
                    hint = f" Available timm VMamba/VSSM models include: {available[:20]}." if available else ""
                    raise RuntimeError(
                        f"Failed to build VMamba timm model '{model_name}'. "
                        "Check that the installed timm version provides a VMamba model."
                        f"{hint}"
                    ) from exc

        if source in {"auto", "official", "vmamba"}:
            try:
                import importlib

                added_paths = _prepare_vmamba_import_paths(backbone_cfg)
                if added_paths:
                    LOGGER.info("Added VMamba import paths: %s", added_paths)
                module_name = str(backbone_cfg.get("official_module", "vmamba")).strip()
                class_name = str(backbone_cfg.get("official_class", "VSSM")).strip()
                module = importlib.import_module(module_name)
                model_cls = getattr(module, class_name)
            except Exception as exc:
                errors.append(f"official_import:{type(exc).__name__}: {exc}")
            else:
                official_kwargs = dict(backbone_cfg.get("official_kwargs", {}))
                official_kwargs["num_classes"] = int(num_outputs)
                official_candidates = [official_kwargs]
                dims_value = official_kwargs.get("dims", None)
                if isinstance(dims_value, int):
                    expanded = dict(official_kwargs)
                    expanded["dims"] = [dims_value, dims_value * 2, dims_value * 4, dims_value * 8]
                    official_candidates.append(expanded)
                    renamed = dict(official_kwargs)
                    renamed["embed_dim"] = renamed.pop("dims")
                    official_candidates.append(renamed)

                build_errors = []
                for candidate in official_candidates:
                    try:
                        model = model_cls(**candidate)
                    except TypeError as exc:
                        build_errors.append(str(exc))
                        continue
                    checkpoint_path = _resolve_vmamba_checkpoint(backbone_cfg, init_cfg) if load_pretrained else ""
                    if checkpoint_path:
                        _load_vmamba_checkpoint(model, checkpoint_path)
                    elif pretrained:
                        LOGGER.warning(
                            "VMamba official module was built without pretrained weights. "
                            "Set VMAMBA_T_CHECKPOINT to an official VMamba-T ImageNet checkpoint "
                            "or use a timm VMamba model with pretrained weights."
                        )
                    return model
                errors.append("official_build: " + " | ".join(build_errors))

        raise RuntimeError(
            "Failed to build VMamba-T. VMamba uses VSSM/SS2D selective-scan layers, so the "
            "training environment must provide either a timm VMamba model or the official "
            "VMamba module. Set VMAMBA_ROOT to the cloned VMamba repository root, or add "
            "VMamba/classification/models to PYTHONPATH. Errors: " + " | ".join(errors)
        )

    raise ValueError(
        "Manual multilabel 2D path supports ResNet, Swin-Tiny, ConvNeXt V2, "
        "MobileNetV4, EfficientNet-B7, RepViT, DINOv2, DINOv3, Vim, and VMamba backbones. "
        f"Got backbone.type='{backbone_type}'."
    )


class TwoHeadBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight: Optional[Sequence[float]] = None) -> None:
        super().__init__()
        if pos_weight is None:
            self.register_buffer("pos_weight", None)
        else:
            weight = torch.as_tensor([float(x) for x in pos_weight], dtype=torch.float32)
            if weight.numel() != 2:
                raise ValueError(f"TwoHeadBCEWithLogitsLoss pos_weight must have length 2, got {weight.numel()}")
            self.register_buffer("pos_weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError(f"Expected logits shape [B,2], got {tuple(logits.shape)}")
        if targets.ndim != 2 or targets.shape[1] != 2:
            raise ValueError(f"Expected targets shape [B,2], got {tuple(targets.shape)}")
        targets = targets.to(dtype=logits.dtype, device=logits.device)
        pos_weight = self.pos_weight.to(device=logits.device, dtype=logits.dtype) if self.pos_weight is not None else None
        loss_blood = nn.functional.binary_cross_entropy_with_logits(
            logits[:, 0],
            targets[:, 0],
            pos_weight=pos_weight[0:1] if pos_weight is not None else None,
        )
        loss_nonblood = nn.functional.binary_cross_entropy_with_logits(
            logits[:, 1],
            targets[:, 1],
            pos_weight=pos_weight[1:2] if pos_weight is not None else None,
        )
        return (loss_blood + loss_nonblood) / 2.0, loss_blood, loss_nonblood


class MultiLabelBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight: Optional[Sequence[float]] = None) -> None:
        super().__init__()
        if pos_weight is None:
            self.register_buffer("pos_weight", None)
        else:
            weight = torch.as_tensor([float(x) for x in pos_weight], dtype=torch.float32)
            if weight.numel() <= 0:
                raise ValueError("MultiLabelBCEWithLogitsLoss pos_weight must not be empty.")
            self.register_buffer("pos_weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 1:
            logits = logits.unsqueeze(1)
        if targets.ndim == 1:
            targets = targets.unsqueeze(1)
        if logits.ndim != 2:
            raise ValueError(f"Expected logits shape [B,C], got {tuple(logits.shape)}")
        targets = targets.to(dtype=logits.dtype, device=logits.device)
        if targets.shape != logits.shape:
            raise ValueError(f"Expected targets shape {tuple(logits.shape)}, got {tuple(targets.shape)}")
        pos_weight = self.pos_weight.to(device=logits.device, dtype=logits.dtype) if self.pos_weight is not None else None
        if pos_weight is not None and int(pos_weight.numel()) != int(logits.shape[1]):
            raise ValueError(
                f"pos_weight length ({pos_weight.numel()}) must equal num_outputs ({logits.shape[1]})."
            )
        return nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weight,
        )


class TwoHeadFocalBCEWithLogitsLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: Any = 0.75) -> None:
        super().__init__()
        self.gamma = float(gamma)
        if isinstance(alpha, (list, tuple)):
            alpha_tensor = torch.as_tensor([float(x) for x in alpha], dtype=torch.float32)
            if alpha_tensor.numel() != 2:
                raise ValueError(f"Focal alpha list must have length 2, got {alpha_tensor.numel()}")
        else:
            alpha_tensor = torch.as_tensor([float(alpha), float(alpha)], dtype=torch.float32)
        self.register_buffer("alpha", alpha_tensor)

    def _loss_one(self, logit: torch.Tensor, target: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logit, target, reduction="none")
        prob = torch.sigmoid(logit)
        p_t = prob * target + (1.0 - prob) * (1.0 - target)
        alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
        return (alpha_t * (1.0 - p_t).pow(self.gamma) * bce).mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError(f"Expected logits shape [B,2], got {tuple(logits.shape)}")
        if targets.ndim != 2 or targets.shape[1] != 2:
            raise ValueError(f"Expected targets shape [B,2], got {tuple(targets.shape)}")
        targets = targets.to(dtype=logits.dtype, device=logits.device)
        alpha = self.alpha.to(device=logits.device, dtype=logits.dtype)
        loss_blood = self._loss_one(logits[:, 0], targets[:, 0], alpha[0])
        loss_nonblood = self._loss_one(logits[:, 1], targets[:, 1], alpha[1])
        return (loss_blood + loss_nonblood) / 2.0, loss_blood, loss_nonblood


def _auto_two_head_pos_weight(dataset: Any, *, max_pos_weight: float) -> List[float]:
    if dataset is None or not hasattr(dataset, "df"):
        raise ValueError("pos_weight='auto' requires an anchor dataset with df.")
    weights: List[float] = []
    for col in ("y_blood_related", "y_nonblood"):
        if col not in dataset.df.columns:
            raise ValueError(f"Cannot compute auto pos_weight; missing column '{col}'.")
        values = dataset.df[col].astype(float).to_numpy()
        pos = float(np.sum(values > 0))
        neg = float(values.size - pos)
        weight = neg / max(pos, 1.0)
        weights.append(float(min(max(weight, 1.0), float(max_pos_weight))))
    return weights


def _auto_multilabel_pos_weight(dataset: Any, *, max_pos_weight: float) -> List[float]:
    if dataset is None or not hasattr(dataset, "df"):
        raise ValueError("pos_weight='auto' requires an anchor dataset with df.")
    columns = list(getattr(dataset, "target_columns", []) or [])
    if not columns:
        raise ValueError("pos_weight='auto' requires dataset.target_columns.")
    weights: List[float] = []
    for col in columns:
        if col not in dataset.df.columns:
            raise ValueError(f"Cannot compute auto pos_weight; missing column '{col}'.")
        values = dataset.df[col].astype(float).to_numpy()
        pos = float(np.sum(values > 0))
        neg = float(values.size - pos)
        weight = neg / max(pos, 1.0)
        weights.append(float(min(max(weight, 1.0), float(max_pos_weight))))
    LOGGER.info(
        "Auto positive class weights: %s",
        ", ".join(f"{col}={weight:.4f}" for col, weight in zip(columns, weights)),
    )
    return weights


def _build_multilabel_loss(cfg: Any, dataset: Any = None) -> nn.Module:
    loss_cfg = cfg.get("loss", None)
    if not isinstance(loss_cfg, dict):
        loss_cfg = cfg.get("model", {}).get("head", {}).get("loss", None)

    if isinstance(loss_cfg, dict):
        loss_type = str(loss_cfg.get("type", "BCEWithLogitsLoss")).strip().lower()
        if loss_type in {"multilabelbcewithlogitsloss", "multilabelbce", "multilabel_bce"}:
            pos_weight = loss_cfg.get("pos_weight", None)
            if isinstance(pos_weight, str) and pos_weight.strip().lower() == "auto":
                pos_weight = _auto_multilabel_pos_weight(
                    dataset,
                    max_pos_weight=float(loss_cfg.get("max_pos_weight", 20.0)),
                )
            return MultiLabelBCEWithLogitsLoss(pos_weight=pos_weight)
        if loss_type in {"bcewithlogitsloss", "bce", "twoheadbcewithlogitsloss", "twoheadbce"}:
            pos_weight = loss_cfg.get("pos_weight", None)
            if isinstance(pos_weight, str) and pos_weight.strip().lower() == "auto":
                pos_weight = _auto_two_head_pos_weight(
                    dataset,
                    max_pos_weight=float(loss_cfg.get("max_pos_weight", 20.0)),
                )
                LOGGER.info("Auto positive class weights: blood=%.4f nonblood=%.4f", pos_weight[0], pos_weight[1])
            return TwoHeadBCEWithLogitsLoss(pos_weight=pos_weight)
        if loss_type in {"focalloss", "focalbcewithlogitsloss", "twoheadfocalbcewithlogitsloss", "focal_bce"}:
            return TwoHeadFocalBCEWithLogitsLoss(
                gamma=float(loss_cfg.get("gamma", 2.0)),
                alpha=loss_cfg.get("alpha", 0.75),
            )

    return TwoHeadBCEWithLogitsLoss()


def _auto_multiclass_class_weight(
    dataset: Any,
    *,
    class_column: str,
    num_classes: int,
    min_class_weight: float = 0.1,
    max_class_weight: float = 20.0,
) -> List[float]:
    if dataset is None or not hasattr(dataset, "df"):
        raise ValueError("class_weight='auto' requires an anchor dataset with df.")
    if class_column not in dataset.df.columns:
        raise ValueError(f"Cannot compute auto class_weight; missing column '{class_column}'.")
    labels = dataset.df[class_column].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=int(num_classes)).astype(float)
    total = float(np.sum(counts))
    weights: List[float] = []
    for count in counts[: int(num_classes)]:
        raw = total / (float(num_classes) * max(float(count), 1.0))
        clipped = min(max(raw, float(min_class_weight)), float(max_class_weight))
        weights.append(float(clipped))
    LOGGER.info(
        "Auto multiclass CE class weights from '%s': %s",
        class_column,
        ", ".join(f"{idx}={weight:.4f}" for idx, weight in enumerate(weights)),
    )
    return weights


def _build_multiclass_loss(cfg: Any, *, dataset: Any, task_spec: Dict[str, Any]) -> nn.Module:
    loss_cfg = cfg.get("loss", None)
    if not isinstance(loss_cfg, dict):
        loss_cfg = cfg.get("model", {}).get("head", {}).get("loss", None)
    if not isinstance(loss_cfg, dict):
        return nn.CrossEntropyLoss()

    loss_type = str(loss_cfg.get("type", "CrossEntropyLoss")).strip().lower()
    if loss_type not in {"crossentropyloss", "cross_entropy", "ce"}:
        raise ValueError(f"Unsupported multiclass loss type: {loss_cfg.get('type')!r}")

    class_weight = loss_cfg.get("class_weight", None)
    if isinstance(class_weight, str) and class_weight.strip().lower() == "auto":
        class_weight = _auto_multiclass_class_weight(
            dataset,
            class_column=str(cfg.get("class_column", "section_id")),
            num_classes=int(task_spec["num_outputs"]),
            min_class_weight=float(loss_cfg.get("min_class_weight", 0.1)),
            max_class_weight=float(loss_cfg.get("max_class_weight", 20.0)),
        )
    if class_weight is None:
        return nn.CrossEntropyLoss()
    weight_t = torch.as_tensor([float(x) for x in class_weight], dtype=torch.float32)
    if int(weight_t.numel()) != int(task_spec["num_outputs"]):
        raise ValueError(
            f"class_weight length ({weight_t.numel()}) must equal num_classes ({task_spec['num_outputs']})."
        )
    return nn.CrossEntropyLoss(weight=weight_t)


def _two_head_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"Expected logits shape [B,2], got {tuple(logits.shape)}")
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError(f"Expected targets shape [B,2], got {tuple(targets.shape)}")
    loss_blood = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
    loss_nonblood = nn.functional.binary_cross_entropy_with_logits(logits[:, 1], targets[:, 1])
    return (loss_blood + loss_nonblood) / 2.0, loss_blood, loss_nonblood


def _multilabel_batch_loss(
    *,
    logits: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logits.ndim == 1:
        logits = logits.unsqueeze(1)
    if targets.ndim == 1:
        targets = targets.unsqueeze(1)
    loss = criterion(logits, targets)
    if isinstance(loss, tuple) and len(loss) == 3:
        return loss
    return loss, loss, loss


def _train_one_batch_multilabel(
    *,
    model: nn.Module,
    batch: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    task_spec: Dict[str, Any],
) -> Dict[str, float]:
    model.train()
    inputs = batch["inputs"].to(device, non_blocking=True)
    if str(task_spec["task_type"]) == "multiclass":
        targets = batch["task_target"].to(device, non_blocking=True).long().reshape(-1)
    else:
        targets = batch["task_target"].to(device, non_blocking=True).float()

    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    if str(task_spec["task_type"]) == "multiclass":
        loss = criterion(logits, targets)
        loss_blood = loss
        loss_nonblood = loss
    else:
        loss, loss_blood, loss_nonblood = _multilabel_batch_loss(
            logits=logits,
            targets=targets,
            criterion=criterion,
        )
    loss.backward()
    optimizer.step()

    batch_size = int(inputs.shape[0])
    return {
        "count": float(batch_size),
        "total_loss": float(loss.detach().cpu().item()) * batch_size,
        "loss_blood": float(loss_blood.detach().cpu().item()) * batch_size,
        "loss_nonblood": float(loss_nonblood.detach().cpu().item()) * batch_size,
    }


def _vit_layer_id(param_name: str, num_layers: int) -> int:
    if param_name in {"cls_token", "pos_embed", "dist_token", "mask_token"}:
        return 0
    if param_name.startswith("patch_embed"):
        return 0
    if param_name.startswith("blocks."):
        parts = param_name.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            return int(parts[1]) + 1
    if param_name.startswith("layers."):
        parts = param_name.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            return int(parts[1]) + 1
    return int(num_layers) + 1


def _param_matches_no_decay_name(param_name: str, no_decay_names: Sequence[str]) -> bool:
    for item in no_decay_names:
        name = str(item)
        if param_name == name or param_name.endswith(f".{name}"):
            return True
    return False


def _custom_key_sets_no_decay(param_name: str, custom_keys: Dict[str, Any]) -> bool:
    for key, value in custom_keys.items():
        if str(key) not in param_name or not isinstance(value, dict):
            continue
        if float(value.get("decay_mult", 1.0)) == 0.0:
            return True
    return False


def _build_optimizer_param_groups(
    cfg: Any,
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
) -> Any:
    wrapper_cfg = cfg.get("optim_wrapper", {})
    if not isinstance(wrapper_cfg, dict):
        return model.parameters()
    paramwise_cfg = wrapper_cfg.get("paramwise_cfg", None)
    if not isinstance(paramwise_cfg, dict):
        return model.parameters()

    layer_decay_rate = paramwise_cfg.get("layer_decay_rate", None)
    if layer_decay_rate is None:
        return model.parameters()

    layer_decay_rate = float(layer_decay_rate)
    num_layers = int(paramwise_cfg.get("num_layers", 12))
    custom_keys = paramwise_cfg.get("custom_keys", {})
    if not isinstance(custom_keys, dict):
        custom_keys = {}

    no_decay_names: List[str] = []
    no_weight_decay = getattr(model, "no_weight_decay", None)
    if callable(no_weight_decay):
        try:
            no_decay_names.extend([str(name) for name in no_weight_decay()])
        except Exception:
            no_decay_names = []

    groups: Dict[Tuple[int, float], Dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        layer_id = _vit_layer_id(name, num_layers=num_layers)
        lr_scale = layer_decay_rate ** (num_layers + 1 - layer_id)
        use_no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or _param_matches_no_decay_name(name, no_decay_names)
            or _custom_key_sets_no_decay(name, custom_keys)
        )
        group_wd = 0.0 if use_no_decay else float(weight_decay)
        key = (int(layer_id), float(group_wd))
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": float(lr) * float(lr_scale),
                "weight_decay": group_wd,
            }
        groups[key]["params"].append(param)

    LOGGER.info(
        "Using layer-wise LR decay: rate=%.4f num_layers=%d param_groups=%d",
        layer_decay_rate,
        num_layers,
        len(groups),
    )
    return list(groups.values())


def _optimizer_betas(optim_cfg: Dict[str, Any], default: Tuple[float, float] = (0.9, 0.999)) -> Tuple[float, float]:
    value = optim_cfg.get("betas", default)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return float(value[0]), float(value[1])
    return default


def _build_optimizer_and_scheduler(cfg: Any, model: nn.Module):
    wrapper_cfg = cfg.get("optim_wrapper", {})
    if not isinstance(wrapper_cfg, dict):
        wrapper_cfg = {}
    optim_cfg = wrapper_cfg.get("optimizer", None)
    if not isinstance(optim_cfg, dict):
        optim_cfg = cfg.get("optimizer", None)
    if not isinstance(optim_cfg, dict):
        optim_cfg = {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-4}

    opt_type = str(optim_cfg.get("type", "AdamW")).strip().lower()
    lr = float(optim_cfg.get("lr", 1e-4))
    wd = float(optim_cfg.get("weight_decay", 1e-4))
    params = _build_optimizer_param_groups(cfg, model, lr=lr, weight_decay=wd)
    if opt_type == "sgd":
        momentum = float(optim_cfg.get("momentum", 0.9))
        optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=wd)
    elif opt_type == "adam":
        optimizer = torch.optim.Adam(
            params,
            lr=lr,
            weight_decay=wd,
            betas=_optimizer_betas(optim_cfg),
            eps=float(optim_cfg.get("eps", 1e-8)),
        )
    else:
        optimizer = torch.optim.AdamW(
            params,
            lr=lr,
            weight_decay=wd,
            betas=_optimizer_betas(optim_cfg),
            eps=float(optim_cfg.get("eps", 1e-8)),
        )

    scheduler = None
    scheduler_mode = str(cfg.get("scheduler", cfg.get("scheduler_name", ""))).strip().lower()
    if isinstance(cfg.get("scheduler", None), dict):
        scheduler_mode = str(cfg.get("scheduler", {}).get("type", cfg.get("scheduler", {}).get("name", ""))).strip().lower()
    if scheduler_mode in {"linear_warmup_cosine", "linearwarmupcosine"}:
        total_steps = max(1, int(cfg.get("total_steps", 0) or 0))
        warmup_steps = max(0, int(cfg.get("warmup_steps", 0) or 0))

        def lr_lambda(step: int) -> float:
            step = int(step)
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            denom = max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
            return float(0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        setattr(scheduler, "_vce_step_interval", "step")
        return optimizer, scheduler

    sched_cfg = cfg.get("param_scheduler", None)
    if isinstance(sched_cfg, list):
        cosine_cfg = None
        for item in sched_cfg:
            if isinstance(item, dict) and str(item.get("type", "")).lower() == "cosineannealinglr":
                cosine_cfg = item
                break
        if cosine_cfg is not None:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(cosine_cfg.get("T_max", cfg.get("max_epochs", 30))),
                eta_min=float(cosine_cfg.get("eta_min", 1e-6)),
            )
    elif isinstance(cfg.get("scheduler", None), dict):
        cos_cfg = cfg.get("scheduler", {})
        if str(cos_cfg.get("type", "")).lower() == "cosineannealinglr":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(cos_cfg.get("t_max", cfg.get("max_epochs", 30))),
                eta_min=float(cos_cfg.get("eta_min", 1e-6)),
            )

    return optimizer, scheduler


def _override_dataset_ann_file(cfg: Any, split: str, ann_file: Path) -> None:
    key = f"{split}_dataloader"
    dataloader_cfg = cfg.get(key)
    if dataloader_cfg is None:
        raise KeyError(f"Config missing '{key}'.")

    ds_cfg = _get_dataset_cfg(dataloader_cfg)
    ds_cfg["ann_file"] = str(ann_file.resolve())
    ds_cfg["data_root"] = "."


def override_prepared_ann_files(
    cfg: Any,
    *,
    runtime_dir: Path,
    subsets: Sequence[str],
) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for subset in subsets:
        ann_file, _, split_df = load_prepared_galar_2d_subset(
            runtime_dir=runtime_dir,
            subset=subset,
            require_ann=True,
        )
        if ann_file is None:
            raise FileNotFoundError(
                f"Prepared annotation file is missing for subset='{subset}' under {runtime_dir}."
            )
        out[subset] = ann_file
        LOGGER.info(
            "Loaded prepared split: subset=%s rows=%d studies=%d ann=%s",
            subset,
            len(split_df),
            int(split_df["study_id"].nunique()) if "study_id" in split_df.columns else -1,
            ann_file,
        )

    for subset, ann_file in out.items():
        if subset in {"train", "val", "test"}:
            _override_dataset_ann_file(cfg, subset if subset != "test" else "val", ann_file)

    cfg.ann_train = str(out.get("train", Path("")).resolve()) if "train" in out else cfg.get("ann_train")
    cfg.ann_val = str(out.get("val", Path("")).resolve()) if "val" in out else cfg.get("ann_val")
    if "test" in out:
        cfg.ann_test = str(out["test"].resolve())

    if cfg.val_dataloader.get("sampler") is None:
        cfg.val_dataloader["sampler"] = dict(type="DefaultSampler", shuffle=False)
    cfg.val_dataloader["sampler"]["shuffle"] = False
    cfg.val_dataloader["sampler"]["round_up"] = False
    return out


def configure_model_for_task(cfg: Any, task_spec: Dict[str, Any]) -> int:
    model_cfg = cfg.get("model", None)
    if not isinstance(model_cfg, dict):
        raise KeyError("Config missing model dict for MMPreTrain ImageClassifier.")
    if str(model_cfg.get("type", "")).strip() != "ImageClassifier":
        raise ValueError("Galar 2D MMPreTrain pipeline requires model.type='ImageClassifier'.")
    head_cfg = model_cfg.get("head", None)
    if not isinstance(head_cfg, dict):
        raise KeyError("Config model is missing head dict.")

    num_classes = 2 if task_spec["task_type"] == "binary" else int(task_spec["num_outputs"])
    head_cfg["num_classes"] = int(num_classes)
    cfg.num_classes = int(num_classes)
    return int(num_classes)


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
    cfg.train_cfg["val_interval"] = 1
    # mmengine EpochBasedTrainLoop does not accept this key.
    cfg.train_cfg.pop("early_stop_patience", None)

    if cfg.get("default_hooks") is None:
        cfg.default_hooks = {}
    if cfg.default_hooks.get("checkpoint") is None:
        cfg.default_hooks["checkpoint"] = dict(type="CheckpointHook")

    ckpt_hook = cfg.default_hooks["checkpoint"]
    ckpt_hook["out_dir"] = str(checkpoints_dir)
    ckpt_hook["interval"] = 1
    ckpt_hook["by_epoch"] = True
    ckpt_hook["save_last"] = True
    ckpt_hook["max_keep_ckpts"] = 3
    ckpt_hook.pop("save_best", None)
    ckpt_hook.pop("rule", None)

    if cfg.get("env_cfg") is None:
        cfg.env_cfg = {}
    if deterministic:
        cfg.env_cfg["cudnn_benchmark"] = False


def _binary_positive_prob(prob_vec: np.ndarray) -> float:
    vec = np.asarray(prob_vec, dtype=float).reshape(-1)
    if vec.size == 0:
        raise ValueError("Empty probability vector for binary task.")
    if vec.size == 1:
        return float(vec[0])
    return float(vec[1])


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
        micro_auprc = (
            float(average_precision_score(y_true_oh.ravel(), y_prob_np.ravel()))
            if np.sum(y_true_oh.ravel() > 0) > 0
            else float("nan")
        )
    except ValueError:
        micro_auprc = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true_oh.ravel(), y_pred_oh.ravel(), labels=[0, 1]).ravel()
    mcc = float(matthews_corrcoef(y_true_np, y_pred))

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
) -> Dict[str, float]:
    if task_spec["task_type"] == "binary":
        return {k: float(v) if isinstance(v, (np.floating, float, int)) else v for k, v in compute_binary_frame_metrics(y_true=y_true, y_prob=y_prob, threshold=threshold).items()}

    summary = _compute_multiclass_summary(
        y_true=y_true,
        y_prob=y_prob,
        label_names=[str(x) for x in task_spec["label_names"]],
    )
    return summary


def _select_primary_metric(summary: Dict[str, float], primary_key: str) -> float:
    candidates = [str(primary_key).strip()]
    candidates.extend(
        [
            "frame_f1",
            "frame_auprc",
            "frame_macro_f1",
            "frame_macro_auprc",
            "frame_balanced_acc",
            "frame_accuracy",
            "frame_auroc",
            "frame_macro_auroc",
        ]
    )
    for key in candidates:
        if key in summary:
            return float(summary[key])
    raise KeyError(
        f"Primary metric '{primary_key}' not found. Available keys={sorted(summary.keys())}"
    )


TRAINING_HISTORY_FIELDS = [
    "run_id",
    "epoch",
    "max_epochs",
    "step",
    "validation_type",
    "validation_index",
    "validation_count_target",
    "train_total_loss",
    "train_loss_blood",
    "train_loss_nonblood",
    "val_loss",
    "val_loss_blood",
    "val_loss_nonblood",
    "val_primary",
    "primary_metric",
    "lr",
    "is_best",
    "validation_skipped",
    "bad_epochs",
    "checkpoint",
    "best_checkpoint",
    "epoch_elapsed_sec",
]


def _current_lr(optimizer: torch.optim.Optimizer) -> float:
    if not optimizer.param_groups:
        return float("nan")
    return float(optimizer.param_groups[0].get("lr", float("nan")))


def _append_training_history_row(metrics_dir: Path, row: Dict[str, Any]) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / "training_history.csv"
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRAINING_HISTORY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in TRAINING_HISTORY_FIELDS})


def _seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def _save_model_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    *,
    epoch: int,
    primary_metric: float,
    val_loss: float,
) -> None:
    raw_model = _unwrap_model(model)
    payload = {
        "meta": {
            "epoch": int(epoch),
            "val_primary": float(primary_metric),
            "val_loss": float(val_loss),
        },
        "state_dict": raw_model.state_dict(),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(checkpoint_path))


def _save_resume_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    checkpoint_path: Path,
    epoch: int,
    completed_steps: int,
    best_primary: float,
    best_val_loss: float,
    bad_epochs: int,
) -> None:
    raw_model = _unwrap_model(model)
    payload = {
        "meta": {
            "epoch": int(epoch),
            "completed_steps": int(completed_steps),
            "best_primary": float(best_primary),
            "best_val_loss": float(best_val_loss),
            "bad_epochs": int(bad_epochs),
        },
        "state_dict": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(checkpoint_path)


def _load_training_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    checkpoint_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    _unwrap_model(model).load_state_dict(state_dict, strict=True)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("optimizer"), dict):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and isinstance(ckpt, dict) and isinstance(ckpt.get("scheduler"), dict):
        scheduler.load_state_dict(ckpt["scheduler"])
    meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    return meta if isinstance(meta, dict) else {}


def _train_one_epoch_multilabel(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    log_interval: int = 0,
    rank: int = 0,
    epoch: int = 0,
    step_offset: int = 0,
    task_spec: Dict[str, Any],
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_loss_blood = 0.0
    total_loss_nonblood = 0.0
    total_count = 0
    start_time = time.perf_counter()
    data_wait_sum = 0.0
    compute_sum = 0.0
    iterator = iter(dataloader)
    step_idx = 0

    while True:
        data_start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            break
        data_wait = time.perf_counter() - data_start
        data_wait_sum += float(data_wait)
        step_idx += 1

        compute_start = time.perf_counter()
        stats = _train_one_batch_multilabel(
            model=model,
            batch=batch,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            task_spec=task_spec,
        )
        if scheduler is not None and getattr(scheduler, "_vce_step_interval", "") == "step":
            scheduler.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        compute_time = time.perf_counter() - compute_start
        compute_sum += float(compute_time)

        total_loss += float(stats["total_loss"])
        total_loss_blood += float(stats["loss_blood"])
        total_loss_nonblood += float(stats["loss_nonblood"])
        total_count += int(stats["count"])
        if int(rank) == 0 and int(log_interval) > 0 and step_idx % int(log_interval) == 0:
            elapsed = max(time.perf_counter() - start_time, 1e-9)
            avg_data = data_wait_sum / max(step_idx, 1)
            avg_compute = compute_sum / max(step_idx, 1)
            LOGGER.info(
                "Train progress: epoch=%d local_step=%d global_step=%d samples=%d "
                "steps_per_sec=%.4f avg_data_wait_sec=%.4f avg_compute_sec=%.4f",
                int(epoch),
                int(step_idx),
                int(step_offset + step_idx),
                int(total_count),
                float(step_idx / elapsed),
                float(avg_data),
                float(avg_compute),
            )

    denom = max(total_count, 1)
    return {
        "total_loss": float(total_loss / denom),
        "loss_blood": float(total_loss_blood / denom),
        "loss_nonblood": float(total_loss_nonblood / denom),
    }


def _validate_one_epoch_multilabel(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    primary_metric_key: str,
    task_spec: Dict[str, Any],
    aggregation: str,
) -> Dict[str, Any]:
    model.eval()
    local_loss_sum = 0.0
    local_loss_blood_sum = 0.0
    local_loss_nonblood_sum = 0.0
    local_count = 0
    local_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch["inputs"].to(device, non_blocking=True)
            if str(task_spec["task_type"]) == "multiclass":
                targets = batch["task_target"].to(device, non_blocking=True).long().reshape(-1)
            else:
                targets = batch["task_target"].to(device, non_blocking=True).float()
                if targets.ndim == 1:
                    targets = targets.unsqueeze(1)

            logits = model(inputs)
            if str(task_spec["task_type"]) == "multiclass":
                loss = criterion(logits, targets)
                loss_blood = loss
                loss_nonblood = loss
                per_sample_loss = nn.functional.cross_entropy(logits, targets, reduction="none")
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            else:
                loss, loss_blood, loss_nonblood = _multilabel_batch_loss(
                    logits=logits,
                    targets=targets,
                    criterion=criterion,
                )
                if logits.ndim == 1:
                    logits = logits.unsqueeze(1)
                pos_weight = getattr(criterion, "pos_weight", None)
                if pos_weight is not None:
                    pos_weight = pos_weight.to(device=logits.device, dtype=logits.dtype)
                per_sample_loss = nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    targets,
                    pos_weight=pos_weight,
                    reduction="none",
                ).mean(dim=1)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
            y_true = targets.detach().cpu().numpy()
            per_sample_loss_np = per_sample_loss.detach().cpu().numpy().reshape(-1)

            batch_size = int(inputs.shape[0])
            local_loss_sum += float(loss.detach().cpu().item()) * batch_size
            local_loss_blood_sum += float(loss_blood.detach().cpu().item()) * batch_size
            local_loss_nonblood_sum += float(loss_nonblood.detach().cpu().item()) * batch_size
            local_count += batch_size

            study_ids = [str(x) for x in batch["study_id"]]
            frame_indices = [int(x) for x in batch["frame_idx"]]
            for i in range(batch_size):
                local_rows.append(
                    {
                        "study_id": study_ids[i],
                        "frame_idx": int(frame_indices[i]),
                        "y_true": (
                            int(y_true[i])
                            if str(task_spec["task_type"]) == "multiclass"
                            else np.asarray(y_true[i], dtype=float).reshape(-1).tolist()
                        ),
                        "y_prob": np.asarray(probs[i], dtype=float).reshape(-1).tolist(),
                        "loss": float(per_sample_loss_np[i]),
                    }
                )

    gathered = _dist_all_gather_object(
        {
            "loss_sum": float(local_loss_sum),
            "loss_blood_sum": float(local_loss_blood_sum),
            "loss_nonblood_sum": float(local_loss_nonblood_sum),
            "count": int(local_count),
            "rows": local_rows,
        }
    )

    rank, _ = _rank_world()
    result_obj: Optional[Dict[str, Any]] = None
    if rank == 0:
        global_loss_sum = 0.0
        global_loss_blood_sum = 0.0
        global_loss_nonblood_sum = 0.0
        global_count = 0
        dedup: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for payload in gathered:
            if not isinstance(payload, dict):
                continue
            global_loss_sum += float(payload.get("loss_sum", 0.0))
            global_loss_blood_sum += float(payload.get("loss_blood_sum", 0.0))
            global_loss_nonblood_sum += float(payload.get("loss_nonblood_sum", 0.0))
            global_count += int(payload.get("count", 0))
            for row in payload.get("rows", []):
                key = (str(row["study_id"]), int(row["frame_idx"]))
                dedup[key] = row

        if not dedup:
            raise RuntimeError("Validation produced zero samples.")

        rows = [dedup[k] for k in sorted(dedup.keys())]
        if any("loss" in r for r in rows):
            dedup_loss = float(np.mean([float(r.get("loss", np.nan)) for r in rows]))
            if np.isfinite(dedup_loss):
                global_loss_sum = dedup_loss * len(rows)
                global_loss_blood_sum = global_loss_sum
                global_loss_nonblood_sum = global_loss_sum
                global_count = len(rows)
        y_true = np.asarray([r["y_true"] for r in rows], dtype=float)
        y_prob = np.asarray([r["y_prob"] for r in rows], dtype=float)
        study_ids = [str(r["study_id"]) for r in rows]

        if task_spec["task_type"] == "binary":
            y_true_bin = y_true.reshape(-1)
            y_prob_bin = y_prob.reshape(-1)
            frame_summary = compute_binary_frame_metrics(
                y_true=y_true_bin,
                y_prob=y_prob_bin,
                threshold=threshold,
            )
            frame_rows = []
        elif task_spec["task_type"] == "multiclass":
            y_true_cls = y_true.reshape(-1).astype(int)
            frame_summary = _compute_multiclass_summary(
                y_true=y_true_cls,
                y_prob=y_prob,
                label_names=[str(x) for x in task_spec["label_names"]],
            )
            frame_rows = []
        else:
            frame_summary = compute_multilabel_frame_metrics(
                y_true=y_true,
                y_prob=y_prob,
                thresholds=threshold,
                label_names=[str(x) for x in task_spec["label_names"]],
            )
            frame_rows = frame_summary.pop("per_class")

        agg = aggregate_probs_by_video(probs=y_prob, study_ids=study_ids, mode=aggregation)
        sorted_ids = sorted(agg.keys())
        y_prob_video = np.vstack([np.asarray(agg[sid], dtype=float).reshape(-1) for sid in sorted_ids])
        y_true_video = []
        study_arr = np.asarray(study_ids, dtype=object)
        for sid in sorted_ids:
            mask = study_arr == sid
            if task_spec["task_type"] == "multiclass":
                values, counts = np.unique(y_true[mask].astype(int), return_counts=True)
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
            video_summary = _compute_multiclass_summary(
                y_true=y_true_video.reshape(-1).astype(int),
                y_prob=y_prob_video,
                label_names=[str(x) for x in task_spec["label_names"]],
            )
            video_rows = []
        else:
            video_summary = compute_video_multilabel_metrics(
                y_true_video=y_true_video,
                y_prob_video=y_prob_video,
                thresholds=threshold,
            )
            video_rows = video_summary.pop("video_per_class", [])

        val_loss = float(global_loss_sum / max(global_count, 1))
        val_loss_blood = float(global_loss_blood_sum / max(global_count, 1))
        val_loss_nonblood = float(global_loss_nonblood_sum / max(global_count, 1))
        val_primary = _select_primary_metric(frame_summary, primary_key=primary_metric_key)
        result_obj = {
            "val_loss": val_loss,
            "val_loss_blood": val_loss_blood,
            "val_loss_nonblood": val_loss_nonblood,
            "val_primary": float(val_primary),
            "frame_summary": frame_summary,
            "frame_rows": frame_rows,
            "video_summary": video_summary,
            "video_rows": video_rows,
        }

    result_obj = _dist_broadcast_object(result_obj, src=0)
    if result_obj is None:
        raise RuntimeError("Failed to broadcast multilabel validation results.")
    return result_obj


def _save_best_checkpoint(
    runner: Any,
    checkpoint_path: Path,
    *,
    epoch: int,
    primary_metric: float,
    val_loss: float,
) -> None:
    model = _unwrap_model(runner.model)
    state = {
        "meta": {
            "epoch": int(epoch),
            "iter": int(getattr(runner, "iter", -1)),
            "val_primary": float(primary_metric),
            "val_loss": float(val_loss),
        },
        "state_dict": model.state_dict(),
    }
    torch.save(state, str(checkpoint_path))


def _distributed_validate_one_epoch(
    runner: Any,
    *,
    task_spec: Dict[str, Any],
    threshold: float,
    primary_metric_key: str,
) -> Tuple[float, float]:
    from mmengine.dist import all_gather_object, broadcast_object_list, is_main_process

    if getattr(runner, "val_loop", None) is None:
        raise RuntimeError("runner.val_loop is not available. val_dataloader is required.")

    dataloader = runner.val_loop.dataloader
    model = _unwrap_model(runner.model)

    y_true_rows: List[int] = []
    y_prob_rows: List[np.ndarray | float] = []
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

            preds = model._run_forward(processed, mode="predict")
            if not isinstance(preds, (list, tuple)):
                raise TypeError(
                    f"Expected prediction outputs to be list/tuple, got {type(preds).__name__}"
                )

            batch_size = len(preds)
            if batch_size == 0:
                continue

            total_loss += float(loss_tensor.detach().cpu().item()) * batch_size
            total_samples += batch_size

            for pred in preds:
                prob_vec, gt = _extract_pred_score_and_label(pred)
                if task_spec["task_type"] == "binary":
                    y_prob_rows.append(_binary_positive_prob(prob_vec))
                else:
                    y_prob_rows.append(np.asarray(prob_vec, dtype=float).reshape(-1))
                y_true_rows.append(int(gt))

    if was_training:
        model.train()

    local_payload: Dict[str, Any] = {
        "loss_sum": float(total_loss),
        "count": int(total_samples),
        "y_true": [int(x) for x in y_true_rows],
    }
    if task_spec["task_type"] == "binary":
        local_payload["y_prob"] = [float(x) for x in y_prob_rows]
    else:
        local_payload["y_prob"] = [np.asarray(x, dtype=float).tolist() for x in y_prob_rows]

    gathered = all_gather_object(local_payload)
    result_holder: List[Optional[Dict[str, float]]] = [None]

    if is_main_process():
        global_loss_sum = 0.0
        global_count = 0
        global_y_true: List[int] = []
        global_y_prob: List[Any] = []

        for part in gathered:
            if part is None:
                continue
            global_loss_sum += float(part["loss_sum"])
            global_count += int(part["count"])
            global_y_true.extend(int(x) for x in part["y_true"])
            global_y_prob.extend(part["y_prob"])

        if global_count == 0:
            raise RuntimeError("Validation produced zero samples globally.")

        y_true = np.asarray(global_y_true, dtype=int)
        if task_spec["task_type"] == "binary":
            y_prob = np.asarray(global_y_prob, dtype=float).reshape(-1)
        else:
            y_prob = np.asarray(global_y_prob, dtype=float)

        val_loss = float(global_loss_sum / global_count)
        summary = _compute_frame_summary(
            task_spec=task_spec,
            y_true=y_true,
            y_prob=y_prob,
            threshold=threshold,
        )
        val_primary = _select_primary_metric(summary, primary_key=primary_metric_key)
        result_holder[0] = {
            "val_loss": float(val_loss),
            "val_primary": float(val_primary),
        }

    broadcast_object_list(result_holder, src=0)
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
) -> None:
    from mmengine.dist import is_main_process
    from mmengine.hooks import Hook
    from mmengine.registry import HOOKS

    @HOOKS.register_module(force=True)
    class GalarValMonitorHook(Hook):
        priority = "LOW"

        def __init__(self) -> None:
            super().__init__()
            self.best_primary = float("-inf")
            self.best_val_loss = float("inf")
            self.bad_epochs = 0
            self.best_ckpt_path = checkpoints_dir / "best_primary.pth"

        def after_val_epoch(self, runner: Any, metrics: Optional[Dict[str, Any]] = None) -> None:
            epoch_num = int(getattr(runner, "epoch", 0)) + 1
            val_loss, val_primary = _distributed_validate_one_epoch(
                runner=runner,
                task_spec=task_spec,
                threshold=threshold,
                primary_metric_key=primary_metric_key,
            )

            LOGGER.info(
                "[GalarMonitor] epoch=%d val_loss=%.6f val_primary=%.6f",
                epoch_num,
                val_loss,
                val_primary,
            )

            if val_primary > self.best_primary:
                self.best_primary = float(val_primary)
                if is_main_process():
                    _save_best_checkpoint(
                        runner=runner,
                        checkpoint_path=self.best_ckpt_path,
                        epoch=epoch_num,
                        primary_metric=val_primary,
                        val_loss=val_loss,
                    )
                    LOGGER.info(
                        "[GalarMonitor] New best_primary at epoch %d: %.6f -> saved %s",
                        epoch_num,
                        val_primary,
                        self.best_ckpt_path,
                    )

            if val_loss < self.best_val_loss:
                self.best_val_loss = float(val_loss)
                self.bad_epochs = 0
            else:
                self.bad_epochs += 1
                if self.bad_epochs >= early_stop_patience:
                    LOGGER.info(
                        "[GalarMonitor] Early stopping triggered at epoch %d "
                        "because val_loss did not improve for %d validations.",
                        epoch_num,
                        early_stop_patience,
                    )
                    _set_stop_flag(runner)

    if cfg.get("custom_hooks") is None:
        cfg.custom_hooks = []
    cfg.custom_hooks.append(dict(type="GalarValMonitorHook"))


def find_checkpoints(work_dir: Path, checkpoints_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    return _find_checkpoints_common(
        work_dir=work_dir,
        checkpoints_dir=checkpoints_dir,
        best_name="best_primary.pth",
    )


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


def run_multilabel_training(
    *,
    cfg: Any,
    args: argparse.Namespace,
    task_spec: Dict[str, Any],
    task_name: str,
    work_dir: Path,
    checkpoints_dir: Path,
    metrics_dir: Path,
    runtime_dir: Optional[Path],
    anchor_paths: Optional[Dict[str, Any]],
) -> int:
    """Manual 2D training loop for multilabel tasks."""
    _maybe_init_distributed()
    rank, world_size = _rank_world()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(
        f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    _seed_everything(seed=int(args.seed), deterministic=bool(args.deterministic))

    image_size = int(cfg.get("image_size", 224))
    if anchor_paths is not None:
        train_dataset = build_anchor_2d_dataset(
            cfg=cfg,
            args=args,
            task_spec=task_spec,
            anchor_paths=anchor_paths,
            split="train",
        )
        val_dataset = build_anchor_2d_dataset(
            cfg=cfg,
            args=args,
            task_spec=task_spec,
            anchor_paths=anchor_paths,
            split="val",
        )
        data_source = str(anchor_paths.get("root") or anchor_paths["splits"]["train"]["anchors"])
    else:
        if runtime_dir is None:
            raise ValueError("runtime_dir is required when anchor_data is not configured.")
        _, _, train_df = load_prepared_galar_2d_subset(runtime_dir=runtime_dir, subset="train", require_ann=False)
        _, _, val_df = load_prepared_galar_2d_subset(runtime_dir=runtime_dir, subset="val", require_ann=False)
        train_dataset = Galar2DDataset(
            manifest_csv=train_df,
            task_name=task_name,
            transform=build_frame_transform(cfg=cfg, split="train"),
            return_full_label_vec=False,
        )
        val_dataset = Galar2DDataset(
            manifest_csv=val_df,
            task_name=task_name,
            transform=build_frame_transform(cfg=cfg, split="val"),
            return_full_label_vec=False,
        )
        data_source = str(runtime_dir)

    train_loader_cfg = cfg.get("train_dataloader", {}) if isinstance(cfg.get("train_dataloader", {}), dict) else {}
    val_loader_cfg = cfg.get("val_dataloader", {}) if isinstance(cfg.get("val_dataloader", {}), dict) else {}
    batch_size = int(train_loader_cfg.get("batch_size", cfg.get("batch_size", 32)))
    val_batch_size = int(
        val_loader_cfg.get(
            "batch_size",
            cfg.get("eval_batch_size", batch_size),
        )
    )
    num_workers = int(train_loader_cfg.get("num_workers", cfg.get("num_workers", 4)))
    val_num_workers = int(val_loader_cfg.get("num_workers", cfg.get("num_workers", num_workers)))

    train_batch_sampler = None
    sampler_mode = "natural"
    total_steps: Optional[int] = None
    steps_per_epoch: Optional[int] = None
    if anchor_paths is not None:
        total_steps, steps_per_epoch = _training_step_plan(
            cfg,
            dataset_len=len(train_dataset),
            batch_size=batch_size,
            world_size=world_size,
        )
        train_batch_sampler, sampler_mode, total_steps, steps_per_epoch = build_train_batch_sampler(
            cfg=cfg,
            dataset=train_dataset,
            batch_size=batch_size,
            seed=int(args.seed),
            rank=rank,
            world_size=world_size,
            num_batches=total_steps,
        )
        cfg.total_steps = int(total_steps)
        cfg.steps_per_epoch = int(steps_per_epoch)
        _check_no_replacement_pass_coverage(
            dataset_len=len(train_dataset),
            batch_size=batch_size,
            world_size=world_size,
            rank=rank,
            total_steps=int(total_steps),
            num_passes=float(cfg.get("num_passes", 0) or 0),
            sampler_mode=sampler_mode,
        )

    train_sampler = None
    val_sampler = None
    if world_size > 1 and train_batch_sampler is None:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )
    if world_size > 1:
        if _use_shard_contiguous_val_sampler(cfg, val_dataset):
            val_sampler = PathologyShardContiguousDistributedSampler(
                val_dataset,
                rank=rank,
                world_size=world_size,
            )
            if rank == 0:
                LOGGER.info("Validation sampler: %s", val_sampler.summary())
        else:
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
            if rank == 0:
                LOGGER.info("Validation sampler: DistributedSampler(shuffle=False)")

    if train_batch_sampler is not None:
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            **dataloader_worker_kwargs(train_loader_cfg, num_workers=num_workers),
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            **dataloader_worker_kwargs(train_loader_cfg, num_workers=num_workers),
        )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=val_num_workers,
        pin_memory=torch.cuda.is_available(),
        **dataloader_worker_kwargs(val_loader_cfg, num_workers=val_num_workers),
    )

    model = build_torchvision_2d_model(cfg=cfg, task_spec=task_spec).to(device)
    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            output_device=local_rank if torch.cuda.is_available() else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )

    criterion = (
        _build_multiclass_loss(cfg, dataset=train_dataset, task_spec=task_spec)
        if str(task_spec["task_type"]) == "multiclass"
        else _build_multilabel_loss(cfg, dataset=train_dataset)
    ).to(device)
    optimizer, scheduler = _build_optimizer_and_scheduler(cfg, _unwrap_model(model))

    resume_meta: Dict[str, Any] = {}
    resume_path: Optional[Path] = None
    latest_resume_path = checkpoints_dir / "latest_resume.pth"
    if args.resume_from is not None:
        resume_path = args.resume_from.resolve()
    elif bool(args.auto_resume) and latest_resume_path.exists():
        resume_path = latest_resume_path.resolve()
    if resume_path is not None:
        resume_meta = _load_training_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            checkpoint_path=resume_path,
            device=device,
        )
        if "completed_steps" not in resume_meta:
            if rank == 0:
                LOGGER.warning(
                    "Checkpoint %s does not contain optimizer progress; using it as model initialization and restarting training steps.",
                    resume_path,
                )
            resume_meta = {}
        if rank == 0:
            LOGGER.info(
                "Resumed training from %s at epoch=%s completed_steps=%s",
                resume_path,
                resume_meta.get("epoch", "?"),
                resume_meta.get("completed_steps", "?"),
            )

    max_epochs = int(cfg.get("max_epochs", cfg.get("train_cfg", {}).get("max_epochs", 30)))
    if total_steps is not None and steps_per_epoch is not None:
        max_epochs = int(math.ceil(float(total_steps) / float(max(steps_per_epoch, 1))))
    threshold = float(cfg.get("threshold", cfg.get("metrics", {}).get("threshold", 0.5)))
    aggregation = str(cfg.get("metrics", {}).get("aggregation", "mean"))
    primary_metric = str(cfg.get("metrics", {}).get("primary_metric", "frame_macro_f1"))
    skip_validation = bool(cfg.get("skip_validation", False))
    train_log_interval = int(cfg.get("train_log_interval", 0) or 0)
    patience = int(
        cfg.get(
            "early_stop_patience",
            cfg.get("train_cfg", {}).get("early_stop_patience", args.early_stop_patience),
        )
    )
    enable_early_stopping = bool(cfg.get("enable_early_stopping", anchor_paths is None))

    if rank == 0:
        LOGGER.info(
            "Manual multilabel 2D training: task=%s work_dir=%s world_size=%d data=%s",
            task_name,
            work_dir,
            world_size,
            data_source,
        )
        LOGGER.info(
            "Data: train=%d val=%d image_size=%d batch_size=%d val_batch_size=%d",
            len(train_dataset),
            len(val_dataset),
            image_size,
            batch_size,
            val_batch_size,
        )
        if train_batch_sampler is not None:
            LOGGER.info(
                "Training sampler: mode=%s total_steps=%d steps_per_epoch=%d",
                sampler_mode,
                int(total_steps or 0),
                int(steps_per_epoch or 0),
            )
    if rank == 0 and bool(cfg.get("compute_complexity", True)):
        input_mode = str(cfg.get("anchor_input_mode", cfg.get("input_mode", "image"))).strip().lower()
        if input_mode in {"clip", "temporal", "class2"}:
            clip_cfg = cfg.get("clip", {}) if isinstance(cfg.get("clip", {}), dict) else {}
            complexity = compute_model_complexity_3d(
                model=_unwrap_model(model),
                input_shape=(
                    3,
                    int(cfg.get("clip_len", clip_cfg.get("clip_len", 8))),
                    int(cfg.get("image_size", 224)),
                    int(cfg.get("image_size", 224)),
                ),
                add_batch_dim=False,
            )
        else:
            complexity = compute_model_complexity(
                model=_unwrap_model(model),
                input_shape=tuple(int(x) for x in args.input_shape),
            )
        write_model_complexity(metrics_dir, args.run_id, complexity)
        LOGGER.info(
            "Model complexity: params=%s flops=%s",
            complexity["params_str"],
            complexity["flops_str"],
        )
    elif rank == 0:
        LOGGER.info("Model complexity calculation skipped by config.")

    _dist_barrier()

    best_primary = float(resume_meta.get("best_primary", float("-inf")))
    best_val_loss = float(resume_meta.get("best_val_loss", float("inf")))
    bad_epochs = int(resume_meta.get("bad_epochs", 0) or 0)
    best_ckpt_path = checkpoints_dir / "best_primary.pth"
    train_iter = iter(train_loader) if train_batch_sampler is not None else None
    completed_steps = int(resume_meta.get("completed_steps", 0) or 0)
    start_epoch = int(resume_meta.get("epoch", 0) or 0) + 1
    last_validation_step = -1
    validation_index = 0
    validation_count_target = int(cfg.get("validation_count", 0) or 0)
    force_final_validation = bool(cfg.get("force_final_validation", anchor_paths is not None))

    for epoch in range(start_epoch, max_epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if train_iter is not None:
            remaining_steps = int(total_steps or 0) - int(completed_steps)
            if remaining_steps <= 0:
                break
            steps_this_epoch = min(int(steps_per_epoch or remaining_steps), remaining_steps)
            train_epoch_iter = itertools.islice(train_iter, steps_this_epoch)
        else:
            steps_this_epoch = len(train_loader)
            train_epoch_iter = train_loader

        epoch_start = time.perf_counter()
        train_loss = _train_one_epoch_multilabel(
            model=model,
            dataloader=train_epoch_iter,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            log_interval=train_log_interval,
            rank=rank,
            epoch=epoch,
            step_offset=completed_steps,
            task_spec=task_spec,
            scheduler=scheduler,
        )
        completed_steps += int(steps_this_epoch)

        if skip_validation:
            if scheduler is not None and getattr(scheduler, "_vce_step_interval", "") != "step":
                scheduler.step()
            if rank == 0:
                LOGGER.info(
                    "Epoch %d/%d step=%d train_loss=%.6f validation=skipped",
                    epoch,
                    max_epochs,
                    completed_steps,
                    float(train_loss["total_loss"]),
                )
                last_ckpt = checkpoints_dir / "latest_no_validation.pth"
                _save_model_checkpoint(
                    model=model,
                    checkpoint_path=last_ckpt,
                    epoch=epoch,
                    primary_metric=float("nan"),
                    val_loss=float("nan"),
                )
                (checkpoints_dir / "last_checkpoint").write_text(
                    str(last_ckpt.resolve()),
                    encoding="utf-8",
                )
                _append_training_history_row(
                    metrics_dir,
                    {
                        "run_id": args.run_id,
                        "epoch": int(epoch),
                        "max_epochs": int(max_epochs),
                        "step": int(completed_steps),
                        "validation_type": "skipped",
                        "validation_index": "",
                        "validation_count_target": int(validation_count_target),
                        "train_total_loss": float(train_loss["total_loss"]),
                        "train_loss_blood": float(train_loss["loss_blood"]),
                        "train_loss_nonblood": float(train_loss["loss_nonblood"]),
                        "val_loss": float("nan"),
                        "val_loss_blood": float("nan"),
                        "val_loss_nonblood": float("nan"),
                        "val_primary": float("nan"),
                        "primary_metric": primary_metric,
                        "lr": _current_lr(optimizer),
                        "is_best": 0,
                        "validation_skipped": 1,
                        "bad_epochs": int(bad_epochs),
                        "checkpoint": str(last_ckpt.resolve()),
                        "best_checkpoint": "",
                        "epoch_elapsed_sec": float(time.perf_counter() - epoch_start),
                    },
                )
                _save_resume_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    checkpoint_path=latest_resume_path,
                    epoch=epoch,
                    completed_steps=completed_steps,
                    best_primary=best_primary,
                    best_val_loss=best_val_loss,
                    bad_epochs=bad_epochs,
                )
            if total_steps is not None and completed_steps >= int(total_steps):
                break
            continue

        val_result = _validate_one_epoch_multilabel(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            primary_metric_key=primary_metric,
            task_spec=task_spec,
            aggregation=aggregation,
        )
        last_validation_step = int(completed_steps)
        validation_index += 1

        if scheduler is not None and getattr(scheduler, "_vce_step_interval", "") != "step":
            scheduler.step()

        if rank == 0:
            val_loss = float(val_result["val_loss"])
            val_primary = float(val_result["val_primary"])
            frame_summary = dict(val_result["frame_summary"])
            frame_rows = list(val_result["frame_rows"])
            video_summary = dict(val_result["video_summary"])
            video_rows = list(val_result["video_rows"])

            LOGGER.info(
                "Epoch %d/%d step=%d train_loss=%.6f val_loss=%.6f val_primary=%.6f",
                epoch,
                max_epochs,
                completed_steps,
                float(train_loss["total_loss"]),
                val_loss,
                val_primary,
            )

            write_metrics_csv(
                output_dir=str(metrics_dir),
                run_id=args.run_id,
                dataset="galar2d",
                split="val",
                summary_dict=frame_summary,
                per_class_rows=frame_rows,
            )
            write_metrics_csv(
                output_dir=str(metrics_dir),
                run_id=args.run_id,
                dataset="galar2d",
                split="val_video",
                summary_dict=video_summary,
                per_class_rows=video_rows,
            )

            is_best = val_primary > best_primary
            if is_best:
                best_primary = float(val_primary)
                _save_model_checkpoint(
                    model=model,
                    checkpoint_path=best_ckpt_path,
                    epoch=epoch,
                    primary_metric=val_primary,
                    val_loss=val_loss,
                )
                LOGGER.info("New best checkpoint: epoch=%d val_primary=%.6f", epoch, val_primary)

            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                bad_epochs = 0
            else:
                bad_epochs += 1

            _append_training_history_row(
                metrics_dir,
                {
                    "run_id": args.run_id,
                    "epoch": int(epoch),
                    "max_epochs": int(max_epochs),
                    "step": int(completed_steps),
                    "validation_type": "regular",
                    "validation_index": int(validation_index),
                    "validation_count_target": int(validation_count_target),
                    "train_total_loss": float(train_loss["total_loss"]),
                    "train_loss_blood": float(train_loss["loss_blood"]),
                    "train_loss_nonblood": float(train_loss["loss_nonblood"]),
                    "val_loss": float(val_loss),
                    "val_loss_blood": float(val_result.get("val_loss_blood", float("nan"))),
                    "val_loss_nonblood": float(val_result.get("val_loss_nonblood", float("nan"))),
                    "val_primary": float(val_primary),
                    "primary_metric": primary_metric,
                    "lr": _current_lr(optimizer),
                    "is_best": int(is_best),
                    "validation_skipped": 0,
                    "bad_epochs": int(bad_epochs),
                    "checkpoint": str(best_ckpt_path.resolve()) if best_ckpt_path.exists() else "",
                    "best_checkpoint": str(best_ckpt_path.resolve()) if best_ckpt_path.exists() else "",
                    "epoch_elapsed_sec": float(time.perf_counter() - epoch_start),
                },
            )
            _save_resume_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                checkpoint_path=latest_resume_path,
                epoch=epoch,
                completed_steps=completed_steps,
                best_primary=best_primary,
                best_val_loss=best_val_loss,
                bad_epochs=bad_epochs,
            )

            should_stop = bool(enable_early_stopping and bad_epochs >= patience)
        else:
            should_stop = False

        should_stop = bool(_dist_broadcast_object(should_stop, src=0))
        if should_stop:
            if rank == 0:
                LOGGER.info(
                    "Early stopping triggered at epoch=%d (patience=%d).",
                    epoch,
                    patience,
                )
            break
        if total_steps is not None and completed_steps >= int(total_steps):
            break

    final_validation_ran = False
    if (
        not skip_validation
        and force_final_validation
        and total_steps is not None
        and completed_steps >= int(total_steps)
        and int(last_validation_step) != int(completed_steps)
    ):
        final_start = time.perf_counter()
        val_result = _validate_one_epoch_multilabel(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            primary_metric_key=primary_metric,
            task_spec=task_spec,
            aggregation=aggregation,
        )
        last_validation_step = int(completed_steps)
        validation_index += 1
        final_validation_ran = True
        if rank == 0:
            val_loss = float(val_result["val_loss"])
            val_primary = float(val_result["val_primary"])
            frame_summary = dict(val_result["frame_summary"])
            frame_rows = list(val_result["frame_rows"])
            video_summary = dict(val_result["video_summary"])
            video_rows = list(val_result["video_rows"])
            LOGGER.info(
                "Final validation step=%d val_loss=%.6f val_primary=%.6f",
                completed_steps,
                val_loss,
                val_primary,
            )
            write_metrics_csv(
                output_dir=str(metrics_dir),
                run_id=args.run_id,
                dataset="galar2d",
                split="val",
                summary_dict=frame_summary,
                per_class_rows=frame_rows,
            )
            write_metrics_csv(
                output_dir=str(metrics_dir),
                run_id=args.run_id,
                dataset="galar2d",
                split="val_video",
                summary_dict=video_summary,
                per_class_rows=video_rows,
            )
            is_best = val_primary > best_primary
            if is_best:
                best_primary = float(val_primary)
                _save_model_checkpoint(
                    model=model,
                    checkpoint_path=best_ckpt_path,
                    epoch=max_epochs,
                    primary_metric=val_primary,
                    val_loss=val_loss,
                )
                LOGGER.info("New best checkpoint from final validation: val_primary=%.6f", val_primary)
            if math.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                bad_epochs = 0
            _append_training_history_row(
                metrics_dir,
                {
                    "run_id": args.run_id,
                    "epoch": int(max_epochs),
                    "max_epochs": int(max_epochs),
                    "step": int(completed_steps),
                    "validation_type": "final",
                    "validation_index": int(validation_index),
                    "validation_count_target": int(validation_count_target),
                    "train_total_loss": float("nan"),
                    "train_loss_blood": float("nan"),
                    "train_loss_nonblood": float("nan"),
                    "val_loss": float(val_loss),
                    "val_loss_blood": float(val_result.get("val_loss_blood", float("nan"))),
                    "val_loss_nonblood": float(val_result.get("val_loss_nonblood", float("nan"))),
                    "val_primary": float(val_primary),
                    "primary_metric": primary_metric,
                    "lr": _current_lr(optimizer),
                    "is_best": int(is_best),
                    "validation_skipped": 0,
                    "bad_epochs": int(bad_epochs),
                    "checkpoint": str(best_ckpt_path.resolve()) if best_ckpt_path.exists() else "",
                    "best_checkpoint": str(best_ckpt_path.resolve()) if best_ckpt_path.exists() else "",
                    "epoch_elapsed_sec": float(time.perf_counter() - final_start),
                },
            )
            _save_resume_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                checkpoint_path=latest_resume_path,
                epoch=max_epochs,
                completed_steps=completed_steps,
                best_primary=best_primary,
                best_val_loss=best_val_loss,
                bad_epochs=bad_epochs,
            )
    if rank == 0 and force_final_validation and not final_validation_ran:
        LOGGER.info(
            "Final validation not needed: force=%s skip_validation=%s last_validation_step=%s completed_steps=%s",
            force_final_validation,
            skip_validation,
            last_validation_step,
            completed_steps,
        )

    _dist_barrier()

    sampler_summary = train_batch_sampler.summary() if train_batch_sampler is not None else None
    gathered_sampler_summaries = _dist_all_gather_object(sampler_summary)
    if rank == 0 and train_batch_sampler is not None:
        payload = {
            "sampler": sampler_mode,
            "replacement": sampler_mode not in {"shuffled_no_replacement", "shard_local_shuffled_no_replacement"},
            "batch_size": int(batch_size),
            "total_optimizer_steps": int(completed_steps),
            "configured_total_steps": int(total_steps or completed_steps),
            "steps_per_epoch": int(steps_per_epoch or 0),
            "world_size": int(world_size),
            "per_rank": [x for x in gathered_sampler_summaries if isinstance(x, dict)],
        }
        if world_size == 1 and payload["per_rank"]:
            payload.update(payload["per_rank"][0])
        (metrics_dir / "sampler_summary.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    selected_ckpt: Optional[Path] = None
    if rank == 0:
        last_ckpt, best_ckpt = find_checkpoints(work_dir=work_dir, checkpoints_dir=checkpoints_dir)
        if last_ckpt is None and best_ckpt is None:
            raise RuntimeError(
                f"No checkpoint file found under {checkpoints_dir} or {work_dir} after training."
            )
        selected_ckpt = best_ckpt if best_ckpt is not None else last_ckpt
        LOGGER.info(
            "Checkpoint selection: best=%s last=%s selected=%s",
            best_ckpt,
            last_ckpt,
            selected_ckpt,
        )
        write_selected_checkpoint_info(
            out_dir=metrics_dir,
            run_id=args.run_id,
            checkpoint_path=selected_ckpt,
            seed=args.seed,
            task_name=task_name,
        )

    selected_ckpt = _dist_broadcast_object(selected_ckpt, src=0)
    if selected_ckpt is None:
        raise RuntimeError("Failed to select checkpoint in multilabel training.")

    _dist_barrier()
    if rank == 0:
        LOGGER.info("Completed multilabel training for run_id=%s", args.run_id)
    _maybe_destroy_distributed()
    return 0


def main() -> int:
    args = parse_args()
    setup_logging()

    try:
        from mmengine.dist import barrier, broadcast_object_list, is_main_process
        from mmengine.runner import Runner
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: mmengine (and mmpretrain) are required for training."
        ) from exc

    config_path = args.config.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    work_dir = (
        args.work_dir.resolve()
        if args.work_dir is not None
        else (args.outputs_root / args.run_id).resolve()
    )
    checkpoints_dir = work_dir / "checkpoints"
    metrics_dir = work_dir / "metrics"
    runtime_dir = None

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(config_path)
    ensure_mmpretrain_registry_imports()
    apply_cli_overrides(cfg, args)
    apply_global_batch_size(cfg)
    sanitize_test_runtime_cfg(cfg)
    anchor_paths = resolve_anchor_data_paths(cfg, args, required_splits=("train", "val"))
    task_name = str(cfg.get("task_name", "anomaly_binary"))
    task_spec = get_task_spec(task_name)
    validate_task_support(task_spec)
    if anchor_paths is not None:
        LOGGER.info("Using anchor data: root=%s frames_root=%s", anchor_paths.get("root"), anchor_paths.get("frames_root"))
    else:
        runtime_dir = resolve_prepared_runtime_dir(cfg, args)
        LOGGER.info("Using prepared runtime directory: %s", runtime_dir)

    if task_spec["task_type"] == "multilabel" or (
        anchor_paths is not None and task_spec["task_type"] in {"binary", "multiclass"}
    ):
        return run_multilabel_training(
            cfg=cfg,
            args=args,
            task_spec=task_spec,
            task_name=task_name,
            work_dir=work_dir,
            checkpoints_dir=checkpoints_dir,
            metrics_dir=metrics_dir,
            runtime_dir=runtime_dir,
            anchor_paths=anchor_paths,
        )

    if anchor_paths is not None:
        raise NotImplementedError(f"Unsupported anchor task_type={task_spec['task_type']!r}.")

    num_classes = configure_model_for_task(cfg, task_spec=task_spec)
    LOGGER.info("Configured task=%s type=%s num_classes=%d", task_name, task_spec["task_type"], num_classes)

    ann_files = override_prepared_ann_files(
        cfg=cfg,
        runtime_dir=runtime_dir,
        subsets=("train", "val"),
    )
    LOGGER.info("Using prepared annotations: train=%s val=%s", ann_files["train"], ann_files["val"])

    configure_runtime(
        cfg=cfg,
        work_dir=work_dir,
        checkpoints_dir=checkpoints_dir,
        seed=args.seed,
        deterministic=args.deterministic,
    )

    threshold = float(cfg.get("threshold", cfg.get("metrics", {}).get("threshold", 0.5)))
    primary_metric = str(
        cfg.get(
            "metrics",
            {},
        ).get(
            "primary_metric",
            "frame_f1" if task_spec["task_type"] == "binary" else "frame_macro_f1",
        )
    )
    patience = int(
        cfg.get(
            "early_stop_patience",
            cfg.get("train_cfg", {}).get("early_stop_patience", args.early_stop_patience),
        )
    )

    register_monitor_hook(
        cfg=cfg,
        checkpoints_dir=checkpoints_dir,
        task_spec=task_spec,
        threshold=threshold,
        primary_metric_key=primary_metric,
        early_stop_patience=patience,
    )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        cfg.launcher = "pytorch"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        cfg.launcher = "none"

    LOGGER.info("Work directory: %s", work_dir)
    LOGGER.info("Building MMEngine runner")
    runner = Runner.from_cfg(cfg)

    if is_main_process() and bool(cfg.get("compute_complexity", True)):
        LOGGER.info("Computing model complexity")
        complexity = compute_model_complexity(
            model=runner.model,
            input_shape=tuple(int(x) for x in args.input_shape),
        )
        write_model_complexity(metrics_dir, args.run_id, complexity)
        LOGGER.info(
            "Model complexity: params=%s flops=%s",
            complexity["params_str"],
            complexity["flops_str"],
        )
    elif is_main_process():
        LOGGER.info("Model complexity calculation skipped by config.")
    barrier()

    LOGGER.info("Starting training")
    runner.train()
    LOGGER.info("Training complete")
    barrier()

    ckpt_holder: List[Optional[str]] = [None]
    if is_main_process():
        last_ckpt, best_ckpt = find_checkpoints(work_dir=work_dir, checkpoints_dir=checkpoints_dir)
        if last_ckpt is None and best_ckpt is None:
            raise RuntimeError(
                f"No checkpoint file found under {checkpoints_dir} or {work_dir} after training."
            )
        selected_ckpt = best_ckpt if best_ckpt is not None else last_ckpt
        LOGGER.info(
            "Checkpoint selection: best=%s last=%s selected=%s",
            best_ckpt,
            last_ckpt,
            selected_ckpt,
        )
        ckpt_holder[0] = str(selected_ckpt)

    broadcast_object_list(ckpt_holder, src=0)
    if ckpt_holder[0] is None:
        raise RuntimeError("Failed to broadcast selected checkpoint path.")
    selected_ckpt = Path(ckpt_holder[0]).resolve()

    if is_main_process():
        write_selected_checkpoint_info(
            out_dir=metrics_dir,
            run_id=args.run_id,
            checkpoint_path=selected_ckpt,
            seed=args.seed,
            task_name=task_name,
        )
        LOGGER.info("Selected checkpoint: %s", selected_ckpt)

    barrier()
    LOGGER.info("Completed training for run_id=%s", args.run_id)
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
        LOGGER.exception("Fatal error in train_galar_2d")
        raise
