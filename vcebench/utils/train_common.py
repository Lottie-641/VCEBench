"""Shared training helpers for 2D/3D benchmark scripts."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


def get_env_rank() -> int:
    """Read process rank from environment before distributed init."""
    for key in ("RANK", "LOCAL_RANK"):
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return 0


def setup_rank_aware_logging(logger_name: str) -> None:
    """Configure logging so only rank0 emits INFO and workers emit ERROR."""
    level = logging.INFO if get_env_rank() == 0 else logging.ERROR
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

    logging.basicConfig(level=level, format=fmt, force=True)
    logging.getLogger().setLevel(level)
    logging.getLogger("mmengine").setLevel(level)
    logging.getLogger(logger_name).setLevel(level)


def get_dataset_cfg(dataloader_cfg: Dict[str, Any]) -> Dict[str, Any]:
    dataset_cfg = dataloader_cfg.get("dataset")
    if dataset_cfg is None:
        raise KeyError("Dataloader config is missing 'dataset'.")

    while isinstance(dataset_cfg, dict) and "dataset" in dataset_cfg:
        dataset_cfg = dataset_cfg["dataset"]

    if not isinstance(dataset_cfg, dict):
        raise TypeError("Resolved dataset config must be a dict.")
    return dataset_cfg


def read_last_checkpoint_pointer(pointer_path: Path) -> Optional[Path]:
    if not pointer_path.exists():
        return None

    raw = pointer_path.read_text(encoding="utf-8").strip()
    if not raw:
        return None

    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = (pointer_path.parent / candidate).resolve()

    if candidate.exists():
        return candidate
    return None


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return float("-inf")


def find_checkpoints(
    work_dir: Path,
    checkpoints_dir: Path,
    *,
    best_name: str = "best_macro_f1.pth",
) -> Tuple[Optional[Path], Optional[Path]]:
    best_ckpt = checkpoints_dir / str(best_name)
    if not best_ckpt.exists():
        best_ckpt = None

    last_ckpt = None
    for pointer in (checkpoints_dir / "last_checkpoint", work_dir / "last_checkpoint"):
        last_ckpt = read_last_checkpoint_pointer(pointer)
        if last_ckpt is not None:
            break

    all_pths = list(checkpoints_dir.rglob("*.pth")) + list(work_dir.rglob("*.pth"))
    all_pths = sorted(set(p.resolve() for p in all_pths if p.exists()), key=_safe_mtime)
    if last_ckpt is None and all_pths:
        last_ckpt = all_pths[-1]

    return last_ckpt, best_ckpt


def unwrap_model(model: Any) -> Any:
    try:
        from mmengine.model import is_model_wrapper
    except Exception:
        is_model_wrapper = None

    if is_model_wrapper is not None and is_model_wrapper(model):
        return model.module
    if hasattr(model, "module"):
        return model.module
    return model


def as_numpy_1d(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.reshape(-1)
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().reshape(-1)
    if isinstance(x, (list, tuple)):
        return np.asarray(x).reshape(-1)
    return np.asarray([x]).reshape(-1)


def normalize_prob_vector(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=float).reshape(-1)
    if score.size == 0:
        raise ValueError("Empty score vector.")

    if np.all(score >= 0.0) and np.all(score <= 1.0):
        prob_sum = float(score.sum())
        if np.isfinite(prob_sum) and prob_sum > 0 and abs(prob_sum - 1.0) < 1e-3:
            return score

    score = score - np.max(score)
    exps = np.exp(score)
    denom = float(exps.sum())
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("Failed to normalize prediction scores into probabilities.")
    return exps / denom


def sample_get(sample: Any, key: str) -> Any:
    if sample is None:
        return None

    if hasattr(sample, key):
        return getattr(sample, key)

    getter = getattr(sample, "get", None)
    if callable(getter):
        try:
            return getter(key)
        except Exception:
            return None

    to_dict = getattr(sample, "to_dict", None)
    if callable(to_dict):
        maybe_dict = to_dict()
        if isinstance(maybe_dict, dict):
            return maybe_dict.get(key)

    return None


def scalar_to_int(value: Any) -> Optional[int]:
    if value is None:
        return None

    if isinstance(value, (int, np.integer)):
        return int(value)

    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        return int(value.reshape(-1)[0].item())

    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        return int(value.reshape(-1)[0])

    if isinstance(value, (list, tuple)) and value:
        return scalar_to_int(value[0])

    for attr in ("label", "item", "value"):
        if hasattr(value, attr):
            maybe = getattr(value, attr)
            if callable(maybe):
                try:
                    maybe = maybe()
                except TypeError:
                    pass
            converted = scalar_to_int(maybe)
            if converted is not None:
                return converted

    return None


def extract_pred_score_and_label(pred: Any) -> Tuple[np.ndarray, int]:
    pred_score = sample_get(pred, "pred_score")
    if pred_score is None:
        pred_score = sample_get(pred, "score")

    gt_label = sample_get(pred, "gt_label")
    if gt_label is None:
        gt_label = sample_get(pred, "label")

    if pred_score is None:
        raise ValueError("Prediction object does not contain pred_score/score.")
    if gt_label is None:
        raise ValueError("Prediction object does not contain gt_label/label.")

    pred_prob = normalize_prob_vector(as_numpy_1d(pred_score))
    gt = scalar_to_int(gt_label)
    if gt is None:
        raise ValueError("Prediction gt_label could not be converted to int.")
    return pred_prob, int(gt)


def _compute_model_complexity(model: Any, input_shape: Tuple[int, ...], *, add_batch_dim: bool) -> dict:
    from mmengine.analysis import get_model_complexity_info

    if add_batch_dim:
        if len(input_shape) == 4:
            analysis_input_shape = (1, *tuple(int(x) for x in input_shape))
        elif len(input_shape) == 5:
            analysis_input_shape = tuple(int(x) for x in input_shape)
        else:
            raise ValueError(
                f"input_shape must be 4D (C,T,H,W) or 5D (N,C,T,H,W), got {input_shape}"
            )
    else:
        analysis_input_shape = tuple(int(x) for x in input_shape)

    raw_model = unwrap_model(model)
    raw_model.eval()

    results = get_model_complexity_info(
        raw_model,
        input_shape=analysis_input_shape,
        show_table=False,
        show_arch=False,
    )

    return {
        "input_shape": list(input_shape),
        "flops": int(results["flops"]),
        "flops_str": str(results["flops_str"]),
        "params": int(results["params"]),
        "params_str": str(results["params_str"]),
        "complexity_status": "full",
        "flops_error": "",
    }


def _format_large_count(value: int) -> str:
    value = int(value)
    if abs(value) >= 1_000_000_000_000:
        return f"{value / 1_000_000_000_000:.3f} T"
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.3f} G"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.3f} M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.3f} K"
    return str(value)


def _linear_out_features(module: Any) -> Optional[int]:
    value = getattr(module, "out_features", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _estimate_video_vit_complexity(
    model: Any,
    input_shape: Tuple[int, ...],
    *,
    flops_error: str,
) -> Optional[dict]:
    raw_model = unwrap_model(model)
    backbone = getattr(raw_model, "backbone", None)
    patch_embed = getattr(backbone, "patch_embed", None)
    blocks = getattr(backbone, "blocks", None)
    if backbone is None or patch_embed is None or blocks is None:
        return None

    grid_size = getattr(backbone, "grid_size", None) or getattr(patch_embed, "grid_size", None)
    if grid_size is None or len(grid_size) != 3:
        return None
    try:
        num_tokens = int(grid_size[0]) * int(grid_size[1]) * int(grid_size[2])
        embed_dims = int(getattr(backbone, "embed_dims"))
        depth = int(len(blocks))
    except (TypeError, ValueError):
        return None
    if num_tokens <= 0 or embed_dims <= 0 or depth <= 0:
        return None

    hidden_dims = []
    for block in blocks:
        mlp = getattr(block, "mlp", None)
        hidden = _linear_out_features(getattr(mlp, "fc1", None))
        if hidden is None:
            hidden = _linear_out_features(getattr(mlp, "linear1", None))
        if hidden is None:
            hidden = int(round(float(embed_dims) * 4.0))
        hidden_dims.append(int(hidden))

    patch_flops = 0
    proj = getattr(patch_embed, "proj", None)
    weight = getattr(proj, "weight", None)
    if weight is not None and hasattr(weight, "shape"):
        kernel_mul = int(np.prod(tuple(int(x) for x in weight.shape[1:])))
        patch_flops = int(num_tokens * embed_dims * kernel_mul)

    block_flops = 0
    for hidden in hidden_dims:
        qkv_proj = 4 * num_tokens * embed_dims * embed_dims
        attention = 2 * num_tokens * num_tokens * embed_dims
        mlp = 2 * num_tokens * embed_dims * int(hidden)
        block_flops += int(qkv_proj + attention + mlp)

    head_flops = 0
    cls_head = getattr(raw_model, "cls_head", None)
    num_classes = getattr(cls_head, "num_classes", None)
    if num_classes is not None:
        try:
            head_flops = int(embed_dims * int(num_classes))
        except (TypeError, ValueError):
            head_flops = 0

    flops = int(patch_flops + block_flops + head_flops)
    if flops <= 0:
        return None
    params = int(sum(param.numel() for param in raw_model.parameters()))
    return {
        "input_shape": list(tuple(int(x) for x in input_shape)),
        "flops": flops,
        "flops_str": _format_large_count(flops),
        "params": params,
        "params_str": _format_large_count(params),
        "complexity_status": "estimated",
        "flops_error": str(flops_error)[:1000],
    }


def compute_parameter_only_complexity(
    model: Any,
    input_shape: Tuple[int, ...],
    *,
    flops_error: str = "",
) -> dict:
    raw_model = unwrap_model(model)
    params = int(sum(param.numel() for param in raw_model.parameters()))
    return {
        "input_shape": list(tuple(int(x) for x in input_shape)),
        "flops": None,
        "flops_str": "unavailable",
        "params": params,
        "params_str": _format_large_count(params),
        "complexity_status": "params_only",
        "flops_error": str(flops_error)[:1000],
    }


def compute_model_complexity_2d(
    model: Any,
    input_shape: Tuple[int, int, int] = (3, 224, 224),
) -> dict:
    return _compute_model_complexity(model=model, input_shape=tuple(input_shape), add_batch_dim=False)


def compute_model_complexity_3d(
    model: Any,
    input_shape: Tuple[int, ...] = (3, 4, 224, 224),
    *,
    add_batch_dim: bool = True,
) -> dict:
    # MMAction 3D recognizers need an explicit N,C,T,H,W tensor during FLOPs
    # tracing. Some local 2D+temporal modules are already wrapped correctly by
    # mmengine when given C,T,H,W, so callers can disable the explicit batch dim.
    return _compute_model_complexity(
        model=model,
        input_shape=tuple(input_shape),
        add_batch_dim=bool(add_batch_dim),
    )


def compute_model_complexity_3d_or_params(
    model: Any,
    input_shape: Tuple[int, ...] = (3, 4, 224, 224),
    *,
    add_batch_dim: bool = True,
) -> dict:
    try:
        return compute_model_complexity_3d(
            model=model,
            input_shape=tuple(input_shape),
            add_batch_dim=bool(add_batch_dim),
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        estimated = _estimate_video_vit_complexity(
            model=model,
            input_shape=tuple(input_shape),
            flops_error=error,
        )
        if estimated is not None:
            return estimated
        return compute_parameter_only_complexity(
            model=model,
            input_shape=tuple(input_shape),
            flops_error=error,
        )


def write_model_complexity(out_dir: Path, run_id: str, complexity: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "model_complexity.json"
    csv_path = out_dir / "model_complexity.csv"

    payload = {
        "run_id": run_id,
        **complexity,
    }
    payload.setdefault("complexity_status", "full")
    payload.setdefault("flops_error", "")

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "input_shape",
                "params",
                "params_str",
                "flops",
                "flops_str",
                "complexity_status",
                "flops_error",
            ],
        )
        writer.writeheader()
        writer.writerow(payload)


def set_stop_flag(runner: Any) -> None:
    if hasattr(runner, "train_loop") and hasattr(runner.train_loop, "stop_training"):
        runner.train_loop.stop_training = True
    if hasattr(runner, "should_stop"):
        runner.should_stop = True
    if hasattr(runner, "_stop_training"):
        runner._stop_training = True
