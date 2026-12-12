"""Video-level aggregation and metrics for Galar tasks."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict

import numpy as np

from vcebench.metrics.galar_binary_metrics import compute_binary_frame_metrics
from vcebench.metrics.galar_multilabel_metrics import compute_multilabel_frame_metrics


def _parse_topk(mode: str, default_k: int = 5) -> int:
    if ":" not in mode:
        return int(default_k)
    _, raw = mode.split(":", 1)
    try:
        return max(1, int(raw))
    except ValueError:
        return int(default_k)


def aggregate_probs_by_video(probs, study_ids, mode="mean") -> Dict[str, np.ndarray]:
    """Aggregate frame/anchor probabilities to study-level probabilities."""
    probs_np = np.asarray(probs)
    study_arr = np.asarray(study_ids)

    if probs_np.ndim == 1:
        probs_np = probs_np.reshape(-1, 1)
    if probs_np.ndim != 2:
        raise ValueError(f"probs must be (N,K) or (N,), got {probs_np.shape}")
    if study_arr.shape[0] != probs_np.shape[0]:
        raise ValueError(
            f"Length mismatch: study_ids={study_arr.shape[0]} probs={probs_np.shape[0]}"
        )

    grouped: Dict[str, list[np.ndarray]] = defaultdict(list)
    for sid, score in zip(study_arr.tolist(), probs_np):
        grouped[str(sid)].append(np.asarray(score, dtype=float))

    agg: Dict[str, np.ndarray] = {}
    mode_key = str(mode).strip().lower()
    topk = _parse_topk(mode_key)

    for sid, rows in grouped.items():
        mat = np.vstack(rows)
        if mode_key == "mean":
            out = np.mean(mat, axis=0)
        elif mode_key == "max":
            out = np.max(mat, axis=0)
        elif mode_key.startswith("topk_mean"):
            k = min(topk, mat.shape[0])
            topk_rows = np.sort(mat, axis=0)[-k:]
            out = np.mean(topk_rows, axis=0)
        else:
            raise ValueError("mode must be one of: mean, max, topk_mean[:k]")

        agg[sid] = out.astype(float)

    return agg


def compute_video_binary_metrics(y_true_video, y_prob_video, threshold=0.5) -> Dict:
    """Compute video-level binary metrics."""
    summary = compute_binary_frame_metrics(y_true=y_true_video, y_prob=y_prob_video, threshold=threshold)

    mapped = {}
    for key, value in summary.items():
        if key.startswith("frame_"):
            mapped[key.replace("frame_", "video_")] = value
        else:
            mapped[f"video_{key}"] = value
    return mapped


def compute_video_multilabel_metrics(y_true_video, y_prob_video, thresholds=0.5) -> Dict:
    """Compute video-level multilabel metrics."""
    summary = compute_multilabel_frame_metrics(
        y_true=y_true_video,
        y_prob=y_prob_video,
        thresholds=thresholds,
    )

    mapped = {}
    for key, value in summary.items():
        if key == "per_class":
            mapped["video_per_class"] = value
            continue
        if key.startswith("frame_"):
            mapped[key.replace("frame_", "video_")] = value
        else:
            mapped[f"video_{key}"] = value
    return mapped
