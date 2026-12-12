"""Frame-level multilabel metrics for extensible Galar tasks."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score


def _prepare_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y_true_np = np.asarray(y_true)
    y_prob_np = np.asarray(y_prob)

    if y_true_np.ndim != 2:
        raise ValueError(f"y_true must be (N,K), got {y_true_np.shape}")
    if y_prob_np.ndim != 2:
        raise ValueError(f"y_prob must be (N,K), got {y_prob_np.shape}")
    if y_true_np.shape != y_prob_np.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true_np.shape}, y_prob={y_prob_np.shape}")

    y_true_np = (y_true_np > 0).astype(int)
    y_prob_np = y_prob_np.astype(float)
    return y_true_np, y_prob_np


def _threshold_array(thresholds, num_classes: int) -> np.ndarray:
    if np.isscalar(thresholds):
        return np.full((num_classes,), float(thresholds), dtype=float)

    thr = np.asarray(thresholds, dtype=float).reshape(-1)
    if thr.size != num_classes:
        raise ValueError(f"threshold size mismatch: expected {num_classes}, got {thr.size}")
    return thr


def compute_multilabel_frame_metrics(
    y_true,
    y_prob,
    thresholds=0.5,
    label_names: Optional[List[str]] = None,
) -> Dict:
    """Compute frame-level multilabel summary + per-class metrics."""
    y_true_np, y_prob_np = _prepare_arrays(y_true=y_true, y_prob=y_prob)
    n, k = y_true_np.shape

    thr = _threshold_array(thresholds=thresholds, num_classes=k)
    y_pred = (y_prob_np >= thr.reshape(1, -1)).astype(int)

    macro_f1 = float(f1_score(y_true_np, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true_np, y_pred, average="micro", zero_division=0))

    per_class_auroc = np.full((k,), np.nan, dtype=float)
    per_class_auprc = np.full((k,), np.nan, dtype=float)
    for j in range(k):
        yt = y_true_np[:, j]
        if np.unique(yt).size < 2:
            continue
        if np.unique(yt).size >= 2:
            per_class_auroc[j] = float(roc_auc_score(yt, y_prob_np[:, j]))
        if np.sum(yt > 0) > 0:
            per_class_auprc[j] = float(average_precision_score(yt, y_prob_np[:, j]))

    finite = np.isfinite(per_class_auroc)
    macro_auroc = float(np.nanmean(per_class_auroc[finite])) if np.any(finite) else float("nan")
    finite_auprc = np.isfinite(per_class_auprc)
    macro_auprc = float(np.nanmean(per_class_auprc[finite_auprc])) if np.any(finite_auprc) else float("nan")

    try:
        flat_true = y_true_np.ravel()
        flat_prob = y_prob_np.ravel()
        micro_auroc = float(roc_auc_score(flat_true, flat_prob)) if np.unique(flat_true).size >= 2 else float("nan")
    except ValueError:
        micro_auroc = float("nan")
    try:
        flat_true = y_true_np.ravel()
        flat_prob = y_prob_np.ravel()
        micro_auprc = float(average_precision_score(flat_true, flat_prob)) if np.sum(flat_true > 0) > 0 else float("nan")
    except ValueError:
        micro_auprc = float("nan")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_np,
        y_pred,
        average=None,
        zero_division=0,
    )

    if label_names is None:
        label_names = [f"label_{i}" for i in range(k)]
    if len(label_names) != k:
        raise ValueError(f"label_names length mismatch: expected {k}, got {len(label_names)}")

    per_class_rows: List[dict] = []
    for i, name in enumerate(label_names):
        per_class_rows.append(
            {
                "class_name": str(name),
                "support_frames": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "auroc": float(per_class_auroc[i]),
                "auprc": float(per_class_auprc[i]),
                "threshold": float(thr[i]),
            }
        )

    return {
        "frame_macro_f1": macro_f1,
        "frame_micro_f1": micro_f1,
        "frame_macro_auroc": macro_auroc,
        "frame_micro_auroc": micro_auroc,
        "frame_macro_auprc": macro_auprc,
        "frame_micro_auprc": micro_auprc,
        "num_samples": int(n),
        "num_labels": int(k),
        "per_class": per_class_rows,
    }


def tune_per_class_thresholds(y_true, y_prob, metric="f1") -> np.ndarray:
    """Tune one threshold per class on frame-level multilabel predictions."""
    y_true_np, y_prob_np = _prepare_arrays(y_true=y_true, y_prob=y_prob)
    _, k = y_true_np.shape

    metric_name = str(metric).strip().lower()
    if metric_name != "f1":
        raise ValueError("Only metric='f1' is currently supported.")

    candidates = np.linspace(0.05, 0.95, 19)
    best = np.full((k,), 0.5, dtype=float)

    for j in range(k):
        yj = y_true_np[:, j]
        pj = y_prob_np[:, j]
        best_score = -np.inf
        best_thr = 0.5
        for thr in candidates:
            pred = (pj >= float(thr)).astype(int)
            score = float(f1_score(yj, pred, zero_division=0))
            if score > best_score:
                best_score = score
                best_thr = float(thr)
        best[j] = best_thr

    return best
