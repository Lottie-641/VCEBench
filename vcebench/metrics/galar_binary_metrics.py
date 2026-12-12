"""Binary metrics for Galar anomaly task."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)


def _to_binary_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y_true_np = np.asarray(y_true).reshape(-1)
    y_prob_np = np.asarray(y_prob).reshape(-1)

    if y_true_np.shape[0] != y_prob_np.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true={y_true_np.shape[0]} y_prob={y_prob_np.shape[0]}"
        )
    if y_true_np.size == 0:
        raise ValueError("Empty inputs are not allowed")

    y_true_np = (y_true_np > 0).astype(int)
    y_prob_np = y_prob_np.astype(float)
    return y_true_np, y_prob_np


def _safe_binary_balanced_accuracy(y_true_np: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true_np, y_pred, labels=[0, 1]).ravel()
    recalls = []
    if (tp + fn) > 0:
        recalls.append(float(tp / (tp + fn)))
    if (tn + fp) > 0:
        recalls.append(float(tn / (tn + fp)))
    return float(np.mean(recalls)) if recalls else float("nan")


def _safe_binary_auroc(y_true_np: np.ndarray, y_prob_np: np.ndarray) -> float:
    if np.unique(y_true_np).size < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true_np, y_prob_np))
    except ValueError:
        return float("nan")


def _safe_binary_auprc(y_true_np: np.ndarray, y_prob_np: np.ndarray) -> float:
    if np.sum(y_true_np > 0) == 0:
        return float("nan")
    try:
        return float(average_precision_score(y_true_np, y_prob_np))
    except ValueError:
        return float("nan")


def compute_binary_frame_metrics(y_true, y_prob, threshold=0.5) -> Dict:
    """Compute frame-level binary metrics for anomaly detection."""
    y_true_np, y_prob_np = _to_binary_arrays(y_true=y_true, y_prob=y_prob)
    thr = float(threshold)
    y_pred = (y_prob_np >= thr).astype(int)

    # Confusion matrix as [[tn, fp], [fn, tp]].
    tn, fp, fn, tp = confusion_matrix(y_true_np, y_pred, labels=[0, 1]).ravel()

    precision = float(precision_score(y_true_np, y_pred, zero_division=0))
    recall = float(recall_score(y_true_np, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_np, y_pred, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    bal_acc = _safe_binary_balanced_accuracy(y_true_np, y_pred)
    acc = float(accuracy_score(y_true_np, y_pred))
    mcc = float(matthews_corrcoef(y_true_np, y_pred))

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

    auroc = _safe_binary_auroc(y_true_np, y_prob_np)
    auprc = _safe_binary_auprc(y_true_np, y_prob_np)

    return {
        "frame_auroc": auroc,
        "frame_auprc": auprc,
        "frame_f1": f1,
        "frame_precision": precision,
        "frame_recall": recall,
        "frame_specificity": specificity,
        "frame_balanced_acc": bal_acc,
        "frame_accuracy": acc,
        "frame_macro_precision": float(macro_precision),
        "frame_macro_recall": float(macro_recall),
        "frame_macro_f1": float(macro_f1),
        "frame_macro_auroc": auroc,
        "frame_micro_precision": float(micro_precision),
        "frame_micro_recall": float(micro_recall),
        "frame_micro_f1": float(micro_f1),
        "frame_micro_auroc": auroc,
        "frame_mcc": mcc,
        "threshold": thr,
        "num_samples": int(y_true_np.size),
        "num_positive": int(y_true_np.sum()),
        "num_negative": int((y_true_np == 0).sum()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def find_best_binary_threshold(y_true, y_prob, metric="f1") -> float:
    """Find scalar threshold that maximizes a binary metric on y_true/y_prob."""
    y_true_np, y_prob_np = _to_binary_arrays(y_true=y_true, y_prob=y_prob)

    metric_name = str(metric).strip().lower()
    if metric_name not in {"f1", "balanced_accuracy", "accuracy"}:
        raise ValueError("metric must be one of: f1, balanced_accuracy, accuracy")

    candidate_thresholds = np.linspace(0.01, 0.99, 99)
    # Include unique score values to reduce quantization bias.
    candidate_thresholds = np.unique(np.concatenate([candidate_thresholds, y_prob_np]))

    best_thr = 0.5
    best_score = -np.inf

    for thr in candidate_thresholds:
        y_pred = (y_prob_np >= float(thr)).astype(int)
        if metric_name == "f1":
            score = float(f1_score(y_true_np, y_pred, zero_division=0))
        elif metric_name == "balanced_accuracy":
            score = _safe_binary_balanced_accuracy(y_true_np, y_pred)
        else:
            score = float(accuracy_score(y_true_np, y_pred))

        if score > best_score:
            best_score = score
            best_thr = float(thr)

    return float(best_thr)
