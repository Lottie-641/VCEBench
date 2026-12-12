"""Evaluation utilities for the Galar pathology_coarse_mvp task."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

LOGGER = logging.getLogger(__name__)

SOURCE_LABELS = ["blood", "active_bleeding", "angiectasia", "erosion", "erythema", "polyp", "ulcer"]
TASKS = {
    "blood_related": ("y_blood_related", "p_blood_related"),
    "nonblood": ("y_nonblood", "p_nonblood"),
    "abnormal_any": ("y_abnormal_any", "p_abnormal_any"),
}
POLICIES = ["threshold_max_f1", "threshold_max_balanced_accuracy", "threshold_spec95"]
GENERIC_TARGET_COLUMNS = ["y_blood_related", "y_nonblood"]
GENERIC_PROB_COLUMNS = ["p_blood_related", "p_nonblood"]
SUMMARY_METADATA_COLUMNS = [
    "run_id",
    "dataset",
    "model_name",
    "input_type",
    "pretraining",
    "sampler",
    "loss",
    "batch_size",
    "total_steps",
    "clip_length",
    "clip_stride",
    "task_name",
    "split",
]
SUMMARY_FRAME_COLUMNS = [
    "frame_balanced_acc",
    "frame_macro_precision",
    "frame_macro_recall",
    "frame_macro_f1",
    "frame_macro_auroc",
    "frame_macro_auprc",
    "frame_micro_precision",
    "frame_micro_recall",
    "frame_micro_f1",
    "frame_micro_auroc",
    "frame_micro_auprc",
    "frame_mcc",
    "num_samples",
    "num_labels",
]
SUMMARY_VIDEO_COLUMNS = [
    "video_balanced_acc",
    "video_macro_precision",
    "video_macro_recall",
    "video_macro_f1",
    "video_macro_auroc",
    "video_macro_auprc",
    "video_micro_precision",
    "video_micro_recall",
    "video_micro_f1",
    "video_micro_auroc",
    "video_micro_auprc",
    "video_mcc",
    "video_num_samples",
    "video_num_labels",
]
SUMMARY_TASK_SUFFIXES = [
    "AUPRC",
    "AUROC",
    "F1",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "NPV",
    "MCC",
    "sens_at_val95spec_threshold",
    "specificity_at_val95spec_threshold",
    "val_specificity_at_val95spec_threshold",
    "test_specificity_at_val95spec_threshold",
    "event_recall",
    "event_precision",
    "FP_events_per_video",
]
SUMMARY_COLUMNS = [
    *SUMMARY_METADATA_COLUMNS,
    *SUMMARY_FRAME_COLUMNS,
    *SUMMARY_VIDEO_COLUMNS,
    *[f"{task}_{suffix}" for task in TASKS for suffix in SUMMARY_TASK_SUFFIXES],
]


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _safe_ranking_metric(fn, y_true: np.ndarray, y_score: np.ndarray, *, name: str, task: str) -> float:
    if np.unique(y_true).size < 2:
        LOGGER.warning("%s is undefined for task=%s because only one class is present.", name, task)
        return float("nan")
    try:
        return float(fn(y_true, y_score))
    except ValueError as exc:
        LOGGER.warning("%s is undefined for task=%s: %s", name, task, exc)
        return float("nan")


def _nanmean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    return float(np.nanmean(values[finite])) if np.any(finite) else float("nan")


def _two_label_summary(
    *,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    prefix: str,
    sample_key: str,
    label_key: str,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_true_np = (np.asarray(y_true, dtype=float) > 0).astype(int)
    y_prob_np = np.asarray(y_prob, dtype=float)
    if y_true_np.ndim != 2 or y_prob_np.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got y_true={y_true_np.shape} y_prob={y_prob_np.shape}")
    if y_true_np.shape != y_prob_np.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true_np.shape} y_prob={y_prob_np.shape}")

    n_samples, n_labels = y_true_np.shape
    y_pred = (y_prob_np >= float(threshold)).astype(int)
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
    _, per_label_recall, _, _ = precision_recall_fscore_support(
        y_true_np,
        y_pred,
        average=None,
        zero_division=0,
    )

    per_label_specificity = np.full((n_labels,), np.nan, dtype=float)
    per_label_auroc = np.full((n_labels,), np.nan, dtype=float)
    per_label_auprc = np.full((n_labels,), np.nan, dtype=float)
    for idx in range(n_labels):
        yt = y_true_np[:, idx]
        yp = y_pred[:, idx]
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        per_label_specificity[idx] = tn / (tn + fp) if (tn + fp) else float("nan")
        if np.unique(yt).size >= 2:
            per_label_auroc[idx] = _safe_ranking_metric(
                roc_auc_score,
                yt,
                y_prob_np[:, idx],
                name=f"{prefix}_auroc",
                task=GENERIC_TARGET_COLUMNS[idx] if idx < len(GENERIC_TARGET_COLUMNS) else str(idx),
            )
            per_label_auprc[idx] = _safe_ranking_metric(
                average_precision_score,
                yt,
                y_prob_np[:, idx],
                name=f"{prefix}_auprc",
                task=GENERIC_TARGET_COLUMNS[idx] if idx < len(GENERIC_TARGET_COLUMNS) else str(idx),
            )

    per_label_balanced = np.nanmean(np.vstack([per_label_recall, per_label_specificity]), axis=0)
    try:
        micro_auroc = float(roc_auc_score(y_true_np.ravel(), y_prob_np.ravel()))
    except ValueError:
        micro_auroc = float("nan")
    try:
        micro_auprc = float(average_precision_score(y_true_np.ravel(), y_prob_np.ravel()))
    except ValueError:
        micro_auprc = float("nan")
    try:
        mcc = float(matthews_corrcoef(y_true_np.ravel(), y_pred.ravel()))
    except ValueError:
        mcc = float("nan")

    return {
        f"{prefix}_balanced_acc": _nanmean(per_label_balanced),
        f"{prefix}_macro_precision": float(macro_precision),
        f"{prefix}_macro_recall": float(macro_recall),
        f"{prefix}_macro_f1": float(macro_f1),
        f"{prefix}_macro_auroc": _nanmean(per_label_auroc),
        f"{prefix}_macro_auprc": _nanmean(per_label_auprc),
        f"{prefix}_micro_precision": float(micro_precision),
        f"{prefix}_micro_recall": float(micro_recall),
        f"{prefix}_micro_f1": float(micro_f1),
        f"{prefix}_micro_auroc": micro_auroc,
        f"{prefix}_micro_auprc": micro_auprc,
        f"{prefix}_mcc": mcc,
        sample_key: int(n_samples),
        label_key: int(n_labels),
    }


def _generic_frame_video_summary(df: pd.DataFrame, *, threshold: float = 0.5) -> Dict[str, Any]:
    if df.empty:
        return {}

    y_true = df[GENERIC_TARGET_COLUMNS].to_numpy(dtype=float)
    y_prob = df[GENERIC_PROB_COLUMNS].to_numpy(dtype=float)
    summary = _two_label_summary(
        y_true=y_true,
        y_prob=y_prob,
        prefix="frame",
        sample_key="num_samples",
        label_key="num_labels",
        threshold=threshold,
    )

    y_true_video: List[np.ndarray] = []
    y_prob_video: List[np.ndarray] = []
    for _, group in df.groupby("video_id", sort=True):
        y_true_video.append(np.max(group[GENERIC_TARGET_COLUMNS].to_numpy(dtype=float), axis=0))
        y_prob_video.append(np.mean(group[GENERIC_PROB_COLUMNS].to_numpy(dtype=float), axis=0))

    if y_true_video and y_prob_video:
        summary.update(
            _two_label_summary(
                y_true=np.vstack(y_true_video),
                y_prob=np.vstack(y_prob_video),
                prefix="video",
                sample_key="video_num_samples",
                label_key="video_num_labels",
                threshold=threshold,
            )
        )
    return summary


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = (np.asarray(y_true).reshape(-1) > 0).astype(int)
    y_pred = (np.asarray(y_pred).reshape(-1) > 0).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def _threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = (np.asarray(y_true).reshape(-1) > 0).astype(int)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    y_pred = (y_prob >= float(threshold)).astype(int)
    c = _confusion_counts(y_true, y_pred)
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]

    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    balanced = float(np.nanmean([sensitivity, specificity]))
    f1 = (2 * precision * sensitivity / (precision + sensitivity)) if np.isfinite(precision) and np.isfinite(sensitivity) and (precision + sensitivity) else float("nan")
    try:
        mcc = float(matthews_corrcoef(y_true, y_pred))
    except ValueError:
        mcc = float("nan")

    return {
        "threshold": float(threshold),
        **c,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced),
        "sensitivity": float(sensitivity),
        "recall": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "PPV": float(precision),
        "NPV": float(npv),
        "F1": float(f1),
        "MCC": float(mcc),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else float("nan"),
    }


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if scores.size == 0:
        raise ValueError("Cannot select threshold from empty score array.")
    eps = 1e-12
    return np.unique(np.concatenate([[float(np.min(scores) - eps)], scores, [float(np.max(scores) + eps)]]))


def _select_thresholds_one_task(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Dict[str, float]]:
    y_true = (np.asarray(y_true).reshape(-1) > 0).astype(int)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    if y_true.size != y_prob.size:
        raise ValueError(f"y_true/y_prob size mismatch: {y_true.size} vs {y_prob.size}")
    if y_prob.size == 0:
        raise ValueError("Cannot select threshold from empty score array.")

    order = np.argsort(-y_prob, kind="mergesort")
    sorted_scores = y_prob[order]
    sorted_true = y_true[order]
    unique_scores, start_idx, counts = np.unique(
        sorted_scores,
        return_index=True,
        return_counts=True,
    )
    descending = np.argsort(-unique_scores, kind="mergesort")
    unique_scores = unique_scores[descending]
    start_idx = start_idx[descending]
    counts = counts[descending]
    end_idx = start_idx + counts - 1

    cum_tp_by_row = np.cumsum(sorted_true)
    tp = cum_tp_by_row[end_idx].astype(float)
    pred_pos = (end_idx + 1).astype(float)
    total_pos = float(np.sum(y_true > 0))
    total = float(y_true.size)
    total_neg = total - total_pos

    # Match the previous candidate set: max+eps predicts none, unique scores
    # predict score >= threshold, and min-eps predicts everything.
    eps = 1e-12
    thresholds = np.concatenate(
        [
            np.asarray([float(np.max(y_prob) + eps)], dtype=float),
            unique_scores.astype(float),
            np.asarray([float(np.min(y_prob) - eps)], dtype=float),
        ]
    )
    tp = np.concatenate([np.asarray([0.0]), tp, np.asarray([total_pos])])
    pred_pos = np.concatenate([np.asarray([0.0]), pred_pos, np.asarray([total])])
    fp = pred_pos - tp
    fn = total_pos - tp
    tn = total_neg - fp

    with np.errstate(divide="ignore", invalid="ignore"):
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        precision = tp / (tp + fp)
        npv = tn / (tn + fn)
        accuracy = (tp + tn) / np.maximum(tp + tn + fp + fn, 1.0)
        balanced = np.nanmean(np.vstack([sensitivity, specificity]), axis=0)
        f1 = (2.0 * precision * sensitivity) / (precision + sensitivity)
        fpr = fp / (fp + tn)
        fnr = fn / (fn + tp)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = ((tp * tn) - (fp * fn)) / denom

    f1[~np.isfinite(f1)] = np.nan
    mcc[~np.isfinite(mcc)] = np.nan

    def row_at(index: int) -> Dict[str, float]:
        return {
            "threshold": float(thresholds[index]),
            "TP": int(tp[index]),
            "FP": int(fp[index]),
            "TN": int(tn[index]),
            "FN": int(fn[index]),
            "accuracy": float(accuracy[index]),
            "balanced_accuracy": float(balanced[index]),
            "sensitivity": float(sensitivity[index]),
            "recall": float(sensitivity[index]),
            "specificity": float(specificity[index]),
            "precision": float(precision[index]),
            "PPV": float(precision[index]),
            "NPV": float(npv[index]),
            "F1": float(f1[index]),
            "MCC": float(mcc[index]),
            "false_positive_rate": float(fpr[index]),
            "false_negative_rate": float(fnr[index]),
        }

    def finite(v: float) -> float:
        return float(v) if np.isfinite(v) else float("-inf")

    keys_f1 = np.lexsort(
        (
            -thresholds,
            np.asarray([finite(x) for x in specificity], dtype=float),
            np.asarray([finite(x) for x in sensitivity], dtype=float),
            np.asarray([finite(x) for x in f1], dtype=float),
        )
    )
    best_f1 = row_at(int(keys_f1[-1]))

    keys_bal = np.lexsort(
        (
            -thresholds,
            np.asarray([finite(x) for x in specificity], dtype=float),
            np.asarray([finite(x) for x in sensitivity], dtype=float),
            np.asarray([finite(x) for x in balanced], dtype=float),
        )
    )
    best_bal = row_at(int(keys_bal[-1]))

    spec_mask = np.isfinite(specificity) & (specificity >= 0.95)
    if bool(np.any(spec_mask)):
        spec_indices = np.flatnonzero(spec_mask)
        keys_spec = np.lexsort(
            (
                -thresholds[spec_indices],
                np.asarray([finite(x) for x in precision[spec_indices]], dtype=float),
                np.asarray([finite(x) for x in specificity[spec_indices]], dtype=float),
                np.asarray([finite(x) for x in sensitivity[spec_indices]], dtype=float),
            )
        )
        best_spec = row_at(int(spec_indices[int(keys_spec[-1])]))
    else:
        LOGGER.warning("No validation threshold reached specificity >= 0.95; using maximum-specificity fallback.")
        keys_spec = np.lexsort(
            (
                -thresholds,
                np.asarray([finite(x) for x in sensitivity], dtype=float),
                np.asarray([finite(x) for x in specificity], dtype=float),
            )
        )
        best_spec = row_at(int(keys_spec[-1]))

    return {
        "threshold_max_f1": best_f1,
        "threshold_max_balanced_accuracy": best_bal,
        "threshold_spec95": best_spec,
    }


def select_validation_thresholds(val_df: pd.DataFrame) -> Dict[str, Any]:
    thresholds: Dict[str, Any] = {}
    for task, (label_col, prob_col) in TASKS.items():
        thresholds[task] = _select_thresholds_one_task(
            y_true=val_df[label_col].to_numpy(dtype=int),
            y_prob=val_df[prob_col].to_numpy(dtype=float),
        )
    return thresholds


def compute_ranking_metrics(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    n_videos = int(df["video_id"].astype(str).nunique())
    for task, (label_col, prob_col) in TASKS.items():
        y = df[label_col].to_numpy(dtype=int)
        p = df[prob_col].to_numpy(dtype=float)
        video_y = df.groupby(df["video_id"].astype(str))[label_col].max().to_numpy(dtype=int)
        prevalence = float(np.mean(y > 0)) if y.size else float("nan")
        out[task] = {
            "n_anchors": int(len(df)),
            "n_positive_frames": int(np.sum(y > 0)),
            "n_negative_frames": int(np.sum(y <= 0)),
            "positive_frame_prevalence": prevalence,
            "n_videos": n_videos,
            "n_positive_videos": int(np.sum(video_y > 0)),
            "n_negative_videos": int(np.sum(video_y <= 0)),
            "AUROC": _safe_ranking_metric(roc_auc_score, y, p, name="AUROC", task=task),
            "AUPRC": _safe_ranking_metric(average_precision_score, y, p, name="AUPRC", task=task),
            "AUPRC_baseline": prevalence,
        }
    return out


def compute_thresholded_metrics(df: pd.DataFrame, thresholds: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for task, (label_col, prob_col) in TASKS.items():
        out[task] = {}
        for policy in POLICIES:
            thr = float(thresholds[task][policy]["threshold"])
            out[task][policy] = _threshold_metrics(
                df[label_col].to_numpy(dtype=int),
                df[prob_col].to_numpy(dtype=float),
                thr,
            )
    return out


def _events_from_sequence(frame_idx: Iterable[int], positive: Iterable[int], *, merge_gap: int) -> List[Tuple[int, int]]:
    pairs = sorted((int(f), int(p) > 0) for f, p in zip(frame_idx, positive))
    events: List[Tuple[int, int]] = []
    current_start = None
    current_end = None
    for fidx, is_pos in pairs:
        if not is_pos:
            continue
        if current_start is None:
            current_start = current_end = int(fidx)
            continue
        if int(fidx) - int(current_end) <= int(merge_gap):
            current_end = int(fidx)
        else:
            events.append((int(current_start), int(current_end)))
            current_start = current_end = int(fidx)
    if current_start is not None:
        events.append((int(current_start), int(current_end)))
    return events


def _overlaps(a: Tuple[int, int], b: Tuple[int, int], *, tolerance: int) -> bool:
    return int(a[0]) <= int(b[1]) + int(tolerance) and int(a[1]) >= int(b[0]) - int(tolerance)


def _event_metrics_for_task(
    df: pd.DataFrame,
    *,
    label_col: str,
    prob_col: str,
    threshold: float,
    merge_gap: int,
    tolerance: int,
) -> Dict[str, float]:
    n_videos = int(df["video_id"].astype(str).nunique())
    n_gt = n_detected = n_pred = n_tp_pred = 0
    for _, group in df.sort_values(["video_id", "frame_idx"]).groupby(df["video_id"].astype(str), sort=True):
        gt_events = _events_from_sequence(group["frame_idx"], group[label_col], merge_gap=merge_gap)
        pred_pos = (group[prob_col].to_numpy(dtype=float) >= float(threshold)).astype(int)
        pred_events = _events_from_sequence(group["frame_idx"], pred_pos, merge_gap=merge_gap)
        n_gt += len(gt_events)
        n_pred += len(pred_events)
        n_detected += sum(1 for gt in gt_events if any(_overlaps(pred, gt, tolerance=tolerance) for pred in pred_events))
        n_tp_pred += sum(1 for pred in pred_events if any(_overlaps(pred, gt, tolerance=tolerance) for gt in gt_events))

    if n_gt == 0:
        LOGGER.warning("Event recall is undefined because n_gt_events=0 for label_col=%s.", label_col)
    if n_pred == 0:
        LOGGER.warning("Event precision is undefined because n_pred_events=0 for label_col=%s.", label_col)
    n_fp_pred = int(n_pred - n_tp_pred)
    return {
        "n_gt_events": int(n_gt),
        "n_detected_gt_events": int(n_detected),
        "event_recall": float(n_detected / n_gt) if n_gt else float("nan"),
        "n_pred_events": int(n_pred),
        "n_true_positive_pred_events": int(n_tp_pred),
        "n_false_positive_pred_events": int(n_fp_pred),
        "event_precision": float(n_tp_pred / n_pred) if n_pred else float("nan"),
        "false_positive_events_per_video": float(n_fp_pred / max(n_videos, 1)),
    }


def compute_event_metrics(
    df: pd.DataFrame,
    thresholds: Dict[str, Any],
    *,
    merge_gap: int = 10,
    tolerance: int = 0,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for task, (label_col, prob_col) in TASKS.items():
        out[task] = {}
        for policy in ("threshold_max_f1", "threshold_spec95"):
            out[task][policy] = _event_metrics_for_task(
                df,
                label_col=label_col,
                prob_col=prob_col,
                threshold=float(thresholds[task][policy]["threshold"]),
                merge_gap=merge_gap,
                tolerance=tolerance,
            )
    return out


def compute_source_subgroup_metrics(
    df: pd.DataFrame,
    thresholds: Dict[str, Any],
    *,
    merge_gap: int = 10,
    tolerance: int = 0,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for source in SOURCE_LABELS:
        label_col = f"label_{source}"
        if label_col not in df.columns:
            continue
        relevant = "blood_related" if source in {"blood", "active_bleeding"} else "nonblood"
        relevant_prob = TASKS[relevant][1]
        abnormal_prob = TASKS["abnormal_any"][1]
        rel_thr = float(thresholds[relevant]["threshold_max_f1"]["threshold"])
        abn_thr = float(thresholds["abnormal_any"]["threshold_max_f1"]["threshold"])

        positive = df[label_col].to_numpy(dtype=int) > 0
        n_pos = int(np.sum(positive))
        n_videos = int(df.loc[positive, "video_id"].astype(str).nunique()) if n_pos else 0
        rel_pred = df[relevant_prob].to_numpy(dtype=float) >= rel_thr
        abn_pred = df[abnormal_prob].to_numpy(dtype=float) >= abn_thr

        source_events = 0
        rel_detected = 0
        abn_detected = 0
        for _, group in df.sort_values(["video_id", "frame_idx"]).groupby(df["video_id"].astype(str), sort=True):
            gt_events = _events_from_sequence(group["frame_idx"], group[label_col], merge_gap=merge_gap)
            rel_events = _events_from_sequence(group["frame_idx"], (group[relevant_prob].to_numpy(dtype=float) >= rel_thr).astype(int), merge_gap=merge_gap)
            abn_events = _events_from_sequence(group["frame_idx"], (group[abnormal_prob].to_numpy(dtype=float) >= abn_thr).astype(int), merge_gap=merge_gap)
            source_events += len(gt_events)
            rel_detected += sum(1 for gt in gt_events if any(_overlaps(pred, gt, tolerance=tolerance) for pred in rel_events))
            abn_detected += sum(1 for gt in gt_events if any(_overlaps(pred, gt, tolerance=tolerance) for pred in abn_events))

        if source_events == 0:
            LOGGER.warning("Source-event recall undefined for %s because zero positive events.", source)
        rows.append(
            {
                "source_lesion": source,
                "positive_frames": n_pos,
                "positive_videos": n_videos,
                "positive_events": int(source_events),
                "source_frame_recall_by_relevant_head": float(np.mean(rel_pred[positive])) if n_pos else float("nan"),
                "source_event_recall_by_relevant_head": float(rel_detected / source_events) if source_events else float("nan"),
                "source_frame_recall_by_abnormal_any": float(np.mean(abn_pred[positive])) if n_pos else float("nan"),
                "source_event_recall_by_abnormal_any": float(abn_detected / source_events) if source_events else float("nan"),
                "relevant_detector": relevant,
            }
        )
    return pd.DataFrame(rows)


def compute_false_positive_examples(
    df: pd.DataFrame,
    thresholds: Dict[str, Any],
    *,
    merge_gap: int = 10,
    top_k: int = 200,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    example_rows: List[pd.DataFrame] = []
    summary: Dict[str, Dict[str, float]] = {}
    for task, (label_col, prob_col) in TASKS.items():
        thr = float(thresholds[task]["threshold_max_f1"]["threshold"])
        pred = df[prob_col].to_numpy(dtype=float) >= thr
        neg = df[label_col].to_numpy(dtype=int) <= 0
        fp_df = df.loc[pred & neg].copy()
        fp_df["task"] = task
        fp_df["threshold_policy"] = "threshold_max_f1"
        fp_df["threshold"] = thr
        fp_df["probability"] = fp_df[prob_col].astype(float)
        fp_df = fp_df.sort_values("probability", ascending=False)
        example_rows.append(fp_df.head(int(top_k)))

        fp_events = 0
        lengths: List[int] = []
        videos_with_fp = 0
        for _, group in df.sort_values(["video_id", "frame_idx"]).groupby(df["video_id"].astype(str), sort=True):
            is_fp = ((group[prob_col].to_numpy(dtype=float) >= thr) & (group[label_col].to_numpy(dtype=int) <= 0)).astype(int)
            events = _events_from_sequence(group["frame_idx"], is_fp, merge_gap=merge_gap)
            if events:
                videos_with_fp += 1
            fp_events += len(events)
            lengths.extend([int(np.sum((group["frame_idx"] >= start) & (group["frame_idx"] <= end) & (is_fp > 0))) for start, end in events])

        n_videos = int(df["video_id"].astype(str).nunique())
        summary[task] = {
            "total_false_positive_anchors": int(len(fp_df)),
            "false_positive_anchors_per_video": float(len(fp_df) / max(n_videos, 1)),
            "false_positive_events_per_video": float(fp_events / max(n_videos, 1)),
            "videos_with_at_least_one_false_positive_event": int(videos_with_fp),
            "average_false_positive_event_length_in_anchor_count": float(np.mean(lengths)) if lengths else float("nan"),
        }
    out_df = pd.concat(example_rows, ignore_index=True) if example_rows else pd.DataFrame()
    keep_cols = [
        "task", "threshold_policy", "threshold", "probability",
        "path", "video_id", "frame_idx",
        *[f"label_{x}" for x in SOURCE_LABELS],
        "y_blood_related", "y_nonblood", "y_abnormal_any",
        "p_blood_related", "p_nonblood", "p_abnormal_any",
    ]
    return out_df[[c for c in keep_cols if c in out_df.columns]], summary


def normalize_prediction_df(df: pd.DataFrame, *, split: str) -> pd.DataFrame:
    out = df.copy()
    out["split"] = str(split)
    for col in ["path", "video_id"]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].astype(str)
    out["frame_idx"] = pd.to_numeric(out["frame_idx"], errors="raise").astype(int)
    for source in SOURCE_LABELS:
        col = f"label_{source}"
        if col not in out.columns:
            out[col] = 0
        out[col] = (pd.to_numeric(out[col], errors="coerce").fillna(0).astype(float) > 0).astype(int)
    for col in ["y_blood_related", "y_nonblood", "y_abnormal_any"]:
        out[col] = (pd.to_numeric(out[col], errors="raise").astype(float) > 0).astype(int)
    for col in ["logit_blood_related", "logit_nonblood", "p_blood_related", "p_nonblood"]:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
    out["p_abnormal_any"] = np.maximum(out["p_blood_related"].to_numpy(dtype=float), out["p_nonblood"].to_numpy(dtype=float))
    ordered = [
        "split", "path", "video_id", "frame_idx",
        *[f"label_{x}" for x in SOURCE_LABELS],
        "y_blood_related", "y_nonblood", "y_abnormal_any",
        "logit_blood_related", "logit_nonblood",
        "p_blood_related", "p_nonblood", "p_abnormal_any",
    ]
    return out[ordered].sort_values(["video_id", "frame_idx", "path"]).reset_index(drop=True)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")


def _metrics_summary_row(
    *,
    run_metadata: Dict[str, Any],
    split: str,
    generic_metrics: Dict[str, Any],
    metrics: Dict[str, Any],
    event_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    row = dict(run_metadata)
    row.setdefault("run_id", row.get("model_name", ""))
    row.setdefault("dataset", "")
    row["split"] = str(split)
    row.update(generic_metrics)
    for task in TASKS:
        row[f"{task}_AUPRC"] = metrics["ranking"][task]["AUPRC"]
        row[f"{task}_AUROC"] = metrics["ranking"][task]["AUROC"]
        max_f1 = metrics["thresholded"][task]["threshold_max_f1"]
        row[f"{task}_F1"] = max_f1["F1"]
        row[f"{task}_balanced_accuracy"] = max_f1["balanced_accuracy"]
        row[f"{task}_sensitivity"] = max_f1["sensitivity"]
        row[f"{task}_specificity"] = max_f1["specificity"]
        row[f"{task}_precision"] = max_f1["precision"]
        row[f"{task}_NPV"] = max_f1["NPV"]
        row[f"{task}_MCC"] = max_f1["MCC"]
        spec95 = metrics["thresholded"][task]["threshold_spec95"]
        row[f"{task}_sens_at_val95spec_threshold"] = spec95["sensitivity"]
        row[f"{task}_specificity_at_val95spec_threshold"] = spec95["specificity"]
        row[f"{task}_val_specificity_at_val95spec_threshold"] = (
            spec95["specificity"] if str(split) == "val" else float("nan")
        )
        row[f"{task}_test_specificity_at_val95spec_threshold"] = (
            spec95["specificity"] if str(split) == "test" else float("nan")
        )
        event = event_metrics[task]["threshold_max_f1"]
        row[f"{task}_event_recall"] = event["event_recall"]
        row[f"{task}_event_precision"] = event["event_precision"]
        row[f"{task}_FP_events_per_video"] = event["false_positive_events_per_video"]
    return row


def _metrics_summary_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    extras = [col for col in df.columns if col not in SUMMARY_COLUMNS]
    return df.reindex(columns=[*SUMMARY_COLUMNS, *extras])


def write_metrics_outputs(
    *,
    out_dir: Path,
    run_metadata: Dict[str, Any],
    event_merge_gap_frame_idx: int = 10,
    event_overlap_tolerance: int = 0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    val_path = out_dir / "predictions_val.csv"
    test_path = out_dir / "predictions_test.csv"
    if not val_path.exists():
        LOGGER.warning("Cannot select thresholds yet; missing %s", val_path)
        return

    val_df = normalize_prediction_df(pd.read_csv(val_path), split="val")
    val_df.to_csv(val_path, index=False)
    thresholds = select_validation_thresholds(val_df)
    write_json(out_dir / "thresholds_val.json", thresholds)
    generic_val = _generic_frame_video_summary(val_df)

    metrics_val = {
        "split": "val",
        "ranking": compute_ranking_metrics(val_df),
        "thresholded": compute_thresholded_metrics(val_df, thresholds),
    }
    event_val = compute_event_metrics(
        val_df,
        thresholds,
        merge_gap=event_merge_gap_frame_idx,
        tolerance=event_overlap_tolerance,
    )
    write_json(out_dir / "metrics_val.json", metrics_val)
    write_json(out_dir / "event_metrics_val.json", event_val)
    summary_rows = [
        _metrics_summary_row(
            run_metadata=run_metadata,
            split="val",
            generic_metrics=generic_val,
            metrics=metrics_val,
            event_metrics=event_val,
        )
    ]

    if not test_path.exists():
        _metrics_summary_df(summary_rows).to_csv(out_dir / "metrics_summary.csv", index=False)
        return

    test_df = normalize_prediction_df(pd.read_csv(test_path), split="test")
    test_df.to_csv(test_path, index=False)
    generic_test = _generic_frame_video_summary(test_df)
    metrics_test = {
        "split": "test",
        "ranking": compute_ranking_metrics(test_df),
        "thresholded": compute_thresholded_metrics(test_df, thresholds),
    }
    event_test = compute_event_metrics(
        test_df,
        thresholds,
        merge_gap=event_merge_gap_frame_idx,
        tolerance=event_overlap_tolerance,
    )
    subgroup_df = compute_source_subgroup_metrics(
        test_df,
        thresholds,
        merge_gap=event_merge_gap_frame_idx,
        tolerance=event_overlap_tolerance,
    )
    fp_examples, fp_summary = compute_false_positive_examples(test_df, thresholds, merge_gap=event_merge_gap_frame_idx)
    metrics_test["false_positive_analysis"] = fp_summary
    write_json(out_dir / "metrics_test.json", metrics_test)
    write_json(out_dir / "event_metrics_test.json", event_test)
    subgroup_df.to_csv(out_dir / "subgroup_metrics_test.csv", index=False)
    fp_examples.to_csv(out_dir / "false_positive_examples_test.csv", index=False)
    summary_rows.append(
        _metrics_summary_row(
            run_metadata=run_metadata,
            split="test",
            generic_metrics=generic_test,
            metrics=metrics_test,
            event_metrics=event_test,
        )
    )
    _metrics_summary_df(summary_rows).to_csv(out_dir / "metrics_summary.csv", index=False)
