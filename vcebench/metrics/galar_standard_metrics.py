"""Standard frame/event/video metrics for Galar DL split tasks."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_EVENT_GT_MERGE_GAP = 500
DEFAULT_EVENT_SMOOTH_WINDOW = 31
DEFAULT_EVENT_PROPOSAL_FRAME_THRESHOLD = 0.2
DEFAULT_EVENT_PRED_MERGE_GAP = 500
DEFAULT_EVENT_MIN_PRED_EVENT_FRAMES = 5
DEFAULT_EVENT_SCORE_MODE = "topk_mean_smooth"
DEFAULT_EVENT_TOPK = 5


@dataclass(frozen=True)
class StandardMetricSpec:
    task_type: str
    label_names: Tuple[str, ...]
    threshold_policy: str = "max_f1"
    fixed_sensitivity_target: float | None = None
    video_aggregation: str = "max"


def _as_array(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(float).reshape(-1)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float).reshape(-1)
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        return np.asarray(ast.literal_eval(text), dtype=float).reshape(-1)
    if text == "":
        return np.asarray([], dtype=float)
    return np.asarray([float(text)], dtype=float)


def _safe_metric(fn, *args, **kwargs) -> float:
    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return float("nan")


def _specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")


def _binary_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recalls = []
    if (tp + fn) > 0:
        recalls.append(float(tp / (tp + fn)))
    if (tn + fp) > 0:
        recalls.append(float(tn / (tn + fp)))
    return float(np.mean(recalls)) if recalls else float("nan")


def _threshold_candidates(scores: np.ndarray) -> np.ndarray:
    base = np.linspace(0.0, 1.0, 201)
    finite_scores = np.asarray(scores, dtype=float)
    finite_scores = finite_scores[np.isfinite(finite_scores)]
    unique = np.unique(finite_scores)
    if unique.size > 1000:
        unique = np.percentile(unique, np.linspace(0.0, 100.0, 501))
    return np.unique(np.concatenate([base, unique]))


def _binary_counts_at_thresholds(y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray) -> Dict[str, np.ndarray]:
    y_true = (np.asarray(y_true).reshape(-1) > 0).astype(np.int64)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)
    thresholds = np.asarray(thresholds, dtype=float).reshape(-1)
    finite = np.isfinite(y_score)
    y_true = y_true[finite]
    y_score = y_score[finite]
    order = np.argsort(y_score, kind="mergesort")
    scores_sorted = y_score[order]
    positives_sorted = y_true[order]
    cumulative_pos = np.concatenate(([0], np.cumsum(positives_sorted, dtype=np.int64)))
    n = int(scores_sorted.size)
    total_pos = int(cumulative_pos[-1])
    total_neg = int(n - total_pos)
    starts = np.searchsorted(scores_sorted, thresholds, side="left")
    pred_pos = n - starts
    tp = total_pos - cumulative_pos[starts]
    fp = pred_pos - tp
    fn = total_pos - tp
    tn = total_neg - fp
    return {
        "tp": tp.astype(float),
        "fp": fp.astype(float),
        "fn": fn.astype(float),
        "tn": tn.astype(float),
    }


def select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    policy: str = "max_f1",
    fixed_sensitivity_target: float | None = None,
) -> float:
    """Select threshold on validation predictions."""
    y_true = (np.asarray(y_true).reshape(-1) > 0).astype(int)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)
    policy = str(policy).strip().lower()
    candidates = _threshold_candidates(y_score)
    counts = _binary_counts_at_thresholds(y_true, y_score, candidates)
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    if policy == "max_f1":
        denom = (2.0 * tp) + fp + fn
        f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
        best = int(np.argmax(f1))
        return float(candidates[best])

    if policy in {"fixed_sensitivity", "sensitivity_target"}:
        if fixed_sensitivity_target is None:
            raise ValueError("fixed_sensitivity threshold policy requires fixed_sensitivity_target.")
        sensitivity = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
        specificity = np.divide(tn, tn + fp, out=np.full_like(tn, np.nan, dtype=float), where=(tn + fp) > 0)
        valid = np.flatnonzero(sensitivity >= float(fixed_sensitivity_target))
        if valid.size:
            valid_specificity = np.nan_to_num(specificity[valid], nan=-np.inf)
            best_order = np.lexsort((candidates[valid], valid_specificity))
            return float(candidates[valid[int(best_order[-1])]])
        return float(np.min(candidates))

    raise ValueError(f"Unsupported threshold policy: {policy!r}")


def frame_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, *, threshold: float) -> Dict[str, float]:
    y_true = (np.asarray(y_true).reshape(-1) > 0).astype(int)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)
    y_pred = (y_score >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auprc": _safe_metric(average_precision_score, y_true, y_score) if np.sum(y_true > 0) > 0 else float("nan"),
        "auroc": _safe_metric(roc_auc_score, y_true, y_score) if np.unique(y_true).size >= 2 else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": _specificity(y_true, y_pred),
        "balanced_accuracy": _binary_balanced_accuracy(y_true, y_pred),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "num_samples": int(y_true.size),
        "num_positive": int(y_true.sum()),
        "num_negative": int((y_true == 0).sum()),
    }


def _events_from_frame_idx(frame_idx: Sequence[int], positive: Sequence[int], *, merge_gap: int) -> List[Tuple[int, int]]:
    pairs = sorted((int(fidx), int(pos) > 0) for fidx, pos in zip(frame_idx, positive))
    events: List[Tuple[int, int]] = []
    start: int | None = None
    end: int | None = None
    for fidx, is_positive in pairs:
        if not is_positive:
            continue
        if start is None or end is None:
            start = end = int(fidx)
        elif int(fidx) - int(end) <= int(merge_gap):
            end = int(fidx)
        else:
            events.append((int(start), int(end)))
            start = end = int(fidx)
    if start is not None and end is not None:
        events.append((int(start), int(end)))
    return events


def _rolling_smooth_scores(scores: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(scores, dtype=float).reshape(-1)
    window = int(window)
    if window <= 1 or arr.size == 0:
        return arr.copy()
    if window % 2 == 0:
        window += 1
    return pd.Series(arr).rolling(window=window, center=True, min_periods=1).mean().to_numpy(dtype=float)


def _event_score(
    raw_scores: np.ndarray,
    smooth_scores: np.ndarray,
    local_indices: np.ndarray,
    *,
    mode: str,
    topk: int,
) -> float:
    idx = np.asarray(local_indices, dtype=int)
    if idx.size == 0:
        return float("nan")
    mode = str(mode).strip().lower()
    if mode == "max_raw":
        return float(np.max(raw_scores[idx]))
    if mode == "max_smooth":
        return float(np.max(smooth_scores[idx]))
    if mode == "topk_mean_smooth":
        vals = np.sort(smooth_scores[idx])
        k = max(1, min(int(topk), vals.size))
        return float(np.mean(vals[-k:]))
    raise ValueError(f"Unsupported event score mode: {mode!r}")


def _proposal_events_from_scores(
    frame_idx: Sequence[int],
    scores: Sequence[float],
    *,
    smooth_window: int,
    proposal_frame_threshold: float,
    pred_merge_gap: int,
    min_pred_event_frames: int,
    score_mode: str,
    topk: int,
) -> List[Dict[str, float]]:
    frame_idx_arr = np.asarray(frame_idx, dtype=int).reshape(-1)
    raw_scores = np.asarray(scores, dtype=float).reshape(-1)
    smooth_scores = _rolling_smooth_scores(raw_scores, int(smooth_window))
    positive = smooth_scores >= float(proposal_frame_threshold)
    base_events = _events_from_frame_idx(frame_idx_arr, positive, merge_gap=int(pred_merge_gap))
    proposals: List[Dict[str, float]] = []
    for start, end in base_events:
        local_indices = np.flatnonzero((frame_idx_arr >= int(start)) & (frame_idx_arr <= int(end)))
        if int(local_indices.size) < int(min_pred_event_frames):
            continue
        proposals.append(
            {
                "start": int(start),
                "end": int(end),
                "num_frames": int(local_indices.size),
                "score": _event_score(
                    raw_scores,
                    smooth_scores,
                    local_indices,
                    mode=score_mode,
                    topk=int(topk),
                ),
            }
        )
    return proposals


def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return int(a[0]) <= int(b[1]) and int(b[0]) <= int(a[1])


def event_binary_metrics(frame_df: pd.DataFrame, *, score_col: str, target_col: str, threshold: float) -> Dict[str, float]:
    groups = _event_groups(frame_df, score_col=score_col, target_col=target_col)
    return _event_binary_metrics_from_groups(groups, threshold=threshold)


def _event_groups(
    frame_df: pd.DataFrame,
    *,
    score_col: str,
    target_col: str,
    gt_merge_gap: int = DEFAULT_EVENT_GT_MERGE_GAP,
    smooth_window: int = DEFAULT_EVENT_SMOOTH_WINDOW,
    proposal_frame_threshold: float = DEFAULT_EVENT_PROPOSAL_FRAME_THRESHOLD,
    pred_merge_gap: int = DEFAULT_EVENT_PRED_MERGE_GAP,
    min_pred_event_frames: int = DEFAULT_EVENT_MIN_PRED_EVENT_FRAMES,
    score_mode: str = DEFAULT_EVENT_SCORE_MODE,
    topk: int = DEFAULT_EVENT_TOPK,
) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    sorted_df = frame_df.sort_values(["video_id", "frame_idx"])
    for video_id, group in sorted_df.groupby(sorted_df["video_id"].astype(str), sort=True):
        frame_idx = group["frame_idx"].to_numpy(dtype=int)
        target = (group[target_col].to_numpy(dtype=float) > 0).astype(np.int8)
        score = group[score_col].to_numpy(dtype=float)
        groups.append(
            {
                "video_id": str(video_id),
                "frame_idx": frame_idx,
                "score": score,
                "gt_events": _events_from_frame_idx(frame_idx, target, merge_gap=int(gt_merge_gap)),
                "proposals": _proposal_events_from_scores(
                    frame_idx,
                    score,
                    smooth_window=int(smooth_window),
                    proposal_frame_threshold=float(proposal_frame_threshold),
                    pred_merge_gap=int(pred_merge_gap),
                    min_pred_event_frames=int(min_pred_event_frames),
                    score_mode=str(score_mode),
                    topk=int(topk),
                ),
            }
        )
    return groups


def _event_binary_metrics_from_groups(groups: Sequence[Dict[str, Any]], *, threshold: float) -> Dict[str, float]:
    n_gt = 0
    n_pred = 0
    n_detected = 0
    n_fp = 0
    review_frames = 0
    total_frames = 0

    for group in groups:
        gt_events = group["gt_events"]
        frame_idx = np.asarray(group.get("frame_idx", []), dtype=int)
        proposals = [
            proposal
            for proposal in group.get("proposals", [])
            if np.isfinite(float(proposal.get("score", float("nan"))))
            and float(proposal.get("score", float("nan"))) >= float(threshold)
        ]
        pred_events = [(int(proposal["start"]), int(proposal["end"])) for proposal in proposals]
        n_gt += len(gt_events)
        n_pred += len(pred_events)
        total_frames += int(frame_idx.size)
        if frame_idx.size:
            pred_mask = np.zeros(frame_idx.size, dtype=bool)
            for start, end in pred_events:
                pred_mask |= (frame_idx >= int(start)) & (frame_idx <= int(end))
            review_frames += int(pred_mask.sum())

        matched_gt: set[int] = set()
        for pred_event in pred_events:
            match = None
            for gt_i, gt_event in enumerate(gt_events):
                if gt_i in matched_gt:
                    continue
                if _overlap(pred_event, gt_event):
                    match = gt_i
                    break
            if match is None:
                n_fp += 1
            else:
                matched_gt.add(match)
        n_detected += len(matched_gt)

    n_videos = max(1, len(groups))
    return {
        "event_recall": float(n_detected / n_gt) if n_gt else float("nan"),
        "overall_event_recall": float(n_detected / n_gt) if n_gt else float("nan"),
        "fp_per_video": float(n_fp / n_videos),
        "false_positive_events_per_video": float(n_fp / n_videos),
        "review_burden": float(review_frames / total_frames) if total_frames > 0 else float("nan"),
        "num_gt_events": int(n_gt),
        "num_pred_events": int(n_pred),
        "num_detected_events": int(n_detected),
        "num_false_positive_events": int(n_fp),
        "threshold": float(threshold),
        "event_score_threshold": float(threshold),
    }


def event_operating_points(
    frame_df: pd.DataFrame,
    *,
    score_col: str,
    target_col: str,
    groups: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, float]:
    if groups is None:
        groups = _event_groups(frame_df, score_col=score_col, target_col=target_col)
    proposal_scores = [
        float(proposal["score"])
        for group in groups
        for proposal in group.get("proposals", [])
        if np.isfinite(float(proposal.get("score", float("nan"))))
    ]
    if proposal_scores:
        scores = np.asarray(proposal_scores, dtype=float)
    else:
        scores = np.asarray([0.0], dtype=float)
    rows = []
    for thr in np.unique(np.concatenate(([1.01, 0.0], _threshold_candidates(scores)))):
        row = _event_binary_metrics_from_groups(groups, threshold=float(thr))
        rows.append(row)

    out: Dict[str, float] = {}
    for fp_target in (1.0, 3.0, 5.0):
        eligible = [r for r in rows if float(r["fp_per_video"]) <= fp_target]
        if eligible:
            best = max(eligible, key=lambda r: (float(r["event_recall"]), float(r["threshold"])))
            out[f"event_recall_at_{int(fp_target)}fp_per_video"] = float(best["event_recall"])
            out[f"threshold_at_{int(fp_target)}fp_per_video"] = float(best["threshold"])
            out[f"review_burden_at_{int(fp_target)}fp_per_video"] = float(best["review_burden"])
            out[f"num_pred_events_at_{int(fp_target)}fp_per_video"] = int(best["num_pred_events"])
        else:
            out[f"event_recall_at_{int(fp_target)}fp_per_video"] = float("nan")
            out[f"threshold_at_{int(fp_target)}fp_per_video"] = float("nan")
            out[f"review_burden_at_{int(fp_target)}fp_per_video"] = float("nan")
            out[f"num_pred_events_at_{int(fp_target)}fp_per_video"] = float("nan")

    eligible_95 = [r for r in rows if np.isfinite(r["event_recall"]) and float(r["event_recall"]) >= 0.95]
    if eligible_95:
        best_95 = min(eligible_95, key=lambda r: (float(r["review_burden"]), float(r["fp_per_video"]), -float(r["threshold"])))
        out["review_burden_at_event_recall_ge_95"] = float(best_95["review_burden"])
        out["fp_per_video_at_event_recall_ge_95"] = float(best_95["fp_per_video"])
        out["threshold_at_event_recall_ge_95"] = float(best_95["threshold"])
    else:
        out["review_burden_at_event_recall_ge_95"] = float("nan")
        out["fp_per_video_at_event_recall_ge_95"] = float("nan")
        out["threshold_at_event_recall_ge_95"] = float("nan")

    all_proposals = _event_binary_metrics_from_groups(groups, threshold=0.0)
    out["overall_event_recall"] = float(all_proposals["event_recall"])
    out["fp_per_video"] = float(all_proposals["fp_per_video"])
    out["review_burden_all_proposals"] = float(all_proposals["review_burden"])
    out["total_candidate_events"] = int(all_proposals["num_pred_events"])
    out["candidate_events_per_video"] = float(all_proposals["num_pred_events"] / max(1, len(groups)))
    out["num_gt_events"] = int(all_proposals["num_gt_events"])
    out["num_pred_events"] = int(all_proposals["num_pred_events"])
    out["num_detected_events"] = int(all_proposals["num_detected_events"])
    out["num_false_positive_events"] = int(all_proposals["num_false_positive_events"])
    return out


def aggregate_video_scores(frame_df: pd.DataFrame, *, score_col: str, target_col: str, mode: str = "max") -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for video_id, group in frame_df.groupby(frame_df["video_id"].astype(str), sort=True):
        scores = group[score_col].to_numpy(dtype=float)
        target = int(np.max(group[target_col].to_numpy(dtype=float) > 0))
        mode_key = str(mode).strip().lower()
        if mode_key == "max":
            score = float(np.max(scores))
        elif mode_key.startswith("percentile:"):
            pct = float(mode_key.split(":", 1)[1])
            score = float(np.percentile(scores, pct))
        elif mode_key.startswith("topk_mean:"):
            k = max(1, int(mode_key.split(":", 1)[1]))
            score = float(np.mean(np.sort(scores)[-min(k, len(scores)) :]))
        else:
            raise ValueError("video aggregation must be max, percentile:<p>, or topk_mean:<k>.")
        rows.append({"video_id": str(video_id), "target": target, "score": score})
    return pd.DataFrame(rows)


def video_binary_metrics(video_df: pd.DataFrame, *, threshold_policy: str = "max_f1") -> Dict[str, float]:
    y_true = video_df["target"].to_numpy(dtype=int)
    y_score = video_df["score"].to_numpy(dtype=float)
    thr = select_threshold(y_true, y_score, policy=threshold_policy)
    out = frame_binary_metrics(y_true, y_score, threshold=thr)
    return {f"video_{k}": v for k, v in out.items()}


def video_sensitivity_operating_points(video_df: pd.DataFrame) -> Dict[str, float]:
    y_true = video_df["target"].to_numpy(dtype=int)
    y_score = video_df["score"].to_numpy(dtype=float)
    out: Dict[str, float] = {}
    n_videos = max(1, int(y_true.size))
    for target in (0.95, 0.99):
        thr = select_threshold(y_true, y_score, policy="fixed_sensitivity", fixed_sensitivity_target=target)
        pred = (y_score >= thr).astype(int)
        sensitivity = float(recall_score(y_true, pred, zero_division=0))
        specificity = _specificity(y_true, pred)
        low_risk = int(np.sum(pred == 0))
        suffix = f"{int(target * 100)}"
        out[f"specificity_at_sensitivity_ge_{suffix}"] = specificity
        out[f"video_exclusion_rate_at_sensitivity_ge_{suffix}"] = float(low_risk / n_videos)
        out[f"threshold_at_sensitivity_ge_{suffix}"] = float(thr)
        out[f"sensitivity_at_sensitivity_ge_{suffix}"] = sensitivity
    return out


def bootstrap_video_ci(
    frame_df: pd.DataFrame,
    metric_fn,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Bootstrap 95% CI over videos for scalar metric dicts."""
    video_ids = np.asarray(sorted(frame_df["video_id"].astype(str).unique()), dtype=object)
    rng = np.random.default_rng(int(seed))
    values: Dict[str, List[float]] = {}
    for _ in range(int(n_boot)):
        sampled = rng.choice(video_ids, size=len(video_ids), replace=True)
        pieces = []
        for boot_idx, vid in enumerate(sampled):
            group = frame_df[frame_df["video_id"].astype(str) == str(vid)].copy()
            group["video_id"] = f"{vid}__boot{boot_idx}"
            pieces.append(group)
        boot_df = pd.concat(pieces, ignore_index=True)
        metrics = metric_fn(boot_df)
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(float(value)):
                values.setdefault(key, []).append(float(value))
    return {
        key: {
            "mean": float(np.mean(vals)),
            "ci95_low": float(np.percentile(vals, 2.5)),
            "ci95_high": float(np.percentile(vals, 97.5)),
            "n_boot": int(len(vals)),
        }
        for key, vals in values.items()
        if vals
    }
