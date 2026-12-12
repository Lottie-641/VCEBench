"""Section-classification metrics for Galar frame predictions."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score, roc_auc_score

SECTION_LABELS = ("mouth", "esophagus", "stomach", "small_intestine", "colon")


@dataclass(frozen=True)
class SectionSegment:
    video_id: str
    section_id: int
    section: str
    start_frame: int
    end_frame: int
    start_pos: int
    end_pos: int
    score: float = 1.0

    @property
    def length(self) -> int:
        return int(self.end_frame) - int(self.start_frame) + 1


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


def read_prediction_table(path: str | Any) -> pd.DataFrame:
    path = str(path)
    if path.lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def normalize_section_predictions(
    df: pd.DataFrame,
    *,
    label_names: Sequence[str] = SECTION_LABELS,
) -> pd.DataFrame:
    out = df.copy()
    if "video_id" not in out.columns:
        if "study_id" in out.columns:
            out["video_id"] = out["study_id"].astype(str)
        else:
            raise ValueError("Predictions must contain video_id or study_id.")
    if "frame_idx" not in out.columns:
        raise ValueError("Predictions must contain frame_idx.")
    if "target" not in out.columns:
        raise ValueError("Predictions must contain target.")
    if "probability" not in out.columns:
        raise ValueError("Predictions must contain probability.")

    labels = tuple(str(x) for x in label_names)
    n_classes = len(labels)
    targets = [_as_array(x) for x in out["target"].tolist()]
    probs = [_as_array(x) for x in out["probability"].tolist()]

    target_ids = []
    for target in targets:
        if target.size == 1:
            target_ids.append(int(target[0]))
        elif target.size >= n_classes:
            target_ids.append(int(np.argmax(target[:n_classes])))
        else:
            raise ValueError(f"Cannot parse target vector with shape {target.shape}.")

    prob_rows = []
    for prob in probs:
        if prob.size < n_classes:
            raise ValueError(f"Probability vector has {prob.size} entries; expected at least {n_classes}.")
        prob_rows.append(prob[:n_classes].astype(float))
    prob_np = np.vstack(prob_rows)

    out["video_id"] = out["video_id"].astype(str)
    out["frame_idx"] = pd.to_numeric(out["frame_idx"], errors="raise").astype(int)
    out["target_section_id"] = np.asarray(target_ids, dtype=int)
    out["raw_pred_section_id"] = np.argmax(prob_np, axis=1).astype(int)
    for idx, label in enumerate(labels):
        out[f"prob_{label}"] = prob_np[:, idx].astype(float)
    return out.sort_values(["video_id", "frame_idx"], kind="mergesort").reset_index(drop=True)


def _majority_vote(values: np.ndarray, raw_value: int) -> int:
    counts = np.bincount(values.astype(int), minlength=len(SECTION_LABELS))
    max_count = int(np.max(counts))
    tied = np.flatnonzero(counts == max_count)
    if int(raw_value) in set(int(x) for x in tied):
        return int(raw_value)
    return int(tied[0])


def smooth_predictions(
    df: pd.DataFrame,
    *,
    window: int = 50,
    pred_col: str = "raw_pred_section_id",
) -> pd.DataFrame:
    window = max(1, int(window))
    left = (window - 1) // 2
    right = window - left - 1
    pieces = []
    for _, group in df.groupby(df["video_id"].astype(str), sort=True):
        group = group.sort_values("frame_idx", kind="mergesort").copy()
        raw = group[pred_col].to_numpy(dtype=int)
        smooth = np.empty_like(raw)
        for idx in range(raw.size):
            start = max(0, idx - left)
            end = min(raw.size, idx + right + 1)
            smooth[idx] = _majority_vote(raw[start:end], raw[idx])
        group["smooth_pred_section_id"] = smooth.astype(int)
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True) if pieces else df.copy()


def multiclass_frame_metrics(
    df: pd.DataFrame,
    *,
    label_names: Sequence[str] = SECTION_LABELS,
) -> Dict[str, float]:
    labels = tuple(str(x) for x in label_names)
    return multiclass_frame_metrics_arrays(
        df["target_section_id"].to_numpy(dtype=int),
        df["raw_pred_section_id"].to_numpy(dtype=int),
        df[[f"prob_{label}" for label in labels]].to_numpy(dtype=float),
        n_classes=len(labels),
    )


def multiclass_frame_metrics_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_classes: int,
    include_auroc: bool = True,
) -> Dict[str, float]:
    """Frame metrics from raw arrays, so bootstrap replicas reuse the point-estimate code path.

    ``include_auroc=False`` drops macro-AUROC, which is ~80% of the cost here because it sorts every
    frame score per class. Bootstrap runs can turn it off when only the ranking metrics are needed.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_true_oh = np.eye(int(n_classes), dtype=int)[y_true]

    per_class_auroc = np.full(n_classes, np.nan, dtype=float)
    if include_auroc:
        for idx in range(n_classes):
            if np.unique(y_true_oh[:, idx]).size >= 2:
                try:
                    per_class_auroc[idx] = float(roc_auc_score(y_true_oh[:, idx], y_prob[:, idx]))
                except ValueError:
                    per_class_auroc[idx] = float("nan")

    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)
        ),
        "macro_auroc": float(np.nanmean(per_class_auroc)) if np.any(np.isfinite(per_class_auroc)) else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def per_class_frame_metrics(
    df: pd.DataFrame,
    *,
    label_names: Sequence[str] = SECTION_LABELS,
) -> List[Dict[str, float]]:
    labels = tuple(str(x) for x in label_names)
    y_true = df["target_section_id"].to_numpy(dtype=int)
    y_pred = df["raw_pred_section_id"].to_numpy(dtype=int)
    y_prob = df[[f"prob_{label}" for label in labels]].to_numpy(dtype=float)
    total = int(y_true.size)

    rows: List[Dict[str, float]] = []
    for class_id, label in enumerate(labels):
        true_pos = y_true == int(class_id)
        pred_pos = y_pred == int(class_id)
        tp = int(np.sum(true_pos & pred_pos))
        fp = int(np.sum(~true_pos & pred_pos))
        fn = int(np.sum(true_pos & ~pred_pos))
        tn = int(total - tp - fp - fn)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
        denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = float(((tp * tn) - (fp * fn)) / denom) if denom > 0 else 0.0
        auroc = float("nan")
        if np.unique(true_pos.astype(int)).size >= 2:
            try:
                auroc = float(roc_auc_score(true_pos.astype(int), y_prob[:, class_id]))
            except ValueError:
                auroc = float("nan")
        rows.append(
            {
                "section": label,
                "section_id": int(class_id),
                "frame_support": int(np.sum(true_pos)),
                "frame_pred_count": int(np.sum(pred_pos)),
                "frame_tp": tp,
                "frame_fp": fp,
                "frame_tn": tn,
                "frame_fn": fn,
                "frame_precision": precision,
                "frame_recall": recall,
                "frame_f1": f1,
                "frame_specificity": specificity,
                "frame_balanced_accuracy": float((recall + specificity) / 2.0),
                "frame_auroc": auroc,
                "frame_mcc": mcc,
            }
        )
    return rows


def labels_to_segments(
    video_id: str,
    frame_idx: np.ndarray,
    labels: np.ndarray,
    *,
    prob_matrix: np.ndarray | None = None,
    label_names: Sequence[str] = SECTION_LABELS,
) -> List[SectionSegment]:
    if frame_idx.size == 0:
        return []
    label_names = tuple(str(x) for x in label_names)
    segments: List[SectionSegment] = []
    start_pos = 0
    current = int(labels[0])
    for pos in range(1, labels.size + 1):
        at_end = pos == labels.size
        if at_end or int(labels[pos]) != current:
            end_pos = pos - 1
            if prob_matrix is None:
                score = 1.0
            else:
                score = float(np.mean(prob_matrix[start_pos : end_pos + 1, current]))
            segments.append(
                SectionSegment(
                    video_id=str(video_id),
                    section_id=int(current),
                    section=label_names[int(current)],
                    start_frame=int(frame_idx[start_pos]),
                    end_frame=int(frame_idx[end_pos]),
                    start_pos=int(start_pos),
                    end_pos=int(end_pos),
                    score=score,
                )
            )
            if not at_end:
                start_pos = pos
                current = int(labels[pos])
    return segments


def build_segments(
    df: pd.DataFrame,
    *,
    label_names: Sequence[str] = SECTION_LABELS,
) -> Tuple[List[SectionSegment], List[SectionSegment]]:
    labels = tuple(str(x) for x in label_names)
    gt_segments: List[SectionSegment] = []
    pred_segments: List[SectionSegment] = []
    prob_cols = [f"prob_{label}" for label in labels]
    for video_id, group in df.groupby(df["video_id"].astype(str), sort=True):
        group = group.sort_values("frame_idx", kind="mergesort")
        frame_idx = group["frame_idx"].to_numpy(dtype=int)
        prob_matrix = group[prob_cols].to_numpy(dtype=float)
        gt_segments.extend(
            labels_to_segments(
                str(video_id),
                frame_idx,
                group["target_section_id"].to_numpy(dtype=int),
                prob_matrix=None,
                label_names=labels,
            )
        )
        pred_segments.extend(
            labels_to_segments(
                str(video_id),
                frame_idx,
                group["smooth_pred_section_id"].to_numpy(dtype=int),
                prob_matrix=prob_matrix,
                label_names=labels,
            )
        )
    return gt_segments, pred_segments


def temporal_iou(a: SectionSegment, b: SectionSegment) -> float:
    if int(a.section_id) != int(b.section_id) or str(a.video_id) != str(b.video_id):
        return 0.0
    inter = max(0, min(int(a.end_frame), int(b.end_frame)) - max(int(a.start_frame), int(b.start_frame)) + 1)
    union = int(a.length) + int(b.length) - int(inter)
    return float(inter / union) if union > 0 else 0.0


def _average_precision(tp: np.ndarray, fp: np.ndarray, n_gt: int) -> float:
    if int(n_gt) <= 0:
        return float("nan")
    tp_cum = np.cumsum(tp.astype(float))
    fp_cum = np.cumsum(fp.astype(float))
    recall = tp_cum / float(n_gt)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    changed = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1]))


def segment_map(
    gt_segments: Sequence[SectionSegment],
    pred_segments: Sequence[SectionSegment],
    *,
    iou_threshold: float,
    label_names: Sequence[str] = SECTION_LABELS,
) -> Tuple[float, List[Dict[str, float]]]:
    labels = tuple(str(x) for x in label_names)
    per_class = []
    for class_id, label in enumerate(labels):
        gt_cls = [seg for seg in gt_segments if int(seg.section_id) == int(class_id)]
        pred_cls = sorted(
            [seg for seg in pred_segments if int(seg.section_id) == int(class_id)],
            key=lambda seg: float(seg.score),
            reverse=True,
        )
        matched_gt: set[int] = set()
        tp = np.zeros(len(pred_cls), dtype=float)
        fp = np.zeros(len(pred_cls), dtype=float)
        for pred_i, pred in enumerate(pred_cls):
            best_i = None
            best_iou = 0.0
            for gt_i, gt in enumerate(gt_cls):
                if gt_i in matched_gt:
                    continue
                iou = temporal_iou(pred, gt)
                if iou > best_iou:
                    best_i = gt_i
                    best_iou = float(iou)
            if best_i is not None and best_iou >= float(iou_threshold):
                matched_gt.add(int(best_i))
                tp[pred_i] = 1.0
            else:
                fp[pred_i] = 1.0
        ap = _average_precision(tp, fp, len(gt_cls))
        per_class.append(
            {
                "section": label,
                "section_id": int(class_id),
                f"ap@{float(iou_threshold):.2f}": ap,
                "num_gt_segments": int(len(gt_cls)),
                "num_pred_segments": int(len(pred_cls)),
            }
        )
    ap_values = [float(row[f"ap@{float(iou_threshold):.2f}"]) for row in per_class]
    finite = [x for x in ap_values if np.isfinite(x)]
    return (float(np.mean(finite)) if finite else float("nan")), per_class


def match_segments_for_boundaries(
    gt_segments: Sequence[SectionSegment],
    pred_segments: Sequence[SectionSegment],
    *,
    iou_threshold: float = 0.5,
) -> List[Dict[str, float]]:
    candidates = []
    for pred_i, pred in enumerate(pred_segments):
        for gt_i, gt in enumerate(gt_segments):
            iou = temporal_iou(pred, gt)
            if iou >= float(iou_threshold):
                candidates.append((float(iou), float(pred.score), pred_i, gt_i))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    rows: List[Dict[str, float]] = []
    for iou, score, pred_i, gt_i in candidates:
        if pred_i in matched_pred or gt_i in matched_gt:
            continue
        pred = pred_segments[pred_i]
        gt = gt_segments[gt_i]
        matched_pred.add(int(pred_i))
        matched_gt.add(int(gt_i))
        start_error = abs(int(pred.start_frame) - int(gt.start_frame))
        end_error = abs(int(pred.end_frame) - int(gt.end_frame))
        length_error = abs(int(pred.length) - int(gt.length)) / float(max(1, int(gt.length)))
        rows.append(
            {
                "video_id": str(gt.video_id),
                "section": str(gt.section),
                "section_id": int(gt.section_id),
                "gt_start_frame": int(gt.start_frame),
                "gt_end_frame": int(gt.end_frame),
                "pred_start_frame": int(pred.start_frame),
                "pred_end_frame": int(pred.end_frame),
                "temporal_iou": float(iou),
                "pred_score": float(score),
                "start_boundary_error": int(start_error),
                "end_boundary_error": int(end_error),
                "normalized_section_length_error": float(length_error),
            }
        )
    return rows


def boundary_summary(match_rows: Sequence[Dict[str, float]], *, tolerance_frames: int = 100) -> Dict[str, float]:
    if not match_rows:
        return {
            "boundary_error_mean": float("nan"),
            "boundary_error_sd": float("nan"),
            "boundary_error_median": float("nan"),
            "boundary_error_q1": float("nan"),
            "boundary_error_q3": float("nan"),
            "boundary_acc_100": float("nan"),
            "normalized_section_length_error": float("nan"),
            "num_boundary_matches": 0,
            "num_segment_matches": 0,
        }
    errors = []
    length_errors = []
    for row in match_rows:
        errors.append(float(row["start_boundary_error"]))
        errors.append(float(row["end_boundary_error"]))
        length_errors.append(float(row["normalized_section_length_error"]))
    err = np.asarray(errors, dtype=float)
    length_err = np.asarray(length_errors, dtype=float)
    return {
        "boundary_error_mean": float(np.mean(err)),
        "boundary_error_sd": float(np.std(err, ddof=1)) if err.size > 1 else 0.0,
        "boundary_error_median": float(np.median(err)),
        "boundary_error_q1": float(np.percentile(err, 25)),
        "boundary_error_q3": float(np.percentile(err, 75)),
        "boundary_acc_100": float(np.mean(err <= float(tolerance_frames))),
        "normalized_section_length_error": float(np.mean(length_err)),
        "num_boundary_matches": int(err.size),
        "num_segment_matches": int(len(match_rows)),
    }


def compute_section_metrics(
    predictions: pd.DataFrame,
    *,
    smooth_window: int = 50,
    boundary_iou_threshold: float = 0.5,
    boundary_tolerance_frames: int = 100,
    label_names: Sequence[str] = SECTION_LABELS,
) -> Dict[str, Any]:
    df = normalize_section_predictions(predictions, label_names=label_names)
    df = smooth_predictions(df, window=int(smooth_window))
    gt_segments, pred_segments = build_segments(df, label_names=label_names)
    map50, per_class_50 = segment_map(
        gt_segments,
        pred_segments,
        iou_threshold=0.5,
        label_names=label_names,
    )
    map75, per_class_75 = segment_map(
        gt_segments,
        pred_segments,
        iou_threshold=0.75,
        label_names=label_names,
    )
    per_class = []
    by_label_75 = {row["section"]: row for row in per_class_75}
    frame_by_label = {row["section"]: row for row in per_class_frame_metrics(df, label_names=label_names)}
    for row in per_class_50:
        merged = dict(frame_by_label.get(str(row["section"]), {}))
        merged.update(dict(row))
        other = by_label_75.get(str(row["section"]), {})
        merged["ap@0.75"] = other.get("ap@0.75", float("nan"))
        per_class.append(merged)
    matches = match_segments_for_boundaries(
        gt_segments,
        pred_segments,
        iou_threshold=float(boundary_iou_threshold),
    )
    summary = {
        **multiclass_frame_metrics(df, label_names=label_names),
        "map@0.5": float(map50),
        "map@0.75": float(map75),
        **boundary_summary(matches, tolerance_frames=int(boundary_tolerance_frames)),
        "num_frames": int(len(df)),
        "num_videos": int(df["video_id"].nunique()),
        "num_gt_segments": int(len(gt_segments)),
        "num_pred_segments": int(len(pred_segments)),
    }
    config = {
        "label_names": list(label_names),
        "smooth_method": "centered majority vote over predicted section labels",
        "smooth_window": int(smooth_window),
        "smooth_window_left": int((int(smooth_window) - 1) // 2),
        "smooth_window_right": int(int(smooth_window) - ((int(smooth_window) - 1) // 2) - 1),
        "smooth_tie_break": "raw prediction at the current frame if tied, otherwise smallest section id",
        "map_iou_thresholds": [0.5, 0.75],
        "pred_segment_score": "mean predicted probability of the predicted section over the segment",
        "boundary_iou_threshold": float(boundary_iou_threshold),
        "boundary_tolerance_frames": int(boundary_tolerance_frames),
        "frame_metric_predictions": "raw argmax frame predictions before smoothing",
        "segment_boundary_predictions": "majority-vote smoothed predicted section sequence",
    }
    return {
        "summary": summary,
        "per_class": per_class,
        "boundary_matches": matches,
        "config": config,
    }


def bootstrap_section_ci(
    predictions: pd.DataFrame,
    *,
    smooth_window: int = 50,
    boundary_iou_threshold: float = 0.5,
    boundary_tolerance_frames: int = 100,
    label_names: Sequence[str] = SECTION_LABELS,
    n_boot: int = 1000,
    seed: int = 0,
    include_auroc: bool = True,
) -> Dict[str, Any]:
    """Bootstrap 95% CIs for the C2 section metrics, resampling videos with replacement.

    The resampling unit is the video, matching the C1 standard evaluator: a CI therefore answers
    "how much would this number move on a different draw of patients", not "on a different draw of
    frames". With only a dozen validation videos these intervals are wide, and that width is the
    point - it is what separates a real ranking difference from sampling noise.

    Normalisation, smoothing and segment construction are deterministic per video, so they run once
    and each replica only recombines the cached pieces. Replicas rename ``video_id`` because a video
    drawn twice must not have its two copies matched against each other (``temporal_iou`` keys on
    ``video_id``).
    """
    labels = tuple(str(x) for x in label_names)
    n_classes = len(labels)
    if int(n_boot) <= 0:
        return {"n_boot": 0, "metrics": {}}

    df = normalize_section_predictions(predictions, label_names=labels)
    df = smooth_predictions(df, window=int(smooth_window))
    gt_segments, pred_segments = build_segments(df, label_names=labels)

    prob_cols = [f"prob_{label}" for label in labels]
    frames_by_video: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for video_id, group in df.groupby(df["video_id"].astype(str), sort=True):
        frames_by_video[str(video_id)] = (
            group["target_section_id"].to_numpy(dtype=int),
            group["raw_pred_section_id"].to_numpy(dtype=int),
            group[prob_cols].to_numpy(dtype=float),
        )
    gt_by_video: Dict[str, List[SectionSegment]] = {}
    pred_by_video: Dict[str, List[SectionSegment]] = {}
    for seg in gt_segments:
        gt_by_video.setdefault(str(seg.video_id), []).append(seg)
    for seg in pred_segments:
        pred_by_video.setdefault(str(seg.video_id), []).append(seg)

    video_ids = sorted(frames_by_video)
    if not video_ids:
        return {"n_boot": 0, "metrics": {}}

    rng = np.random.default_rng(int(seed))
    collected: Dict[str, List[float]] = {}
    for _ in range(int(n_boot)):
        picks = rng.integers(0, len(video_ids), size=len(video_ids))
        y_true_parts, y_pred_parts, y_prob_parts = [], [], []
        boot_gt: List[SectionSegment] = []
        boot_pred: List[SectionSegment] = []
        for replica, pick in enumerate(picks):
            video_id = video_ids[int(pick)]
            y_true, y_pred, y_prob = frames_by_video[video_id]
            y_true_parts.append(y_true)
            y_pred_parts.append(y_pred)
            y_prob_parts.append(y_prob)
            replica_id = f"{video_id}__boot{replica}"
            boot_gt.extend(replace(seg, video_id=replica_id) for seg in gt_by_video.get(video_id, []))
            boot_pred.extend(replace(seg, video_id=replica_id) for seg in pred_by_video.get(video_id, []))

        metrics = multiclass_frame_metrics_arrays(
            np.concatenate(y_true_parts),
            np.concatenate(y_pred_parts),
            np.concatenate(y_prob_parts),
            n_classes=n_classes,
            include_auroc=bool(include_auroc),
        )
        map50, _ = segment_map(boot_gt, boot_pred, iou_threshold=0.5, label_names=labels)
        map75, _ = segment_map(boot_gt, boot_pred, iou_threshold=0.75, label_names=labels)
        metrics["map@0.5"] = float(map50)
        metrics["map@0.75"] = float(map75)
        matches = match_segments_for_boundaries(
            boot_gt, boot_pred, iou_threshold=float(boundary_iou_threshold)
        )
        metrics.update(boundary_summary(matches, tolerance_frames=int(boundary_tolerance_frames)))

        for key, value in metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(float(value)):
                collected.setdefault(key, []).append(float(value))

    summary = {
        key: {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
            "ci95_low": float(np.percentile(vals, 2.5)),
            "ci95_high": float(np.percentile(vals, 97.5)),
            "n_boot_finite": int(len(vals)),
        }
        for key, vals in collected.items()
        if vals
    }
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resample_unit": "video",
        "include_auroc": bool(include_auroc),
        "n_videos": int(len(video_ids)),
        "metrics": summary,
    }
