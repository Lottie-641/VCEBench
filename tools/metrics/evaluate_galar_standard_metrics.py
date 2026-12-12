#!/usr/bin/env python3
"""Compute standardized Galar frame/event/video metrics from frame predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vcebench.metrics.galar_standard_metrics import (
    DEFAULT_EVENT_GT_MERGE_GAP,
    DEFAULT_EVENT_MIN_PRED_EVENT_FRAMES,
    DEFAULT_EVENT_PRED_MERGE_GAP,
    DEFAULT_EVENT_PROPOSAL_FRAME_THRESHOLD,
    DEFAULT_EVENT_SCORE_MODE,
    DEFAULT_EVENT_SMOOTH_WINDOW,
    DEFAULT_EVENT_TOPK,
    _as_array,
    _event_groups,
    aggregate_video_scores,
    event_operating_points,
    frame_binary_metrics,
    select_threshold,
    video_binary_metrics,
    video_sensitivity_operating_points,
)


TASK_LABELS = {
    "corrected_anomaly_binary": ["corrected_anomaly"],
    "pathology_coarse_mvp": ["blood_related", "nonblood"],
    "section": ["mouth", "esophagus", "stomach", "small_intestine", "colon"],
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Frame prediction CSV or parquet.")
    parser.add_argument("--task", type=str, required=True, choices=sorted(TASK_LABELS))
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--threshold_policy", type=str, default="max_f1", choices=["max_f1", "fixed_sensitivity"])
    parser.add_argument("--fixed_sensitivity_target", type=float, default=None)
    parser.add_argument("--video_aggregation", type=str, default="max")
    parser.add_argument("--event_gt_merge_gap", type=int, default=DEFAULT_EVENT_GT_MERGE_GAP)
    parser.add_argument("--event_smooth_window", type=int, default=DEFAULT_EVENT_SMOOTH_WINDOW)
    parser.add_argument("--event_proposal_frame_threshold", type=float, default=DEFAULT_EVENT_PROPOSAL_FRAME_THRESHOLD)
    parser.add_argument("--event_pred_merge_gap", type=int, default=DEFAULT_EVENT_PRED_MERGE_GAP)
    parser.add_argument("--event_min_pred_frames", type=int, default=DEFAULT_EVENT_MIN_PRED_EVENT_FRAMES)
    parser.add_argument("--event_score_mode", type=str, default=DEFAULT_EVENT_SCORE_MODE)
    parser.add_argument("--event_topk", type=int, default=DEFAULT_EVENT_TOPK)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _read_predictions(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _normalize_prediction_table(df: pd.DataFrame, *, task: str) -> pd.DataFrame:
    out = df.copy()
    if "video_id" not in out.columns:
        if "study_id" in out.columns:
            out["video_id"] = out["study_id"].astype(str)
        else:
            raise ValueError("Predictions must contain video_id or study_id.")
    if "frame_idx" not in out.columns:
        raise ValueError("Predictions must contain frame_idx.")

    labels = TASK_LABELS[task]
    targets = [_as_array(x) for x in out["target"].tolist()]
    probs = [_as_array(x) for x in out["probability"].tolist()]

    if task == "section":
        target_ids = [int(t[0]) if t.size == 1 else int(np.argmax(t)) for t in targets]
        for idx, label in enumerate(labels):
            out[f"target_{label}"] = [int(tid == idx) for tid in target_ids]
            out[f"score_{label}"] = [float(p[idx]) for p in probs]
    else:
        for idx, label in enumerate(labels):
            out[f"target_{label}"] = [int(t[idx] > 0) if t.size > idx else 0 for t in targets]
            out[f"score_{label}"] = [float(p[idx]) if p.size > idx else float("nan") for p in probs]

    out["video_id"] = out["video_id"].astype(str)
    out["frame_idx"] = pd.to_numeric(out["frame_idx"], errors="raise").astype(int)
    return out


def _label_report(
    df: pd.DataFrame,
    *,
    label: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    target_col = f"target_{label}"
    score_col = f"score_{label}"
    y_true = df[target_col].to_numpy(dtype=int)
    y_score = df[score_col].to_numpy(dtype=float)
    threshold = select_threshold(
        y_true,
        y_score,
        policy=args.threshold_policy,
        fixed_sensitivity_target=args.fixed_sensitivity_target,
    )

    frame = frame_binary_metrics(y_true, y_score, threshold=threshold)
    event_groups = _event_groups(
        df,
        score_col=score_col,
        target_col=target_col,
        gt_merge_gap=int(args.event_gt_merge_gap),
        smooth_window=int(args.event_smooth_window),
        proposal_frame_threshold=float(args.event_proposal_frame_threshold),
        pred_merge_gap=int(args.event_pred_merge_gap),
        min_pred_event_frames=int(args.event_min_pred_frames),
        score_mode=str(args.event_score_mode),
        topk=int(args.event_topk),
    )
    event = event_operating_points(df, score_col=score_col, target_col=target_col, groups=event_groups)
    video_df = aggregate_video_scores(
        df,
        score_col=score_col,
        target_col=target_col,
        mode=args.video_aggregation,
    )
    video = {
        **video_binary_metrics(video_df, threshold_policy=args.threshold_policy),
        **video_sensitivity_operating_points(video_df),
        "video_aggregation": args.video_aggregation,
    }

    # Per-video frame arrays in video_df order, so a video-level resample can also re-score the
    # frame metrics. Frame AUPRC is the primary C1 metric and previously had no interval at all.
    frame_video_ids = df["video_id"].astype(str).to_numpy()
    frames_by_video = []
    for video_id in video_df["video_id"].astype(str):
        mask = frame_video_ids == video_id
        frames_by_video.append((y_true[mask], y_score[mask]))
    if len(frames_by_video) != len(event_groups):
        raise ValueError(
            f"video/event group mismatch: {len(frames_by_video)} videos vs {len(event_groups)} event groups"
        )

    def boot_metrics(sample_indices: np.ndarray) -> Dict[str, float]:
        boot_true = np.concatenate([frames_by_video[int(idx)][0] for idx in sample_indices])
        boot_score = np.concatenate([frames_by_video[int(idx)][1] for idx in sample_indices])
        boot_pred = (boot_score >= float(threshold)).astype(int)
        tp = float(np.sum((boot_pred == 1) & (boot_true == 1)))
        fp = float(np.sum((boot_pred == 1) & (boot_true == 0)))
        fn = float(np.sum((boot_pred == 0) & (boot_true == 1)))
        frame_boot = {
            "frame_auprc": float(average_precision_score(boot_true, boot_score)) if boot_true.sum() > 0 else float("nan"),
            # F1 at the threshold selected on the full validation set, not re-tuned per replica.
            "frame_f1": (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else float("nan"),
        }
        boot_video = video_df.iloc[sample_indices].reset_index(drop=True)
        boot_event_groups = [event_groups[int(idx)] for idx in sample_indices]
        boot_event = event_operating_points(df, score_col=score_col, target_col=target_col, groups=boot_event_groups)
        boot_video_metrics = video_sensitivity_operating_points(boot_video)
        return {
            **frame_boot,
            "event_recall": boot_event["overall_event_recall"],
            "event_recall_at_1fp_per_video": boot_event["event_recall_at_1fp_per_video"],
            "event_recall_at_3fp_per_video": boot_event["event_recall_at_3fp_per_video"],
            "event_recall_at_5fp_per_video": boot_event["event_recall_at_5fp_per_video"],
            "fp_per_video": boot_event["fp_per_video"],
            "specificity_at_sensitivity_ge_95": boot_video_metrics["specificity_at_sensitivity_ge_95"],
            "specificity_at_sensitivity_ge_99": boot_video_metrics["specificity_at_sensitivity_ge_99"],
            "video_exclusion_rate_at_sensitivity_ge_95": boot_video_metrics[
                "video_exclusion_rate_at_sensitivity_ge_95"
            ],
            "video_exclusion_rate_at_sensitivity_ge_99": boot_video_metrics[
                "video_exclusion_rate_at_sensitivity_ge_99"
            ],
        }

    ci = _bootstrap_video_index_ci(len(event_groups), boot_metrics, n_boot=int(args.bootstrap), seed=int(args.seed))
    return {"frame": frame, "event": event, "video": video, "ci95_video_bootstrap": ci}


def _bootstrap_video_index_ci(
    n_videos: int,
    metric_fn,
    *,
    n_boot: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    if int(n_boot) <= 0 or int(n_videos) <= 0:
        return {}
    rng = np.random.default_rng(int(seed))
    values: Dict[str, List[float]] = {}
    for _ in range(int(n_boot)):
        sample_indices = rng.integers(0, int(n_videos), size=int(n_videos))
        metrics = metric_fn(sample_indices)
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


def _macro_report(label_reports: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    macro: Dict[str, Dict[str, float]] = {}
    for level in ("frame", "event", "video"):
        keys = sorted({key for report in label_reports.values() for key in report[level].keys()})
        macro[level] = {}
        for key in keys:
            vals = [
                float(report[level][key])
                for report in label_reports.values()
                if isinstance(report[level].get(key), (int, float, np.integer, np.floating))
                and np.isfinite(float(report[level][key]))
            ]
            if vals:
                macro[level][f"macro_{key}"] = float(np.mean(vals))
    return macro


def _fmt(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(float(value)):
            return "nan"
        return f"{float(value):.6f}"
    return str(value)


def _print_standard_report(payload: Dict[str, Any], csv_path: Path, json_path: Path) -> None:
    print(f"Standard metrics written: {json_path}")
    print(f"Standard metrics CSV: {csv_path}")
    print(
        "Threshold policy: "
        f"{payload['threshold_policy']} | video aggregation: {payload['video_aggregation']}"
    )
    print(
        "Event config: "
        f"gt_merge_gap={payload['event_config']['gt_merge_gap']} "
        f"smooth_window={payload['event_config']['smooth_window']} "
        f"proposal_frame_threshold={payload['event_config']['proposal_frame_threshold']} "
        f"pred_merge_gap={payload['event_config']['pred_merge_gap']} "
        f"min_pred_frames={payload['event_config']['min_pred_frames']} "
        f"score_mode={payload['event_config']['score_mode']} "
        f"topk={payload['event_config']['topk']}"
    )

    for label, report in payload["labels"].items():
        frame = report["frame"]
        event = report["event"]
        video = report["video"]
        print(f"\n[{label}] frame-level")
        print(
            "  "
            f"AUPRC={_fmt(frame.get('auprc'))} "
            f"AUROC={_fmt(frame.get('auroc'))} "
            f"F1={_fmt(frame.get('f1'))} "
            f"sensitivity={_fmt(frame.get('sensitivity'))} "
            f"specificity={_fmt(frame.get('specificity'))} "
            f"balanced_acc={_fmt(frame.get('balanced_accuracy'))} "
            f"threshold={_fmt(frame.get('threshold'))}"
        )

        print(f"[{label}] event-level")
        print(
            "  "
            f"Recall@1FP/video={_fmt(event.get('event_recall_at_1fp_per_video'))} "
            f"Recall@3FP/video={_fmt(event.get('event_recall_at_3fp_per_video'))} "
            f"Recall@5FP/video={_fmt(event.get('event_recall_at_5fp_per_video'))} "
            f"overall_recall={_fmt(event.get('overall_event_recall'))} "
            f"FP/video={_fmt(event.get('fp_per_video'))} "
            f"ReviewBurden@Recall>=95={_fmt(event.get('review_burden_at_event_recall_ge_95'))}"
        )

        print(f"[{label}] video-level")
        print(
            "  "
            f"AUPRC={_fmt(video.get('video_auprc'))} "
            f"AUROC={_fmt(video.get('video_auroc'))} "
            f"Spec@Sens>=95={_fmt(video.get('specificity_at_sensitivity_ge_95'))} "
            f"Spec@Sens>=99={_fmt(video.get('specificity_at_sensitivity_ge_99'))} "
            f"Exclusion@Sens>=95={_fmt(video.get('video_exclusion_rate_at_sensitivity_ge_95'))} "
            f"Exclusion@Sens>=99={_fmt(video.get('video_exclusion_rate_at_sensitivity_ge_99'))}"
        )


def main() -> int:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = _read_predictions(args.predictions)
    df = _normalize_prediction_table(raw, task=args.task)

    label_reports = {
        label: _label_report(df, label=label, args=args)
        for label in TASK_LABELS[args.task]
    }
    payload: Dict[str, Any] = {
        "task": args.task,
        "predictions": str(args.predictions),
        "threshold_policy": args.threshold_policy,
        "fixed_sensitivity_target": args.fixed_sensitivity_target,
        "video_aggregation": args.video_aggregation,
        "levels": ["frame", "event", "video"],
        "event_config": {
            "gt_merge_gap": int(args.event_gt_merge_gap),
            "smooth_window": int(args.event_smooth_window),
            "proposal_frame_threshold": float(args.event_proposal_frame_threshold),
            "pred_merge_gap": int(args.event_pred_merge_gap),
            "min_pred_frames": int(args.event_min_pred_frames),
            "score_mode": str(args.event_score_mode),
            "topk": int(args.event_topk),
        },
        "event_definition": (
            "merge positive frame segments within each video when separated by "
            f"<={int(args.event_gt_merge_gap)} frame_idx units into lesion-episode GT events"
        ),
        "prediction_event_definition": (
            "smooth frame anomaly scores; create proposal events from smoothed scores >= "
            f"{float(args.event_proposal_frame_threshold):g}; merge proposal segments separated by "
            f"<={int(args.event_pred_merge_gap)} frame_idx units; discard proposals shorter than "
            f"{int(args.event_min_pred_frames)} frames; score each proposal with {args.event_score_mode}"
        ),
        "matching_rule": "any-overlap one-to-one matching; unmatched predictions are false positives",
        "labels": label_reports,
        "macro": _macro_report(label_reports),
    }
    out_path = args.out_dir / "standard_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    for label, report in label_reports.items():
        for level in ("frame", "event", "video"):
            row = {"label": label, "level": level}
            row.update(report[level])
            rows.append(row)
    csv_path = args.out_dir / "standard_metrics.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    _print_standard_report(payload, csv_path=csv_path, json_path=out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
