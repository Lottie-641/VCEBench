#!/usr/bin/env python3
"""Held-out test metrics on the densely annotated Kvasir-Capsule examinations.

The model is applied without any target-domain fine-tuning and its decision threshold is frozen:
it is the max-F1 frame threshold selected on the Galar validation split.

  frame  AUPRC and AUROC; F1, sensitivity, specificity and balanced accuracy at the frozen threshold
  event  the Galar event protocol (ground-truth episodes merged within 500 frames, proposals from
         scores averaged over 31 frames at 0.2, merged within 500 frames, at least 5 frames, scored by
         the mean of the top-5 smoothed scores, one-to-one any-overlap matching): overall event
         recall and event recall at 1, 3 and 5 false positives per video
  video  AUROC and AUPRC of the per-video maximum frame score

Labels come from the released label table, not from the prediction file, so the metrics cannot be
affected by how the anchors were built.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vcebench.metrics.galar_standard_metrics import (  # noqa: E402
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
    video_sensitivity_operating_points,
)

TARGET = "target_corrected_anomaly"
SCORE = "score_corrected_anomaly"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Frame-level prediction table (csv or parquet) written by the evaluation script.")
    parser.add_argument("--labels", type=Path, default=Path("data/KvasirCapsule-DenseTest/labels/dense_anomaly_labels.csv"))
    parser.add_argument("--out_dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--threshold", type=float, help="Frozen frame threshold selected on the Galar validation split.")
    group.add_argument("--val_metrics", type=Path,
                       help="standard_metrics.json of the Galar validation run; its max-F1 frame threshold is used.")
    parser.add_argument("--model", type=str, default="", help="Model name written to the output table.")
    return parser.parse_args()


def frozen_threshold(args: argparse.Namespace) -> float:
    if args.threshold is not None:
        return float(args.threshold)
    report = json.loads(args.val_metrics.read_text())
    return float(report["labels"]["corrected_anomaly"]["frame"]["threshold"])


def load_scores(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    if "video_id" not in df.columns:
        df["video_id"] = df["study_id"]
    scores = [float(_as_array(value)[0]) for value in df["probability"].tolist()]
    return pd.DataFrame({
        "video_id": df["video_id"].astype(str),
        "frame_idx": pd.to_numeric(df["frame_idx"], errors="raise").astype(int),
        SCORE: scores,
    })


def compute_test_metrics(scores: pd.DataFrame, labels: pd.DataFrame, *, threshold: float) -> Dict[str, Any]:
    labels = labels.rename(columns={"y_anom": TARGET})[["video_id", "frame_idx", TARGET]]
    df = labels.merge(scores, on=["video_id", "frame_idx"], how="left", validate="one_to_one")
    if len(scores) != len(labels) or df[SCORE].isna().any():
        raise ValueError(
            f"Predictions must cover every labelled frame exactly once: {len(scores)} predictions, "
            f"{len(labels)} labelled frames, {int(df[SCORE].isna().sum())} frames without a score."
        )
    df = df.sort_values(["video_id", "frame_idx"]).reset_index(drop=True)

    frame = frame_binary_metrics(df[TARGET].to_numpy(dtype=int), df[SCORE].to_numpy(dtype=float), threshold=threshold)
    groups = _event_groups(
        df, score_col=SCORE, target_col=TARGET,
        gt_merge_gap=DEFAULT_EVENT_GT_MERGE_GAP, smooth_window=DEFAULT_EVENT_SMOOTH_WINDOW,
        proposal_frame_threshold=DEFAULT_EVENT_PROPOSAL_FRAME_THRESHOLD, pred_merge_gap=DEFAULT_EVENT_PRED_MERGE_GAP,
        min_pred_event_frames=DEFAULT_EVENT_MIN_PRED_EVENT_FRAMES, score_mode=DEFAULT_EVENT_SCORE_MODE, topk=DEFAULT_EVENT_TOPK,
    )
    event = event_operating_points(df, score_col=SCORE, target_col=TARGET, groups=groups)
    video_df = aggregate_video_scores(df, score_col=SCORE, target_col=TARGET, mode="max")
    video = {
        "video_auprc": float(average_precision_score(video_df["target"], video_df["score"])),
        "video_auroc": float(roc_auc_score(video_df["target"], video_df["score"])),
        "video_num_samples": int(len(video_df)),
        "video_num_positive": int(video_df["target"].sum()),
        **video_sensitivity_operating_points(video_df),
    }
    return {"frame": frame, "event": event, "video": video, "video_scores": video_df.to_dict(orient="records")}


def main() -> int:
    args = _parse_args()
    threshold = frozen_threshold(args)
    labels = pd.read_csv(args.labels, dtype={"video_id": str})
    report = compute_test_metrics(load_scores(args.predictions), labels, threshold=threshold)
    report = {
        "model": args.model,
        "predictions": str(args.predictions),
        "labels": str(args.labels),
        "frozen_threshold": threshold,
        "event_config": {
            "gt_merge_gap": DEFAULT_EVENT_GT_MERGE_GAP, "smooth_window": DEFAULT_EVENT_SMOOTH_WINDOW,
            "proposal_frame_threshold": DEFAULT_EVENT_PROPOSAL_FRAME_THRESHOLD, "pred_merge_gap": DEFAULT_EVENT_PRED_MERGE_GAP,
            "min_pred_frames": DEFAULT_EVENT_MIN_PRED_EVENT_FRAMES, "score_mode": DEFAULT_EVENT_SCORE_MODE, "topk": DEFAULT_EVENT_TOPK,
        },
        **report,
    }
    frame, event, video = report["frame"], report["event"], report["video"]
    summary = {
        "model": args.model,
        "frame_auprc": frame["auprc"], "frame_auroc": frame["auroc"], "frame_f1": frame["f1"],
        "frame_sensitivity": frame["sensitivity"], "frame_specificity": frame["specificity"],
        "frame_balanced_accuracy": frame["balanced_accuracy"],
        "event_recall": event["overall_event_recall"],
        "event_recall_at_1fp_per_video": event["event_recall_at_1fp_per_video"],
        "event_recall_at_3fp_per_video": event["event_recall_at_3fp_per_video"],
        "event_recall_at_5fp_per_video": event["event_recall_at_5fp_per_video"],
        "video_auroc": video["video_auroc"], "video_auprc": video["video_auprc"],
        "frozen_threshold": threshold,
        "num_frames": int(frame["num_samples"]), "num_abnormal_frames": int(frame["num_positive"]),
        "num_gt_events": int(event["num_gt_events"]), "num_videos": video["video_num_samples"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def _clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: _clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_clean(item) for item in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            return float(value) if np.isfinite(float(value)) else None
        return value

    (args.out_dir / "test_metrics.json").write_text(json.dumps(_clean(report), indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(args.out_dir / "test_metrics.csv", index=False)
    print(json.dumps(_clean(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
