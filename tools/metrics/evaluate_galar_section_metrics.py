#!/usr/bin/env python3
"""Compute E9 anatomical section metrics from frame/target-frame predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vcebench.metrics.galar_section_metrics import (  # noqa: E402
    SECTION_LABELS,
    bootstrap_section_ci,
    compute_section_metrics,
    read_prediction_table,
)

LEGACY_SECTION_METRIC_FILES = (
    "section_metrics.json",
    "section_metrics_summary.csv",
    "section_per_class_metrics.csv",
    "section_boundary_matches.csv",
)

INTERNAL_EVAL_OUTPUT_FILES = (
    "segment_predictions.csv",
    "video_predictions.csv",
    "predictions_val.csv",
)

# Rewritten only when --bootstrap > 0, so it is cleared up front to avoid leaving a stale CI table
# next to a freshly computed point estimate.
BOOTSTRAP_OUTPUT_FILES = ("metrics_ci.csv",)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="E9 prediction CSV or parquet.")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--smooth_window", type=int, default=50)
    parser.add_argument("--boundary_iou_threshold", type=float, default=0.5)
    parser.add_argument("--boundary_tolerance_frames", type=int, default=100)
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Bootstrap resamples over videos for 95%% CIs. 0 disables it. Use 1000 for reporting; "
             "the resampling unit is the video, matching the C1 standard evaluator.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap resampling seed.")
    parser.add_argument(
        "--bootstrap_skip_auroc",
        action="store_true",
        help="Skip macro-AUROC inside bootstrap replicas. It is ~80%% of the cost and the least "
             "discriminative metric here; the point estimate still reports it.",
    )
    return parser.parse_args()


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.ndarray,)):
            return value.tolist()
    except Exception:
        pass
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _print_summary(summary: Dict[str, Any], out_dir: Path) -> None:
    print(f"Section metrics written: {out_dir / 'metrics.json'}")
    print(f"Section summary CSV: {out_dir / 'metrics_summary.csv'}")
    print(
        "Frame: "
        f"Macro-F1={summary.get('macro_f1', float('nan')):.6f} "
        f"Macro-Recall={summary.get('macro_recall', float('nan')):.6f} "
        f"Macro-AUROC={summary.get('macro_auroc', float('nan')):.6f} "
        f"MCC={summary.get('mcc', float('nan')):.6f}"
    )
    print(
        "Segment/boundary: "
        f"mAP@0.5={summary.get('map@0.5', float('nan')):.6f} "
        f"mAP@0.75={summary.get('map@0.75', float('nan')):.6f} "
        f"BFE={summary.get('boundary_error_mean', float('nan')):.2f}"
        f"+/-{summary.get('boundary_error_sd', float('nan')):.2f} "
        f"BoundaryAcc@100={summary.get('boundary_acc_100', float('nan')):.6f} "
        f"NSLE={summary.get('normalized_section_length_error', float('nan')):.6f}"
    )


def _remove_stale_outputs(out_dir: Path) -> None:
    for name in (*LEGACY_SECTION_METRIC_FILES, *INTERNAL_EVAL_OUTPUT_FILES, *BOOTSTRAP_OUTPUT_FILES):
        path = out_dir / name
        if path.exists():
            path.unlink()


def main() -> int:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_outputs(args.out_dir)

    predictions = read_prediction_table(args.predictions)
    result = compute_section_metrics(
        predictions,
        smooth_window=int(args.smooth_window),
        boundary_iou_threshold=float(args.boundary_iou_threshold),
        boundary_tolerance_frames=int(args.boundary_tolerance_frames),
        label_names=SECTION_LABELS,
    )
    ci = bootstrap_section_ci(
        predictions,
        smooth_window=int(args.smooth_window),
        boundary_iou_threshold=float(args.boundary_iou_threshold),
        boundary_tolerance_frames=int(args.boundary_tolerance_frames),
        label_names=SECTION_LABELS,
        n_boot=int(args.bootstrap),
        seed=int(args.seed),
        include_auroc=not bool(args.bootstrap_skip_auroc),
    )
    payload = {
        "task": "section",
        "predictions": str(args.predictions),
        **result,
        "ci95_video_bootstrap": ci,
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    pd.DataFrame([result["summary"]]).to_csv(args.out_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(result["per_class"]).to_csv(args.out_dir / "metrics_per_class.csv", index=False)
    pd.DataFrame(result["boundary_matches"]).to_csv(args.out_dir / "boundary_matches.csv", index=False)
    if ci.get("metrics"):
        rows = [
            {
                "metric": metric,
                "point": float(result["summary"].get(metric, float("nan"))),
                "boot_mean": stats["mean"],
                "boot_sd": stats["sd"],
                "ci95_low": stats["ci95_low"],
                "ci95_high": stats["ci95_high"],
                "n_boot_finite": stats["n_boot_finite"],
                "n_videos": ci["n_videos"],
                "resample_unit": ci["resample_unit"],
                "seed": ci["seed"],
            }
            for metric, stats in sorted(ci["metrics"].items())
        ]
        pd.DataFrame(rows).to_csv(args.out_dir / "metrics_ci.csv", index=False)
    _print_summary(result["summary"], args.out_dir)
    if ci.get("metrics"):
        print(f"Bootstrap CI ({ci['n_boot']} resamples over {ci['n_videos']} videos): "
              f"{args.out_dir / 'metrics_ci.csv'}")
        for metric in ("macro_f1", "macro_recall", "mcc", "map@0.5", "map@0.75", "boundary_acc_100"):
            st = ci["metrics"].get(metric)
            if st is not None:
                point = float(result["summary"].get(metric, float("nan")))
                print(f"  {metric:<18} {point:.4f}  [{st['ci95_low']:.4f}, {st['ci95_high']:.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
