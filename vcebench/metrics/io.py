"""CSV I/O utilities for metric outputs."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Read CSV rows, returning (fieldnames, rows)."""
    if not path.exists():
        return [], []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return [], []
        fieldnames = list(reader.fieldnames)
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def _merged_fieldnames(preferred: Sequence[str], existing: Sequence[str]) -> list[str]:
    """Merge fieldnames preserving preferred-first then existing extras."""
    seen = set()
    merged: list[str] = []

    for name in preferred:
        if name not in seen:
            merged.append(name)
            seen.add(name)

    for name in existing:
        if name not in seen:
            merged.append(name)
            seen.add(name)

    return merged


def _write_csv_rows(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> None:
    """Write rows to CSV with a fixed schema."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_metrics_csv(
    output_dir: str,
    run_id: str,
    dataset: str,
    split: str,
    summary_dict: Dict,
    per_class_rows: List[dict],
) -> None:
    """Write or append benchmark metric CSV outputs.

    Creates/updates two files in `output_dir`:
      - metrics_summary.csv: unique row per (run_id, dataset, split)
      - metrics_per_class.csv: unique row per (run_id, dataset, split, class_name)

    Args:
        output_dir: Target directory for CSV outputs.
        run_id: Run identifier.
        dataset: Dataset or task name.
        split: Dataset split name, for example "val" or "test".
        summary_dict: Summary metric dictionary. May include:
            frame_balanced_acc,
            frame_macro_precision, frame_macro_recall, frame_macro_f1, frame_macro_auroc,
            frame_micro_precision, frame_micro_recall, frame_micro_f1, frame_micro_auroc,
            frame_mcc.
        per_class_rows: Per-class metric dictionaries. Expected keys include
            class_name, support_frames, precision, recall, f1, auroc, balanced_acc.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "metrics_summary.csv"
    per_class_path = out_dir / "metrics_per_class.csv"

    # ---- summary row (unique by run_id+dataset+split) ----
    summary_row = {
        "run_id": run_id,
        "dataset": dataset,
        "split": split,
        **summary_dict,
    }

    old_summary_fields, old_summary_rows = _read_csv_rows(summary_path)
    new_summary_rows = [
        r
        for r in old_summary_rows
        if not (
            r.get("run_id") == run_id
            and r.get("dataset") == dataset
            and r.get("split") == split
        )
    ]
    new_summary_rows.append(summary_row)
    new_summary_rows.sort(
        key=lambda r: (
            str(r.get("run_id", "")),
            str(r.get("dataset", "")),
            str(r.get("split", "")),
        )
    )

    preferred_summary_fields = [
        "run_id",
        "dataset",
        "split",
        "frame_balanced_acc",
        "frame_macro_precision",
        "frame_macro_recall",
        "frame_macro_f1",
        "frame_macro_auroc",
        "frame_micro_precision",
        "frame_micro_recall",
        "frame_micro_f1",
        "frame_micro_auroc",
        "frame_mcc",
    ]
    # Include any extra summary keys present in current row after preferred keys.
    extra_summary_keys: list[str] = []
    seen_summary = set(preferred_summary_fields)
    for key in summary_row.keys():
        if key not in seen_summary:
            extra_summary_keys.append(key)
            seen_summary.add(key)

    summary_fields = _merged_fieldnames(
        [*preferred_summary_fields, *extra_summary_keys],
        old_summary_fields,
    )
    _write_csv_rows(summary_path, summary_fields, new_summary_rows)

    # ---- per-class rows (unique by run_id+dataset+split+class_name) ----
    normalized_per_class_rows = [
        {
            "run_id": run_id,
            "dataset": dataset,
            "split": split,
            **row,
        }
        for row in per_class_rows
    ]

    old_pc_fields, old_pc_rows = _read_csv_rows(per_class_path)
    keys_to_replace = {
        (
            str(row.get("run_id", "")),
            str(row.get("dataset", "")),
            str(row.get("split", "")),
            str(row.get("class_name", "")),
        )
        for row in normalized_per_class_rows
    }

    new_pc_rows = [
        r
        for r in old_pc_rows
        if (
            str(r.get("run_id", "")),
            str(r.get("dataset", "")),
            str(r.get("split", "")),
            str(r.get("class_name", "")),
        )
        not in keys_to_replace
    ]
    new_pc_rows.extend(normalized_per_class_rows)
    new_pc_rows.sort(
        key=lambda r: (
            str(r.get("run_id", "")),
            str(r.get("dataset", "")),
            str(r.get("split", "")),
            str(r.get("class_name", "")),
        )
    )

    preferred_pc_fields = [
        "run_id",
        "dataset",
        "split",
        "class_name",
        "support_frames",
        "precision",
        "recall",
        "f1",
        "auroc",
        "balanced_acc",
    ]

    # Include any extra keys present in rows after preferred keys.
    extra_pc_keys: list[str] = []
    seen = set(preferred_pc_fields)
    for row in normalized_per_class_rows:
        for key in row.keys():
            if key not in seen:
                extra_pc_keys.append(key)
                seen.add(key)

    pc_fields = _merged_fieldnames([*preferred_pc_fields, *extra_pc_keys], old_pc_fields)
    _write_csv_rows(per_class_path, pc_fields, new_pc_rows)


if __name__ == "__main__":
    demo_summary = {
        "frame_balanced_acc": 0.8123,
        "frame_macro_precision": 0.7345,
        "frame_macro_recall": 0.7211,
        "frame_macro_f1": 0.7272,
        "frame_macro_auroc": 0.9012,
        "frame_micro_precision": 0.7654,
        "frame_micro_recall": 0.7654,
        "frame_micro_f1": 0.7654,
        "frame_micro_auroc": 0.9156,
        "frame_mcc": 0.6821,
    }
    demo_per_class = [
        {
            "class_name": "ulcer",
            "support_frames": 20,
            "precision": 0.81,
            "recall": 0.75,
            "f1": 0.78,
            "auroc": 0.92,
            "balanced_acc": 0.84,
        },
        {
            "class_name": "polyp",
            "support_frames": 18,
            "precision": 0.73,
            "recall": 0.70,
            "f1": 0.71,
            "auroc": 0.89,
            "balanced_acc": 0.79,
        },
    ]

    with tempfile.TemporaryDirectory(prefix="vce_metrics_demo_") as tmp_dir:
        write_metrics_csv(
            output_dir=tmp_dir,
            run_id="demo_run_001",
            dataset="demo_dataset",
            split="val",
            summary_dict=demo_summary,
            per_class_rows=demo_per_class,
        )

        print(f"Wrote demo CSV files to: {tmp_dir}")
        print("- metrics_summary.csv")
        print("- metrics_per_class.csv")
