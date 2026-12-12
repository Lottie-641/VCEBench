#!/usr/bin/env python3
"""Build the per-task anchor CSVs that the training and evaluation scripts read.

The GalarPack manifests store shard paths relative to the GalarPack root. This script joins them
with the local data root and writes one row per target frame for each split:

    <out_dir>/{train,val}_anchors.csv          sampling units (one per labelled frame)
    <out_dir>/{train,val}_frame_index.csv      frame lookup table used to assemble temporal clips
    <out_dir>/{train,val}_context_targets.csv  target -> context-block mapping (copied from the manifests)
    <out_dir>/{train,val}_context_blocks.csv   context-block index (copied from the manifests)

Anchors contain absolute paths, so they are generated locally and are not part of the data release.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple


SECTION_NAMES = ["mouth", "esophagus", "stomach", "small_intestine", "colon"]
SUPPORTED_SPLITS = ("train", "val", "test")
REQUIRED_SPLITS = ("train", "val")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata_root", type=Path, default=None,
                        help="Directory holding {train,val}_frame_manifest.csv (default: <galarpack_root>/metadata).")
    parser.add_argument("--galarpack_root", type=Path, default=Path("data/GalarPack"),
                        help="GalarPack root holding frame_wds/ and context_block_wds/.")
    parser.add_argument("--dataset_root", type=Path, default=Path("data"),
                        help="Only for the original_frame backend: directory that contains Galar/<video_id>/<frame>.")
    parser.add_argument(
        "--storage_backend",
        choices=["original_frame", "compressed_tar"],
        default="compressed_tar",
        help="compressed_tar reads GalarPack shards (default); original_frame reads loose frames under <dataset_root>/Galar.",
    )
    parser.add_argument(
        "--task",
        choices=["corrected_anomaly_binary", "section"],
        required=True,
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument(
        "--frame_member_suffix",
        default=".jpg",
        help="Member suffix used by compressed frame shards, appended to sample_key.",
    )
    return parser.parse_args()


def _binary(value: object) -> int:
    return int(float(str(value).strip() or "0") != 0)


def _section_name(section_id: object, section_text: object = "") -> str:
    text = str(section_text).strip().lower().replace(" ", "_").replace("-", "_")
    if text:
        return text
    idx = int(float(section_id))
    return SECTION_NAMES[idx]


def _compressed_tar_path(metadata_tar_path: str, *, galarpack_root: Path, kind: str) -> Path:
    """Map a manifest tar_path onto the local GalarPack tree.

    The shard sub-directory is taken from the manifest path itself, not from the split the row is
    being written into. GalarPack shards were packed under the original train/val partition, so a
    video that moves to another split in a re-split keeps living in its original shard directory.
    """
    source = Path(str(metadata_tar_path))
    shard_dir = source.parent.name
    if not shard_dir:
        raise ValueError(f"Cannot determine shard directory from tar_path: {metadata_tar_path!r}")
    return galarpack_root / kind / shard_dir / source.name


def _frame_ref(row: Dict[str, str], *, backend: str, dataset_root: Path, galarpack_root: Path, suffix: str) -> Tuple[str, str]:
    video_id = str(int(float(row["video_id"])))
    source_member = str(row["source_member"]).strip()
    sample_key = str(row["sample_key"]).strip()

    if backend == "original_frame":
        path = dataset_root / "Galar" / video_id / source_member
        return path.as_posix(), f"{video_id}/{source_member}"

    tar_path = _compressed_tar_path(
        row["tar_path"],
        galarpack_root=galarpack_root,
        kind="frame_wds",
    )
    member = f"{sample_key}{suffix}"
    return f"{tar_path.as_posix()}::{member}", member


def _frame_rows(
    source_csv: Path,
    *,
    task: str,
    backend: str,
    dataset_root: Path,
    galarpack_root: Path,
    suffix: str,
) -> Iterable[Dict[str, object]]:
    with source_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "split",
            "sample_key",
            "video_id",
            "video_pos",
            "frame_idx",
            "y_anom",
            "section_id",
            "section",
            "source_tar",
            "source_member",
            "tar_path",
        }
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{source_csv} is missing required columns: {missing}")

        for row in reader:
            frame_ref, path_value = _frame_ref(
                row,
                backend=backend,
                dataset_root=dataset_root,
                galarpack_root=galarpack_root,
                suffix=suffix,
            )
            section_id = int(float(row["section_id"]))
            out: Dict[str, object] = {
                "path": path_value,
                "video_id": int(float(row["video_id"])),
                "study_id": int(float(row["video_id"])),
                "video_pos": int(float(row["video_pos"])),
                "frame_idx": int(float(row["frame_idx"])),
                "anchor_idx": int(float(row["frame_idx"])),
                "frame_ref": frame_ref,
                "frame_path": frame_ref,
                "frame_name": str(row["source_member"]).strip(),
                "sample_key": str(row["sample_key"]).strip(),
                "source_tar": str(row["source_tar"]).strip(),
                "source_member": str(row["source_member"]).strip(),
                "storage_backend": backend,
                "y_anom": _binary(row["y_anom"]),
                "section_id": section_id,
                "section": _section_name(section_id, row.get("section", "")),
            }
            if task == "corrected_anomaly_binary":
                out["pool"] = "P" if int(out["y_anom"]) else "N"
            else:
                out["pool"] = str(out["section"])
            yield out


def _write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def _write_anchor_and_index(
    *,
    anchor_path: Path,
    frame_index_path: Path,
    rows: Iterable[Dict[str, object]],
    fieldnames: list[str],
) -> int:
    anchor_path.parent.mkdir(parents=True, exist_ok=True)
    frame_index_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with anchor_path.open("w", newline="") as fa, frame_index_path.open("w", newline="") as fi:
        anchor_writer = csv.DictWriter(fa, fieldnames=fieldnames, extrasaction="ignore")
        index_writer = csv.DictWriter(fi, fieldnames=fieldnames, extrasaction="ignore")
        anchor_writer.writeheader()
        index_writer.writeheader()
        for row in rows:
            anchor_writer.writerow(row)
            index_writer.writerow(row)
            count += 1
    return count


def _fieldnames(task: str) -> list[str]:
    common = [
        "path",
        "video_id",
        "study_id",
        "video_pos",
        "frame_idx",
        "anchor_idx",
        "frame_ref",
        "frame_path",
        "frame_name",
        "sample_key",
        "source_tar",
        "source_member",
        "storage_backend",
        "y_anom",
        "section_id",
        "section",
        "pool",
    ]
    return common


def main() -> int:
    args = _parse_args()
    galarpack_root = args.galarpack_root.resolve()
    metadata_root = (args.metadata_root or galarpack_root / "metadata").resolve()
    dataset_root = args.dataset_root.resolve()
    out_dir = args.out_dir.resolve()
    fieldnames = _fieldnames(args.task)
    counts: Dict[str, int] = {}

    # train/val are mandatory; test is built whenever the metadata root defines one, so a two-way
    # and a three-way split both go through this same builder.
    splits = [split for split in SUPPORTED_SPLITS
              if (metadata_root / f"{split}_frame_manifest.csv").exists() or split in REQUIRED_SPLITS]

    for split in splits:
        source_csv = metadata_root / f"{split}_frame_manifest.csv"
        if not source_csv.exists():
            raise FileNotFoundError(f"Missing metadata manifest: {source_csv}")
        rows = _frame_rows(
            source_csv,
            task=args.task,
            backend=args.storage_backend,
            dataset_root=dataset_root,
            galarpack_root=galarpack_root,
            suffix=args.frame_member_suffix,
        )
        count = _write_anchor_and_index(
            anchor_path=out_dir / f"{split}_anchors.csv",
            frame_index_path=out_dir / f"{split}_frame_index.csv",
            rows=rows,
            fieldnames=fieldnames,
        )
        counts[f"{split}_anchors"] = count
        counts[f"{split}_frame_index"] = count
        if args.storage_backend == "compressed_tar":
            target_manifest = metadata_root / f"{split}_target_manifest.csv"
            if target_manifest.exists():
                shutil.copyfile(target_manifest, out_dir / f"{split}_context_targets.csv")
                counts[f"{split}_context_targets"] = max(0, sum(1 for _ in target_manifest.open()) - 1)
            block_manifest = metadata_root / f"{split}_context_block_manifest.csv"
            if block_manifest.exists():
                shutil.copyfile(block_manifest, out_dir / f"{split}_context_blocks.csv")
                counts[f"{split}_context_blocks"] = max(0, sum(1 for _ in block_manifest.open()) - 1)

    # Drop anchors left over from a previous build whose metadata root had a split this one does not.
    for split in set(SUPPORTED_SPLITS).difference(splits):
        for stale in (f"{split}_anchors.csv", f"{split}_frame_index.csv",
                      f"{split}_context_targets.csv", f"{split}_context_blocks.csv"):
            stale_path = out_dir / stale
            if stale_path.exists():
                stale_path.unlink()

    summary = {
        "task": args.task,
        "metadata_root": str(metadata_root),
        "galarpack_root": str(galarpack_root),
        "storage_backend": args.storage_backend,
        "label_source": "metadata-native",
        "target_column": "y_anom" if args.task == "corrected_anomaly_binary" else "section_id",
        "splits": list(splits),
        "counts": counts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
