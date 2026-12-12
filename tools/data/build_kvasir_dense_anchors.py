#!/usr/bin/env python3
"""Build the anchor CSV for the held-out test set (densely annotated Kvasir-Capsule examinations).

Input layout (the released ``KvasirCapsule-DenseTest`` package):

    <test_root>/frames/<video_id>.tar            every frame of one examination, members ``<frame_idx>.jpg``
    <test_root>/labels/dense_anomaly_labels.csv  video_id, frame_idx, y_anom (one row per frame)
    <test_root>/videos.csv                       per-examination summary

Output: ``<out_dir>/val_anchors.csv`` with one row per frame. The evaluation scripts read it with
``--split val``; temporal models assemble their clips from the rows of the same examination, so the
file must list every frame of every examination in order.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test_root", type=Path, default=Path("data/KvasirCapsule-DenseTest"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/anchors/kvasir_dense_test"))
    parser.add_argument("--verify_tars", action="store_true",
                        help="Open every tar and check that its members match the label table (slower).")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    test_root = args.test_root.resolve()
    labels = pd.read_csv(test_root / "labels" / "dense_anomaly_labels.csv", dtype={"video_id": str})
    missing = {"video_id", "frame_idx", "y_anom"}.difference(labels.columns)
    if missing:
        raise ValueError(f"Label table is missing columns: {sorted(missing)}")
    labels = labels.sort_values(["video_id", "frame_idx"]).reset_index(drop=True)

    parts = []
    for video_id, group in labels.groupby("video_id", sort=True):
        tar_path = test_root / "frames" / f"{video_id}.tar"
        if not tar_path.is_file():
            raise FileNotFoundError(f"Missing frame archive: {tar_path}")
        frame_idx = group["frame_idx"].to_numpy()
        if frame_idx.tolist() != list(range(len(frame_idx))):
            raise ValueError(f"{video_id}: labels must cover frames 0..N-1 without gaps")
        if args.verify_tars:
            with tarfile.open(tar_path) as handle:
                members = sorted(int(Path(name).stem) for name in handle.getnames())
            if members != frame_idx.tolist():
                raise ValueError(f"{video_id}: tar members do not match the label table")
        names = [f"{int(i)}.jpg" for i in frame_idx]
        refs = [f"{tar_path.as_posix()}::{name}" for name in names]
        y = group["y_anom"].astype(int).to_numpy()
        parts.append(pd.DataFrame({
            "path": names,
            "video_id": video_id,
            "study_id": video_id,
            "frame_idx": frame_idx,
            "anchor_idx": frame_idx,
            "frame_ref": refs,
            "frame_path": refs,
            "frame_name": names,
            "storage_backend": "compressed_tar",
            "y_anom": y,
            "y_abnormal_any": y,
            "pool": ["P" if value else "N" for value in y],
        }))
    anchors = pd.concat(parts, ignore_index=True)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors.to_csv(out_dir / "val_anchors.csv", index=False)
    summary = {
        "test_root": str(test_root),
        "num_videos": int(anchors["video_id"].nunique()),
        "num_frames": int(len(anchors)),
        "num_abnormal_frames": int(anchors["y_anom"].sum()),
        "abnormal_frame_rate": float(anchors["y_anom"].mean()),
        "num_abnormal_videos": int(anchors.groupby("video_id")["y_anom"].max().sum()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
