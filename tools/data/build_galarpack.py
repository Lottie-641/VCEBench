#!/usr/bin/env python3
"""Build GalarPack (frame_wds and context_block_wds) from the original Galar frames.

Inputs
  --raw_frames_root   original Galar frames, one folder per video: <root>/<video_id>/frame_<frame_idx>.PNG
  --labels_root       Galar per-video label tables <video_id>.csv (columns: frame, section, lesion labels)
  --corrected_labels  galar_results.csv with the corrected normal/anomaly label of every frame
                      (columns: filename = <video_id>_<frame_idx>, label)
  --split_file        video-level split, columns video_id, split (default: splits/galar_split_64_16.csv)

Output (the layout of the released GalarPack)
  <output_root>/frame_wds/<split>/galar-frame-<split>-<shard>.tar            one JPEG and one label record per frame
  <output_root>/context_block_wds/<split>/galar-context-<split>-<shard>.tar  blocks of temporally adjacent frames
  <output_root>/metadata/<split>_{frame,target,context_block}_manifest.csv

Every frame is resized to 224x224 with Lanczos resampling and stored as JPEG quality 90 (4:2:0).
A complete build decodes about 3.5 million frames; shards that are already complete are skipped,
so an interrupted build can simply be started again.

Smoke test on a few frames:
  python tools/data/build_galarpack.py --raw_frames_root ... --labels_root ... --corrected_labels ... \
      --output_root /tmp/galarpack_smoke --videos 1 2 --max_frames_per_video 600
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from galar_wds_builder import (  # noqa: E402
    audit_wds,
    build_context_block_wds,
    build_frame_wds,
    load_source_index,
    validate_source_frames,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_frames_root", type=Path, required=True)
    parser.add_argument("--labels_root", type=Path, required=True)
    parser.add_argument("--corrected_labels", type=Path, required=True)
    parser.add_argument("--split_file", type=Path, default=PROJECT_ROOT / "splits" / "galar_split_64_16.csv")
    parser.add_argument("--output_root", type=Path, default=PROJECT_ROOT / "data" / "GalarPack")
    parser.add_argument("--backends", nargs="+", choices=["frame", "context"], default=["frame", "context"])
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--videos", nargs="+", type=int, default=None, help="Restrict the build to these video ids.")
    parser.add_argument("--max_frames_per_video", type=int, default=None, help="Keep only the first N frames of each video.")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--jpeg_quality", type=int, default=90)
    parser.add_argument("--frame_samples_per_shard", type=int, default=4096)
    parser.add_argument("--target_frames_per_block", type=int, default=256)
    parser.add_argument("--context_blocks_per_shard", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_audit", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    split_table = pd.read_csv(args.split_file)
    split_of = dict(zip(split_table["video_id"].astype(int), split_table["split"].astype(str)))

    source_index, source_summary = load_source_index(
        args.labels_root,
        corrected_results_csv=args.corrected_labels,
        max_frames_per_video=args.max_frames_per_video,
    )
    unknown = sorted(set(source_index["video_id"].astype(int)).difference(split_of))
    if unknown:
        raise ValueError(f"Videos without a split assignment in {args.split_file}: {unknown}")
    if args.videos is not None:
        source_index = source_index[source_index["video_id"].isin(args.videos)].reset_index(drop=True)
    print(json.dumps({"source_index": source_summary, "selected_frames": int(len(source_index))}, indent=2, default=str))

    preflight = validate_source_frames(source_index, args.raw_frames_root, samples_per_video=3)
    failed = preflight[preflight["status"] != "ok"]
    if not failed.empty:
        raise RuntimeError(f"Source frames are missing or unreadable, for example:\n{failed.head(10).to_string(index=False)}")

    report = {}
    for split in args.splits:
        video_ids = [video_id for video_id, name in split_of.items() if name == split]
        part = source_index[source_index["video_id"].isin(video_ids)].reset_index(drop=True)
        if part.empty:
            continue
        print(f"[{split}] {part['video_id'].nunique()} videos, {len(part)} frames")
        if "frame" in args.backends:
            report[f"{split}_frame"] = build_frame_wds(
                part, raw_frames_root=args.raw_frames_root, output_root=args.output_root, partition=split,
                image_size=args.image_size, jpeg_quality=args.jpeg_quality,
                samples_per_shard=args.frame_samples_per_shard, overwrite=args.overwrite,
            )
        if "context" in args.backends:
            report[f"{split}_context"] = build_context_block_wds(
                part, raw_frames_root=args.raw_frames_root, output_root=args.output_root, partition=split,
                image_size=args.image_size, jpeg_quality=args.jpeg_quality,
                target_block_size=args.target_frames_per_block, blocks_per_shard=args.context_blocks_per_shard,
                overwrite=args.overwrite,
            )
        if not args.skip_audit:
            report[f"{split}_audit"] = audit_wds(args.output_root, partition=split)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
