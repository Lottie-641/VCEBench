"""Build loader-compatible Galar frame and temporal context WebDataset shards.

This module intentionally does not assign train/validation splits. Callers
choose one logical partition name (``all`` by default), and every discovered
numeric ``Labels/<video_id>.csv`` file is processed into that partition.
"""

from __future__ import annotations

from collections import OrderedDict
import csv
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import tarfile
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image


SECTION_NAMES = ["mouth", "esophagus", "stomach", "small_intestine", "colon"]
SECTION_TO_ID = {name: idx for idx, name in enumerate(SECTION_NAMES)}
LESION_COLUMNS = [
    "ulcer",
    "polyp",
    "active bleeding",
    "blood",
    "erythema",
    "erosion",
    "angiectasia",
    "IBD",
    "foreign body",
    "esophagitis",
    "varices",
    "hematin",
    "celiac",
    "cancer",
    "lymphangioectasis",
]
RELATIVE_OFFSETS = np.asarray([-16, -12, -8, -4, 0, 4, 8, 12], dtype=np.int32)
UNLABELED_SECTION_VALUES = {"0", "", "nan", "none"}
SEGMENT_GAP_TOLERANCE = 5

FRAME_MANIFEST_COLUMNS = [
    "split",
    "sample_key",
    "video_id",
    "video_pos",
    "segment_id",
    "segment_pos",
    "frame_idx",
    "y_anom",
    "section_id",
    "section",
    "mode_step",
    "source_tar",
    "source_member",
    "jpeg_bytes",
    "shard_id",
    "tar_path",
]
TARGET_MANIFEST_COLUMNS = [
    "split",
    "video_id",
    "segment_id",
    "block_id",
    "sample_key",
    "target_segment_pos",
    "target_video_pos",
    "target_frame_idx",
    "target_y_anom",
    "target_section_id",
    "target_local_index",
    "context_start_segment_pos",
    "context_end_segment_pos",
    "mode_step",
    "shard_id",
    "tar_path",
]
CONTEXT_MANIFEST_COLUMNS = [
    "split",
    "video_id",
    "segment_id",
    "block_id",
    "sample_key",
    "context_start_segment_pos",
    "context_end_segment_pos",
    "num_context_frames",
    "num_target_frames",
    "left_halo",
    "right_halo",
    "relative_offsets",
    "mode_step",
    "context_bin_bytes",
    "npz_bytes",
    "shard_id",
    "tar_path",
]


def _normalize_section(value: Any) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "small_bowel": "small_intestine",
        "smallintestine": "small_intestine",
    }
    return aliases.get(text, text)


def _mode_positive_step(frame_idx: pd.Series) -> int:
    diffs = pd.to_numeric(frame_idx, errors="raise").astype(np.int64).diff()
    positive = diffs[diffs > 0]
    if positive.empty:
        return 1
    counts = positive.value_counts()
    return int(sorted(counts[counts == counts.max()].index.astype(int))[0])


def _numeric_label_files(labels_root: Path) -> list[Path]:
    files = [path for path in labels_root.glob("*.csv") if path.stem.isdigit()]
    return sorted(files, key=lambda path: int(path.stem))


def _load_corrected_results(
    path: Path,
    *,
    video_ids: set[int] | None = None,
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    pattern = re.compile(r"^(\d+)_(\d+)$")
    for chunk in pd.read_csv(
        path,
        usecols=["filename", "label"],
        dtype={"filename": "string", "label": "string"},
        chunksize=500_000,
    ):
        parsed = chunk["filename"].str.extract(pattern)
        valid = parsed.notna().all(axis=1)
        if video_ids is not None:
            parsed_video = pd.to_numeric(parsed[0], errors="coerce")
            valid &= parsed_video.isin(video_ids)
        if not bool(valid.any()):
            continue
        labels = chunk.loc[valid, "label"].str.strip().str.lower()
        bad = ~labels.isin(["normal", "anomaly"])
        if bool(bad.any()):
            examples = labels[bad].drop_duplicates().head(5).tolist()
            raise ValueError(f"Unsupported corrected labels in {path}: {examples}")
        chunks.append(
            pd.DataFrame(
                {
                    "video_id": parsed.loc[valid, 0].astype(np.int32),
                    "frame_idx": parsed.loc[valid, 1].astype(np.int32),
                    "corrected_y_anom": (labels == "anomaly").astype(np.int8),
                }
            )
        )
    if not chunks:
        raise ValueError(f"No parseable corrected labels found in {path}")
    out = pd.concat(chunks, ignore_index=True)
    duplicates = out.duplicated(["video_id", "frame_idx"], keep=False)
    if bool(duplicates.any()):
        sample = out.loc[duplicates, ["video_id", "frame_idx"]].head(5).to_dict("records")
        raise ValueError(f"Duplicate corrected label keys in {path}: {sample}")
    return out


def load_source_index(
    labels_root: str | Path,
    *,
    corrected_results_csv: str | Path | None = None,
    max_videos: int | None = None,
    max_frames_per_video: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create one all-video sampled-frame index from original Galar labels."""

    labels_root = Path(labels_root).resolve()
    files = _numeric_label_files(labels_root)
    if max_videos is not None:
        files = files[: int(max_videos)]
    if not files:
        raise FileNotFoundError(f"No numeric <video_id>.csv files under {labels_root}")

    per_video: list[pd.DataFrame] = []
    for path in files:
        video_id = int(path.stem)
        raw = pd.read_csv(path)
        required = {"frame", "section"}
        missing = sorted(required.difference(raw.columns))
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")

        keep_columns = ["frame", "section"] + [col for col in LESION_COLUMNS if col in raw.columns]
        frame = raw[keep_columns].copy()
        frame["frame_idx"] = pd.to_numeric(frame.pop("frame"), errors="raise").astype(np.int32)
        frame = frame.sort_values("frame_idx", kind="stable").drop_duplicates("frame_idx", keep="last")

        # A frame without a section annotation (Galar marks it "0"; this affects one frame, the
        # first frame of video 6) takes the section of the nearest annotated frame of its video.
        section = frame["section"].map(_normalize_section)
        section = section.where(~section.isin(UNLABELED_SECTION_VALUES)).ffill().bfill()
        unknown = sorted(set(section.dropna().unique()) - set(SECTION_TO_ID))
        if unknown or bool(section.isna().any()):
            raise ValueError(f"{path} contains unsupported sections: {unknown or 'no annotated frame'}")
        frame["section"] = section

        if max_frames_per_video is not None:
            frame = frame.head(int(max_frames_per_video))
        frame = frame.reset_index(drop=True)
        section = frame["section"]

        lesion_columns = [col for col in LESION_COLUMNS if col in frame.columns]
        if lesion_columns:
            lesion_values = frame[lesion_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
            raw_y_anom = (lesion_values.max(axis=1) > 0).astype(np.int8)
        else:
            raw_y_anom = pd.Series(np.zeros(len(frame), dtype=np.int8), index=frame.index)

        mode_step = _mode_positive_step(frame["frame_idx"])
        diffs = frame["frame_idx"].astype(np.int64).diff()
        # A continuity segment ends where frames are missing. Gaps of up to SEGMENT_GAP_TOLERANCE
        # frame indices beyond the sampling step are bridged, which reproduces the 93 segments of
        # the released GalarPack; temporal context never crosses a segment boundary.
        segment_start = diffs.isna() | (diffs > mode_step + SEGMENT_GAP_TOLERANCE)
        segment_id = segment_start.cumsum().astype(np.int32) - 1

        out = pd.DataFrame(
            {
                "video_id": np.int32(video_id),
                "video_pos": np.arange(len(frame), dtype=np.int32),
                "frame_idx": frame["frame_idx"].astype(np.int32),
                "raw_y_anom": raw_y_anom.astype(np.int8),
                "section": section.astype(str),
                "section_id": section.map(SECTION_TO_ID).astype(np.int8),
                "mode_step": np.int32(mode_step),
                "segment_id": segment_id,
            }
        )
        out["segment_pos"] = out.groupby("segment_id", sort=False).cumcount().astype(np.int32)
        out["sample_key"] = [
            f"v{video_id:06d}_p{int(video_pos):08d}" for video_pos in out["video_pos"]
        ]
        out["source_member"] = [f"frame_{int(idx):06d}.PNG" for idx in out["frame_idx"]]
        per_video.append(out)

    index = pd.concat(per_video, ignore_index=True)
    correction_path = Path(corrected_results_csv).resolve() if corrected_results_csv else None
    if correction_path is not None and correction_path.exists():
        corrected = _load_corrected_results(
            correction_path,
            video_ids=set(int(value) for value in index["video_id"].unique()),
        )
        index = index.merge(corrected, on=["video_id", "frame_idx"], how="left", validate="one_to_one")
        index["y_anom"] = index["corrected_y_anom"].fillna(index["raw_y_anom"]).astype(np.int8)
        corrected_coverage = float(index["corrected_y_anom"].notna().mean())
        corrected_count = int(index["corrected_y_anom"].notna().sum())
        index = index.drop(columns=["corrected_y_anom"])
        anomaly_source = "galar_results.label with raw-lesion fallback"
    else:
        index["y_anom"] = index["raw_y_anom"].astype(np.int8)
        corrected_coverage = 0.0
        corrected_count = 0
        anomaly_source = "OR over lesion columns"

    index = index.sort_values(["video_id", "video_pos"], kind="stable").reset_index(drop=True)
    duplicate_keys = int(index.duplicated(["video_id", "frame_idx"]).sum())
    if duplicate_keys:
        raise ValueError(f"Source index contains {duplicate_keys} duplicate video/frame keys")

    summary = {
        "num_videos": int(index["video_id"].nunique()),
        "num_frames": int(len(index)),
        "num_segments": int(index.groupby(["video_id", "segment_id"]).ngroups),
        "positive_frames": int(index["y_anom"].sum()),
        "positive_rate": float(index["y_anom"].mean()),
        "anomaly_label_source": anomaly_source,
        "corrected_label_matches": corrected_count,
        "corrected_label_coverage": corrected_coverage,
    }
    return index, summary


def _resolve_source_frame(raw_frames_root: Path, video_id: int, frame_idx: int) -> Path:
    video_names = [str(video_id), f"{video_id:02d}", f"{video_id:06d}"]
    frame_names = [
        f"frame_{frame_idx:06d}.PNG",
        f"frame_{frame_idx:06d}.png",
        f"frame_{frame_idx:06d}.JPG",
        f"frame_{frame_idx:06d}.jpg",
        f"frame_{frame_idx:06d}.JPEG",
        f"frame_{frame_idx:06d}.jpeg",
    ]
    for video_name in video_names:
        for frame_name in frame_names:
            candidate = raw_frames_root / video_name / frame_name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"Cannot find video={video_id} frame={frame_idx} under {raw_frames_root}"
    )


def validate_source_frames(
    source_index: pd.DataFrame,
    raw_frames_root: str | Path,
    *,
    samples_per_video: int = 3,
) -> pd.DataFrame:
    """Bounded existence and image-decode check before a full build."""

    raw_frames_root = Path(raw_frames_root).resolve()
    rows: list[dict[str, Any]] = []
    for video_id, group in source_index.groupby("video_id", sort=True):
        count = min(int(samples_per_video), len(group))
        positions = np.unique(np.linspace(0, len(group) - 1, num=count, dtype=int))
        for pos in positions:
            row = group.iloc[int(pos)]
            record: dict[str, Any] = {
                "video_id": int(video_id),
                "frame_idx": int(row["frame_idx"]),
                "status": "ok",
                "path": "",
                "source_size": "",
            }
            try:
                path = _resolve_source_frame(raw_frames_root, int(video_id), int(row["frame_idx"]))
                with Image.open(path) as image:
                    image.verify()
                    record["source_size"] = f"{image.size[0]}x{image.size[1]}"
                record["path"] = str(path)
            except Exception as exc:
                record["status"] = f"{type(exc).__name__}: {exc}"
            rows.append(record)
    return pd.DataFrame(rows)


def _add_bytes(handle: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o644
    handle.addfile(info, BytesIO(payload))


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _jpeg_bytes(path: Path, image_size: int, jpeg_quality: int) -> bytes:
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if rgb.size != (int(image_size), int(image_size)):
            rgb = rgb.resize((int(image_size), int(image_size)), resample=resampling)
        buffer = BytesIO()
        rgb.save(
            buffer,
            format="JPEG",
            quality=int(jpeg_quality),
            subsampling=2,
            optimize=False,
            progressive=False,
        )
    return buffer.getvalue()


def _write_csv_atomic(path: Path, rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _combine_csv_parts(parts: Sequence[Path], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as destination:
        wrote_header = False
        for part in parts:
            with part.open("r", encoding="utf-8", newline="") as source:
                header = source.readline()
                if not wrote_header:
                    destination.write(header)
                    wrote_header = True
                shutil.copyfileobj(source, destination)
    os.replace(temporary, output_path)


def build_frame_wds(
    source_index: pd.DataFrame,
    *,
    raw_frames_root: str | Path,
    output_root: str | Path,
    partition: str = "all",
    image_size: int = 224,
    jpeg_quality: int = 90,
    samples_per_shard: int = 4096,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build ``frame_wds/<partition>`` and its frame manifest."""

    raw_frames_root = Path(raw_frames_root).resolve()
    output_root = Path(output_root).resolve()
    frame_root = output_root / "frame_wds" / partition
    metadata_root = output_root / "metadata"
    parts_root = metadata_root / f"{partition}_frame_manifest_parts"
    frame_root.mkdir(parents=True, exist_ok=True)
    parts_root.mkdir(parents=True, exist_ok=True)

    total_shards = int(math.ceil(len(source_index) / int(samples_per_shard)))
    for shard_id in range(total_shards):
        start = shard_id * int(samples_per_shard)
        stop = min(len(source_index), start + int(samples_per_shard))
        shard_rows = source_index.iloc[start:stop]
        tar_path = frame_root / f"galar-frame-{partition}-{shard_id:06d}.tar"
        part_path = parts_root / f"frame-{shard_id:06d}.csv"
        if tar_path.exists() and part_path.exists() and not overwrite:
            print(f"[frame {shard_id + 1}/{total_shards}] complete; skipping")
            continue

        temporary_tar = tar_path.with_suffix(".tar.partial")
        if temporary_tar.exists():
            temporary_tar.unlink()
        manifest_rows: list[dict[str, Any]] = []
        with tarfile.open(temporary_tar, mode="w") as archive:
            for row in shard_rows.to_dict("records"):
                source_path = _resolve_source_frame(
                    raw_frames_root,
                    int(row["video_id"]),
                    int(row["frame_idx"]),
                )
                jpeg = _jpeg_bytes(source_path, image_size=image_size, jpeg_quality=jpeg_quality)
                frame_meta = np.asarray(
                    [
                        int(row["y_anom"]),
                        int(row["section_id"]),
                        int(row["video_id"]),
                        int(row["video_pos"]),
                        int(row["frame_idx"]),
                        int(row["mode_step"]),
                        int(row["segment_id"]),
                        int(row["segment_pos"]),
                    ],
                    dtype=np.int32,
                )
                sample_key = str(row["sample_key"])
                _add_bytes(archive, f"{sample_key}.jpg", jpeg)
                _add_bytes(archive, f"{sample_key}.npy", _npy_bytes(frame_meta))
                manifest_rows.append(
                    {
                        "split": partition,
                        "sample_key": sample_key,
                        "video_id": int(row["video_id"]),
                        "video_pos": int(row["video_pos"]),
                        "segment_id": int(row["segment_id"]),
                        "segment_pos": int(row["segment_pos"]),
                        "frame_idx": int(row["frame_idx"]),
                        "y_anom": int(row["y_anom"]),
                        "section_id": int(row["section_id"]),
                        "section": str(row["section"]),
                        "mode_step": int(row["mode_step"]),
                        "source_tar": str(source_path.parent),
                        "source_member": source_path.name,
                        "jpeg_bytes": len(jpeg),
                        "shard_id": shard_id,
                        "tar_path": str(tar_path),
                    }
                )
        os.replace(temporary_tar, tar_path)
        _write_csv_atomic(part_path, manifest_rows, FRAME_MANIFEST_COLUMNS)
        print(f"[frame {shard_id + 1}/{total_shards}] wrote {len(manifest_rows)} samples")

    part_paths = [parts_root / f"frame-{idx:06d}.csv" for idx in range(total_shards)]
    missing_parts = [str(path) for path in part_paths if not path.exists()]
    if missing_parts:
        raise RuntimeError(f"Missing frame manifest parts: {missing_parts[:5]}")
    manifest_path = metadata_root / f"{partition}_frame_manifest.csv"
    _combine_csv_parts(part_paths, manifest_path)
    return {
        "frame_manifest": str(manifest_path),
        "frame_root": str(frame_root),
        "num_frames": int(len(source_index)),
        "num_shards": total_shards,
    }


class _SourceJpegCache:
    """Bounded LRU cache for independently encoded source frames."""

    def __init__(
        self,
        *,
        raw_frames_root: Path,
        image_size: int,
        jpeg_quality: int,
        max_items: int,
    ) -> None:
        self.raw_frames_root = raw_frames_root
        self.image_size = int(image_size)
        self.jpeg_quality = int(jpeg_quality)
        self.max_items = max(1, int(max_items))
        self.payloads: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self.hits = 0
        self.encoded = 0

    def read(self, video_id: int, frame_idx: int) -> bytes:
        key = (int(video_id), int(frame_idx))
        payload = self.payloads.pop(key, None)
        if payload is None:
            source_path = _resolve_source_frame(
                self.raw_frames_root,
                video_id=key[0],
                frame_idx=key[1],
            )
            payload = _jpeg_bytes(
                source_path,
                image_size=self.image_size,
                jpeg_quality=self.jpeg_quality,
            )
            self.encoded += 1
        else:
            self.hits += 1
        self.payloads[key] = payload
        while len(self.payloads) > self.max_items:
            self.payloads.popitem(last=False)
        return payload


def _context_specs(source_index: pd.DataFrame, target_block_size: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for (video_id, segment_id), segment in source_index.groupby(
        ["video_id", "segment_id"], sort=True
    ):
        segment = segment.sort_values("segment_pos", kind="stable").reset_index(drop=True)
        expected = np.arange(len(segment), dtype=np.int64)
        if not np.array_equal(segment["segment_pos"].to_numpy(dtype=np.int64), expected):
            raise ValueError(f"Non-contiguous segment_pos for video={video_id}, segment={segment_id}")
        for target_start in range(0, len(segment), int(target_block_size)):
            target_stop = min(len(segment), target_start + int(target_block_size))
            specs.append(
                {
                    "video_id": int(video_id),
                    "segment_id": int(segment_id),
                    "block_id": int(target_start // int(target_block_size)),
                    "segment": segment,
                    "target_start": target_start,
                    "target_stop": target_stop,
                }
            )
    return specs


def build_context_block_wds(
    source_index: pd.DataFrame,
    *,
    raw_frames_root: str | Path,
    output_root: str | Path,
    partition: str = "all",
    image_size: int = 224,
    jpeg_quality: int = 90,
    relative_offsets: Sequence[int] = tuple(int(x) for x in RELATIVE_OFFSETS),
    target_block_size: int = 256,
    blocks_per_shard: int = 32,
    overwrite: bool = False,
    max_cached_source_frames: int | None = None,
) -> dict[str, Any]:
    """Build context blocks directly from the source index and raw frames.

    This path is intentionally independent of ``frame_wds``. It preserves the
    existing context tar members and manifest schemas while using the same JPEG
    preprocessing helper as :func:`build_frame_wds`.
    """

    raw_frames_root = Path(raw_frames_root).resolve()
    output_root = Path(output_root).resolve()
    required = {
        "video_id",
        "video_pos",
        "segment_id",
        "segment_pos",
        "frame_idx",
        "y_anom",
        "section_id",
        "mode_step",
    }
    missing = sorted(required.difference(source_index.columns))
    if missing:
        raise ValueError(f"source_index is missing columns: {missing}")
    if source_index.empty:
        raise ValueError("source_index must contain at least one frame")

    offsets = np.asarray(list(relative_offsets), dtype=np.int32)
    if offsets.ndim != 1 or offsets.size == 0 or 0 not in offsets:
        raise ValueError("relative_offsets must be a non-empty 1D sequence containing 0")
    left_halo = int(max(0, -int(offsets.min())))
    right_halo = int(max(0, int(offsets.max())))
    specs = _context_specs(source_index, target_block_size=int(target_block_size))
    cache_size = (
        int(max_cached_source_frames)
        if max_cached_source_frames is not None
        else int(target_block_size) + left_halo + right_halo
    )
    if cache_size <= 0:
        raise ValueError("max_cached_source_frames must be positive")

    context_root = output_root / "context_block_wds" / partition
    metadata_root = output_root / "metadata"
    target_parts_root = metadata_root / f"{partition}_target_manifest_parts"
    block_parts_root = metadata_root / f"{partition}_context_block_manifest_parts"
    context_root.mkdir(parents=True, exist_ok=True)
    target_parts_root.mkdir(parents=True, exist_ok=True)
    block_parts_root.mkdir(parents=True, exist_ok=True)

    total_shards = int(math.ceil(len(specs) / int(blocks_per_shard)))
    source_cache = _SourceJpegCache(
        raw_frames_root=raw_frames_root,
        image_size=image_size,
        jpeg_quality=jpeg_quality,
        max_items=cache_size,
    )
    for shard_id in range(total_shards):
        start = shard_id * int(blocks_per_shard)
        stop = min(len(specs), start + int(blocks_per_shard))
        shard_specs = specs[start:stop]
        tar_path = context_root / f"galar-context-{partition}-{shard_id:06d}.tar"
        target_part = target_parts_root / f"target-{shard_id:06d}.csv"
        block_part = block_parts_root / f"context-{shard_id:06d}.csv"
        if tar_path.exists() and target_part.exists() and block_part.exists() and not overwrite:
            print(f"[context {shard_id + 1}/{total_shards}] complete; skipping")
            continue

        temporary_tar = tar_path.with_suffix(".tar.partial")
        if temporary_tar.exists():
            temporary_tar.unlink()
        target_rows: list[dict[str, Any]] = []
        block_rows: list[dict[str, Any]] = []
        with tarfile.open(temporary_tar, mode="w") as archive:
            for spec in shard_specs:
                segment = spec["segment"]
                target_start = int(spec["target_start"])
                target_stop = int(spec["target_stop"])
                context_start = max(0, target_start - left_halo)
                context_stop = min(len(segment), target_stop + right_halo)
                context = segment.iloc[context_start:context_stop].reset_index(drop=True)
                targets = segment.iloc[target_start:target_stop].reset_index(drop=True)
                sample_key = (
                    f"v{int(spec['video_id']):06d}_s{int(spec['segment_id']):04d}"
                    f"_b{int(spec['block_id']):08d}"
                )

                jpeg_parts = [
                    source_cache.read(int(spec["video_id"]), int(row["frame_idx"]))
                    for row in context.to_dict("records")
                ]
                jpeg_offsets = np.zeros(len(jpeg_parts) + 1, dtype=np.int64)
                if jpeg_parts:
                    jpeg_offsets[1:] = np.cumsum(
                        np.asarray([len(payload) for payload in jpeg_parts], dtype=np.int64)
                    )
                bin_payload = b"".join(jpeg_parts)

                target_local_index = (
                    targets["segment_pos"].to_numpy(dtype=np.int32) - int(context_start)
                ).astype(np.int32)
                arrays = {
                    "jpeg_offsets": jpeg_offsets,
                    "context_segment_pos": context["segment_pos"].to_numpy(dtype=np.int32),
                    "context_video_pos": context["video_pos"].to_numpy(dtype=np.int32),
                    "context_frame_idx": context["frame_idx"].to_numpy(dtype=np.int32),
                    "context_y_anom": context["y_anom"].to_numpy(dtype=np.int32),
                    "context_section_id": context["section_id"].to_numpy(dtype=np.int32),
                    "target_segment_pos": targets["segment_pos"].to_numpy(dtype=np.int32),
                    "target_video_pos": targets["video_pos"].to_numpy(dtype=np.int32),
                    "target_frame_idx": targets["frame_idx"].to_numpy(dtype=np.int32),
                    "target_y_anom": targets["y_anom"].to_numpy(dtype=np.int32),
                    "target_section_id": targets["section_id"].to_numpy(dtype=np.int32),
                    "target_local_index": target_local_index,
                    "relative_offsets": offsets.astype(np.int32),
                    "mode_step": np.asarray([int(segment["mode_step"].iloc[0])], dtype=np.int32),
                }
                npz_buffer = BytesIO()
                np.savez(npz_buffer, **arrays)
                npz_payload = npz_buffer.getvalue()
                metadata = {
                    "split": partition,
                    "video_id": int(spec["video_id"]),
                    "segment_id": int(spec["segment_id"]),
                    "block_id": int(spec["block_id"]),
                    "sample_key": sample_key,
                    "context_start_segment_pos": int(context["segment_pos"].iloc[0]),
                    "context_end_segment_pos": int(context["segment_pos"].iloc[-1]),
                    "num_context_frames": int(len(context)),
                    "num_target_frames": int(len(targets)),
                    "left_halo": left_halo,
                    "right_halo": right_halo,
                    "relative_offsets": [int(value) for value in offsets],
                    "mode_step": int(segment["mode_step"].iloc[0]),
                }
                json_payload = json.dumps(metadata, indent=2).encode("utf-8")
                _add_bytes(archive, f"{sample_key}.bin", bin_payload)
                _add_bytes(archive, f"{sample_key}.npz", npz_payload)
                _add_bytes(archive, f"{sample_key}.json", json_payload)

                for target, local_index in zip(targets.to_dict("records"), target_local_index):
                    target_rows.append(
                        {
                            "split": partition,
                            "video_id": int(spec["video_id"]),
                            "segment_id": int(spec["segment_id"]),
                            "block_id": int(spec["block_id"]),
                            "sample_key": sample_key,
                            "target_segment_pos": int(target["segment_pos"]),
                            "target_video_pos": int(target["video_pos"]),
                            "target_frame_idx": int(target["frame_idx"]),
                            "target_y_anom": int(target["y_anom"]),
                            "target_section_id": int(target["section_id"]),
                            "target_local_index": int(local_index),
                            "context_start_segment_pos": metadata[
                                "context_start_segment_pos"
                            ],
                            "context_end_segment_pos": metadata["context_end_segment_pos"],
                            "mode_step": metadata["mode_step"],
                            "shard_id": shard_id,
                            "tar_path": str(tar_path),
                        }
                    )
                block_rows.append(
                    {
                        **metadata,
                        "relative_offsets": json.dumps(metadata["relative_offsets"]),
                        "context_bin_bytes": len(bin_payload),
                        "npz_bytes": len(npz_payload),
                        "shard_id": shard_id,
                        "tar_path": str(tar_path),
                    }
                )
        os.replace(temporary_tar, tar_path)
        _write_csv_atomic(target_part, target_rows, TARGET_MANIFEST_COLUMNS)
        _write_csv_atomic(block_part, block_rows, CONTEXT_MANIFEST_COLUMNS)
        print(
            f"[context {shard_id + 1}/{total_shards}] "
            f"wrote {len(block_rows)} blocks / {len(target_rows)} targets"
        )

    target_parts = [target_parts_root / f"target-{idx:06d}.csv" for idx in range(total_shards)]
    block_parts = [block_parts_root / f"context-{idx:06d}.csv" for idx in range(total_shards)]
    missing_parts = [str(path) for path in target_parts + block_parts if not path.exists()]
    if missing_parts:
        raise RuntimeError(f"Missing context manifest parts: {missing_parts[:5]}")

    target_manifest = metadata_root / f"{partition}_target_manifest.csv"
    block_manifest = metadata_root / f"{partition}_context_block_manifest.csv"
    _combine_csv_parts(target_parts, target_manifest)
    _combine_csv_parts(block_parts, block_manifest)
    return {
        "target_manifest": str(target_manifest),
        "context_block_manifest": str(block_manifest),
        "context_root": str(context_root),
        "num_targets": int(len(source_index)),
        "num_blocks": int(len(specs)),
        "num_shards": total_shards,
        "relative_offsets": [int(value) for value in offsets],
        "source_mode": "raw_frames_independent",
        "image_size": int(image_size),
        "jpeg_quality": int(jpeg_quality),
        "source_frames_encoded": int(source_cache.encoded),
        "source_jpeg_cache_hits": int(source_cache.hits),
        "source_jpeg_cache_capacity": int(cache_size),
    }


def audit_wds(
    output_root: str | Path,
    *,
    partition: str = "all",
) -> dict[str, Any]:
    """Audit either generated backend independently, or cross-check both."""

    output_root = Path(output_root).resolve()
    metadata_root = output_root / "metadata"
    frame_manifest_path = metadata_root / f"{partition}_frame_manifest.csv"
    target_manifest_path = metadata_root / f"{partition}_target_manifest.csv"
    block_manifest_path = metadata_root / f"{partition}_context_block_manifest.csv"
    frame_available = frame_manifest_path.exists()
    target_available = target_manifest_path.exists()
    block_available = block_manifest_path.exists()
    if target_available != block_available:
        missing_context = block_manifest_path if target_available else target_manifest_path
        raise FileNotFoundError(f"Incomplete context manifests; missing {missing_context}")
    context_available = target_available and block_available
    if not frame_available and not context_available:
        raise FileNotFoundError(
            f"No complete {partition!r} frame or context manifests under {metadata_root}"
        )

    frame_manifest: pd.DataFrame | None = None
    targets: pd.DataFrame | None = None
    blocks: pd.DataFrame | None = None
    image_size: tuple[int, int] | None = None
    frame_meta: np.ndarray | None = None
    metadata: dict[str, Any] | None = None
    arrays: dict[str, np.ndarray] = {}

    if frame_available:
        frame_manifest = pd.read_csv(frame_manifest_path)
        if frame_manifest.empty:
            raise AssertionError("Frame manifest is empty")
        if frame_manifest.duplicated(["video_id", "frame_idx"]).any():
            raise AssertionError("Duplicate video/frame keys in frame manifest")

        first_frame = frame_manifest.iloc[0]
        with tarfile.open(first_frame["tar_path"], mode="r:") as archive:
            jpg = archive.extractfile(f"{first_frame['sample_key']}.jpg")
            npy = archive.extractfile(f"{first_frame['sample_key']}.npy")
            if jpg is None or npy is None:
                raise AssertionError("First frame sample is incomplete")
            jpg_bytes = jpg.read()
            frame_meta = np.load(BytesIO(npy.read()), allow_pickle=False)
        with Image.open(BytesIO(jpg_bytes)) as image:
            image_size = tuple(int(value) for value in image.size)
        if frame_meta.shape != (8,) or frame_meta.dtype != np.int32:
            raise AssertionError(
                f"Unexpected frame metadata: {frame_meta.dtype} {frame_meta.shape}"
            )

    if context_available:
        targets = pd.read_csv(target_manifest_path)
        blocks = pd.read_csv(block_manifest_path)
        if targets.empty or blocks.empty:
            raise AssertionError("Context target or block manifest is empty")
        if targets.duplicated(["video_id", "target_frame_idx"]).any():
            raise AssertionError("Duplicate video/target-frame keys in target manifest")

        first_block = blocks.iloc[0]
        with tarfile.open(first_block["tar_path"], mode="r:") as archive:
            key = str(first_block["sample_key"])
            bin_member = archive.extractfile(f"{key}.bin")
            npz_member = archive.extractfile(f"{key}.npz")
            json_member = archive.extractfile(f"{key}.json")
            if bin_member is None or npz_member is None or json_member is None:
                raise AssertionError("First context block is incomplete")
            bin_payload = bin_member.read()
            with np.load(BytesIO(npz_member.read()), allow_pickle=False) as npz:
                arrays = {name: np.asarray(npz[name]) for name in npz.files}
            metadata = json.loads(json_member.read().decode("utf-8"))

        expected_npz_keys = {
            "jpeg_offsets",
            "context_segment_pos",
            "context_video_pos",
            "context_frame_idx",
            "context_y_anom",
            "context_section_id",
            "target_segment_pos",
            "target_video_pos",
            "target_frame_idx",
            "target_y_anom",
            "target_section_id",
            "target_local_index",
            "relative_offsets",
            "mode_step",
        }
        missing_npz = sorted(expected_npz_keys.difference(arrays))
        if missing_npz:
            raise AssertionError(f"First context NPZ is missing: {missing_npz}")

        offsets = arrays["jpeg_offsets"].astype(np.int64)
        if (
            offsets[0] != 0
            or offsets[-1] != len(bin_payload)
            or np.any(np.diff(offsets) <= 0)
        ):
            raise AssertionError("Invalid JPEG offsets in first context block")
        for start, stop in zip(offsets[:-1], offsets[1:]):
            with Image.open(BytesIO(bin_payload[int(start) : int(stop)])) as image:
                image.verify()

    if frame_manifest is not None and targets is not None:
        frame_keys = frame_manifest[
            ["video_id", "frame_idx", "y_anom", "section_id"]
        ].rename(
            columns={
                "frame_idx": "target_frame_idx",
                "y_anom": "target_y_anom",
                "section_id": "target_section_id",
            }
        )
        target_keys = targets[
            ["video_id", "target_frame_idx", "target_y_anom", "target_section_id"]
        ]
        coverage = frame_keys.merge(
            target_keys,
            on=[
                "video_id",
                "target_frame_idx",
                "target_y_anom",
                "target_section_id",
            ],
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        if not bool((coverage["_merge"] == "both").all()):
            counts = coverage["_merge"].value_counts().to_dict()
            raise AssertionError(f"Frame/context target coverage mismatch: {counts}")

    return {
        "status": "ok",
        "partition": partition,
        "frame_wds": "ok" if frame_manifest is not None else "not present",
        "context_block_wds": "ok" if targets is not None else "not present",
        "cross_backend_coverage": (
            "ok" if frame_manifest is not None and targets is not None else "not applicable"
        ),
        "num_frames": int(len(frame_manifest)) if frame_manifest is not None else 0,
        "num_targets": int(len(targets)) if targets is not None else 0,
        "num_context_blocks": int(len(blocks)) if blocks is not None else 0,
        "num_frame_shards": (
            int(frame_manifest["shard_id"].nunique()) if frame_manifest is not None else 0
        ),
        "num_context_shards": int(blocks["shard_id"].nunique()) if blocks is not None else 0,
        "first_frame_image_size": image_size,
        "first_frame_metadata": (
            [int(value) for value in frame_meta.tolist()] if frame_meta is not None else None
        ),
        "first_context_metadata": metadata,
        "first_context_npz_keys": sorted(arrays) if arrays else None,
    }
