"""Shared data/row helpers for evaluation scripts."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Tuple

import numpy as np

from vcebench.utils.train_common import sample_get, scalar_to_int


def sample_metainfo(sample: Any) -> Dict[str, Any]:
    if sample is None:
        return {}

    meta = getattr(sample, "metainfo", None)
    if isinstance(meta, dict):
        return meta

    to_dict = getattr(sample, "to_dict", None)
    if callable(to_dict):
        maybe = to_dict()
        if isinstance(maybe, dict):
            inner = maybe.get("metainfo")
            if isinstance(inner, dict):
                return inner

    return {}


def extract_img_path(*samples: Any) -> Optional[str]:
    keys = ("img_path", "img_filepath", "filename", "file_path", "path")
    for sample in samples:
        for key in keys:
            value = sample_get(sample, key)
            if isinstance(value, str) and value:
                return value

        meta = sample_metainfo(sample)
        for key in keys:
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value

    return None


def extract_frame_dir(*samples: Any) -> Optional[str]:
    keys = ("frame_dir", "frame_path", "filename", "img_path", "sample_id")
    for sample in samples:
        for key in keys:
            value = sample_get(sample, key)
            if isinstance(value, str) and value:
                return value

        meta = sample_metainfo(sample)
        for key in keys:
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value

    return None


def extract_gt_label(*samples: Any, include_meta: bool = True) -> Optional[int]:
    for sample in samples:
        for key in ("gt_label", "label"):
            casted = scalar_to_int(sample_get(sample, key))
            if casted is not None:
                return casted

        if include_meta:
            meta = sample_metainfo(sample)
            for key in ("gt_label", "label"):
                casted = scalar_to_int(meta.get(key))
                if casted is not None:
                    return casted

    return None


def normalize_rel_path(path_value: str, data_root: Optional[Path]) -> str:
    raw = str(path_value).replace("\\", "/")
    candidate = Path(raw)

    if data_root is not None:
        try:
            resolved = candidate.resolve()
            rel = resolved.relative_to(data_root.resolve())
            return rel.as_posix()
        except Exception:
            pass

    return raw


def load_ann_label_map(ann_file: Path) -> Tuple[Dict[str, int], DefaultDict[str, List[str]]]:
    if not ann_file.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_file}")

    rel_to_label: Dict[str, int] = {}
    basename_to_rel: DefaultDict[str, List[str]] = defaultdict(list)

    with ann_file.open("r", encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.rsplit(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid annotation format in {ann_file}:{line_num}. "
                    "Expected '<rel_path> <label_id>'."
                )

            rel_path = parts[0].replace("\\", "/")
            label_token = parts[1]
            try:
                label = int(label_token)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid label id in {ann_file}:{line_num}: '{label_token}'"
                ) from exc

            prev = rel_to_label.get(rel_path)
            if prev is not None and prev != label:
                raise ValueError(
                    f"Conflicting labels for {rel_path}: {prev} vs {label} in {ann_file}"
                )

            rel_to_label[rel_path] = label
            basename_to_rel[Path(rel_path).name].append(rel_path)

    if not rel_to_label:
        raise ValueError(f"No valid entries found in annotation file: {ann_file}")

    return rel_to_label, basename_to_rel


def load_rawframe_ann_label_map(
    ann_file: Path,
) -> Tuple[Dict[str, int], DefaultDict[str, List[str]], List[Tuple[str, int]]]:
    if not ann_file.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_file}")

    rel_to_label: Dict[str, int] = {}
    basename_to_rel: DefaultDict[str, List[str]] = defaultdict(list)
    ordered_entries: List[Tuple[str, int]] = []

    with ann_file.open("r", encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 3:
                raise ValueError(
                    f"Invalid rawframe annotation in {ann_file}:{line_num}. "
                    "Expected '<frame_dir> <total_frames> <label>'."
                )

            frame_dir = parts[0].replace("\\", "/")
            label_token = parts[2]
            try:
                label = int(label_token)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid label id in {ann_file}:{line_num}: '{label_token}'"
                ) from exc

            rel_to_label[frame_dir] = label
            basename_to_rel[Path(frame_dir).name].append(frame_dir)
            ordered_entries.append((frame_dir, label))

    if not rel_to_label:
        raise ValueError(f"No valid entries found in annotation file: {ann_file}")

    return rel_to_label, basename_to_rel, ordered_entries


def gather_prediction_rows_across_ranks(local_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from mmengine.dist import all_gather_object, is_main_process

    gathered = all_gather_object(local_rows)
    if not is_main_process():
        return []

    merged: List[Dict[str, Any]] = []
    for rows in gathered:
        if rows:
            merged.extend(rows)
    return merged


def to_float_vector(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        vec = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        return None
    if vec.size == 0:
        return None
    return vec
