"""Anchor-based dataset for the pathology_coarse_mvp task."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from vcebench.utils.galar_schema import extract_frame_number_from_name, normalize_label_name, normalize_study_id
from vcebench.utils.galar_tar_io import (
    GalarTarArchiveCache,
    build_galar_tar_member_path,
    parse_galar_tar_member_path,
    resolve_galar_tar_path,
)

try:
    from mmaction.registry import DATASETS as MMACTION_DATASETS
    from mmaction.structures import ActionDataSample
except Exception:  # pragma: no cover - optional dependency.
    MMACTION_DATASETS = None
    ActionDataSample = None


DEFAULT_TARGET_COLUMNS = ["y_blood_related", "y_nonblood"]
SOURCE_COLUMNS = ["blood", "active_bleeding", "angiectasia", "erosion", "erythema", "polyp", "ulcer"]
TARGET_COLUMNS = list(DEFAULT_TARGET_COLUMNS)
REQUIRED_COLUMNS = ["path", "video_id", "frame_idx", *SOURCE_COLUMNS, *DEFAULT_TARGET_COLUMNS, "y_abnormal_any", "pool"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LOGGER = logging.getLogger(__name__)


def _optional_str(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _register_dataset(cls):
    if MMACTION_DATASETS is not None:
        MMACTION_DATASETS.register_module(force=True)(cls)
    return cls


@_register_dataset
class PathologyCoarseAnchorDataset(torch.utils.data.Dataset):
    """Read pathology_coarse_mvp anchor CSVs as target-frame images or centered clips.

    For direct frame folders, clips are sampled from the sorted files in
    `frames_root/<video_id>`. For tar-backed anchors, clips fall back to the
    sorted anchor rows available in the CSV, preserving tar compatibility.
    """

    def __init__(
        self,
        anchor_csv: str | Path | pd.DataFrame,
        *,
        frames_root: str | Path | None = None,
        full_frame_index_csv: str | Path | pd.DataFrame | None = None,
        mode: str = "image",
        clip_len: int = 8,
        temporal_stride: int = 1,
        clip_order: str = "normal",
        transform=None,
        split: str = "train",
        image_size: int = 224,
        resize_short: int = 256,
        pre_resized_input: bool = False,
        input_already_image_size: bool | str | None = None,
        normalize: bool = True,
        mean: List[float] | None = None,
        std: List[float] | None = None,
        target_columns: List[str] | Tuple[str, ...] | None = None,
        task_type: str = "multilabel",
        class_column: str = "section_class",
        output_mode: str = "benchmark",
        max_open_archives: int = 16,
    ) -> None:
        self.anchor_csv = anchor_csv
        self.frames_root = Path(frames_root).resolve() if frames_root is not None else None
        self.mode = str(mode).strip().lower()
        self.clip_len = int(clip_len)
        self.temporal_stride = int(temporal_stride)
        self.clip_order = str(clip_order).strip().lower()
        self.split = str(split).strip().lower()
        self.image_size = int(image_size)
        self.resize_short = int(resize_short)
        self.pre_resized_input = bool(pre_resized_input)
        self.input_already_image_size = self._parse_input_size_flag(input_already_image_size)
        self.normalize = bool(normalize)
        self.mean = list(mean) if mean is not None else [0.485, 0.456, 0.406]
        self.std = list(std) if std is not None else [0.229, 0.224, 0.225]
        self.target_columns = [
            normalize_label_name(c)
            for c in (target_columns if target_columns is not None else DEFAULT_TARGET_COLUMNS)
        ]
        if not self.target_columns:
            raise ValueError("target_columns must contain at least one label column.")
        self.task_type = str(task_type).strip().lower()
        if self.task_type not in {"binary", "multiclass", "multilabel"}:
            raise ValueError("task_type must be one of binary/multiclass/multilabel.")
        self.class_column = normalize_label_name(class_column)
        self.output_mode = str(output_mode).strip().lower()
        self._tar_cache = GalarTarArchiveCache(max_open_archives=max_open_archives)
        self.transform = transform

        if self.mode not in {"image", "2d", "clip", "video", "3d"}:
            raise ValueError("mode must be one of image/2d/clip/video/3d.")
        if self.output_mode not in {"benchmark", "mmaction"}:
            raise ValueError("output_mode must be one of benchmark/mmaction.")
        if self.clip_len <= 0:
            raise ValueError(f"clip_len must be > 0, got {self.clip_len}")
        if self.temporal_stride <= 0:
            raise ValueError(f"temporal_stride must be > 0, got {self.temporal_stride}")
        if self.clip_order not in {"normal", "static", "shuffled", "reversed"}:
            raise ValueError("clip_order must be one of normal/static/shuffled/reversed.")

        self.df = self._load_anchor_table(anchor_csv)
        if self.mode in {"image", "2d"} and self._anchor_table_has_complete_frame_refs():
            full_frame_index_csv = None
        self.full_frame_index_csv = full_frame_index_csv
        self.full_frame_df = self._load_full_frame_index(full_frame_index_csv)
        self._full_frame_ref_by_key = (
            self._build_full_frame_ref_lookup()
            if self.mode in {"image", "2d"}
            else {}
        )
        if self.mode in {"image", "2d"}:
            self.full_frame_df = None
        self._video_frame_cache: Dict[str, List[Tuple[int, str, str]]] = {}
        if self.transform is None:
            if self.input_already_image_size == "auto":
                self.input_already_image_size = self._detect_input_already_image_size()
            self.transform = self._build_default_transform()

    @staticmethod
    def _parse_input_size_flag(value: bool | str | None) -> bool | str | None:
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip().lower()
            if text == "auto":
                return "auto"
            if text in {"1", "true", "yes", "y"}:
                return True
            if text in {"0", "false", "no", "n"}:
                return False
            raise ValueError(f"Unsupported input_already_image_size value: {value!r}")
        return bool(value)

    def _build_default_transform(self):
        transforms: List[Any] = []
        if self.input_already_image_size is not None:
            if not self.input_already_image_size:
                transforms.append(T.Resize((self.image_size, self.image_size)))
            if self.split == "train" and self.mode in {"image", "2d"}:
                transforms.append(T.RandomHorizontalFlip(p=0.5))
            transforms.append(T.ToTensor())
            if self.normalize:
                transforms.append(T.Normalize(mean=self.mean, std=self.std))
            return T.Compose(transforms)

        if self.split == "train":
            if self.pre_resized_input:
                transforms.append(T.CenterCrop(self.image_size))
            else:
                transforms.append(T.RandomResizedCrop(self.image_size))
            transforms.append(T.RandomHorizontalFlip(p=0.5))
        else:
            if not self.pre_resized_input:
                transforms.append(T.Resize(self.resize_short))
            transforms.append(T.CenterCrop(self.image_size))
        transforms.append(T.ToTensor())
        if self.normalize:
            transforms.append(T.Normalize(mean=self.mean, std=self.std))
        return T.Compose(transforms)

    def _detect_input_already_image_size(self, max_samples: int = 8) -> bool:
        sizes: List[Tuple[int, int]] = []
        sample_count = min(int(max_samples), int(len(self.df)))
        for idx in range(sample_count):
            try:
                row = self.df.iloc[idx]
                image = self._load_pil(self._row_frame_ref(row))
                sizes.append((int(image.size[0]), int(image.size[1])))
            except Exception as exc:
                LOGGER.warning("Input-size auto-detection skipped sample %d: %s", idx, exc)
        if not sizes:
            LOGGER.warning("Input-size auto-detection found no readable samples; using resize to %dx%d.", self.image_size, self.image_size)
            return False
        expected = (int(self.image_size), int(self.image_size))
        already = all(size == expected for size in sizes)
        LOGGER.info(
            "Input-size auto-detection: expected=%s sampled_sizes=%s input_already_image_size=%s",
            expected,
            sizes[: int(max_samples)],
            already,
        )
        return bool(already)

    def _anchor_table_has_complete_frame_refs(self) -> bool:
        if "frame_ref" not in self.df.columns or self.df.empty:
            return False
        refs = self.df["frame_ref"]
        clean = refs.astype(str).str.strip()
        return bool((refs.notna() & clean.ne("") & clean.str.lower().ne("nan")).all())

    def _load_anchor_table(self, anchor_csv: str | Path | pd.DataFrame) -> pd.DataFrame:
        if isinstance(anchor_csv, pd.DataFrame):
            df = anchor_csv.copy()
        else:
            path = Path(anchor_csv).resolve()
            if not path.exists():
                raise FileNotFoundError(f"anchor_csv not found: {path}")
            df = pd.read_csv(path)
        if df.empty:
            raise ValueError("anchor_csv is empty.")

        normalized = [normalize_label_name(c) for c in df.columns]
        if len(normalized) != len(set(normalized)):
            dup = sorted({c for c in normalized if normalized.count(c) > 1})
            raise ValueError(f"Anchor CSV has duplicate columns after normalization: {dup}")
        df = df.rename(columns=dict(zip(df.columns, normalized))).copy()

        required_columns = ["path", "video_id", "frame_idx"]
        if self.task_type == "multiclass":
            required_columns.append(self.class_column)
        else:
            required_columns.extend(self.target_columns)
        if self.task_type == "multilabel":
            required_columns.extend(SOURCE_COLUMNS)
            required_columns.append("y_abnormal_any")
        if "pool" in df.columns:
            required_columns.append("pool")
        elif self.task_type == "multilabel":
            required_columns.append("pool")
        required_columns = list(dict.fromkeys(required_columns))
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Anchor CSV is missing required columns: {missing}")

        df["path"] = df["path"].astype(str).str.strip().str.replace("\\", "/", regex=False)
        df["video_id"] = df["video_id"].astype(str).str.strip()
        df["frame_idx"] = pd.to_numeric(df["frame_idx"], errors="raise").astype(int)
        if "frame_name" not in df.columns:
            df["frame_name"] = df["path"].map(lambda p: Path(str(p).replace("\\", "/")).name)
        label_columns = list(dict.fromkeys([c for c in self.target_columns if c in df.columns]))
        if self.task_type == "multilabel":
            label_columns = list(dict.fromkeys([*SOURCE_COLUMNS, *label_columns, "y_abnormal_any"]))
        for col in label_columns:
            df[col] = (pd.to_numeric(df[col], errors="raise").astype(float) > 0).astype(int)
        if self.task_type == "multiclass":
            df[self.class_column] = pd.to_numeric(df[self.class_column], errors="raise").astype(int)
            num_classes = len(self.target_columns)
            bad = df[(df[self.class_column] < 0) | (df[self.class_column] >= num_classes)]
            if not bad.empty:
                raise ValueError(
                    f"Multiclass labels in '{self.class_column}' must be in [0,{num_classes - 1}]."
                )
        return df.reset_index(drop=True)

    def _load_full_frame_index(
        self,
        full_frame_index_csv: str | Path | pd.DataFrame | None,
    ) -> pd.DataFrame | None:
        if full_frame_index_csv is None:
            return None
        if isinstance(full_frame_index_csv, pd.DataFrame):
            df = full_frame_index_csv.copy()
        else:
            path = Path(full_frame_index_csv).resolve()
            if not path.exists():
                raise FileNotFoundError(f"full_frame_index_csv not found: {path}")
            df = pd.read_csv(path)
        if df.empty:
            raise ValueError("full_frame_index_csv is empty.")

        normalized = [normalize_label_name(c) for c in df.columns]
        if len(normalized) != len(set(normalized)):
            dup = sorted({c for c in normalized if normalized.count(c) > 1})
            raise ValueError(f"Full frame index has duplicate columns after normalization: {dup}")
        df = df.rename(columns=dict(zip(df.columns, normalized))).copy()

        required = {"video_id", "frame_idx"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"full_frame_index_csv is missing required columns: {missing}")
        df["video_id"] = df["video_id"].astype(str).str.strip()
        df["frame_idx"] = pd.to_numeric(df["frame_idx"], errors="raise").astype(int)
        if "frame_name" not in df.columns:
            if "path" in df.columns:
                df["frame_name"] = df["path"].map(lambda p: Path(str(p).replace("\\", "/")).name)
            elif "member_path" in df.columns:
                df["frame_name"] = df["member_path"].map(lambda p: Path(str(p).replace("\\", "/")).name)
            elif "frame_path" in df.columns:
                df["frame_name"] = df["frame_path"].map(lambda p: Path(str(p)).name)
            else:
                raise ValueError("full_frame_index_csv needs frame_name, path, member_path, or frame_path.")

        if df.duplicated(subset=["video_id", "frame_idx"]).any():
            dup = df.loc[
                df.duplicated(subset=["video_id", "frame_idx"], keep=False),
                ["video_id", "frame_idx"],
            ].head(20)
            raise ValueError(f"Duplicate (video_id, frame_idx) rows in full_frame_index_csv: {dup.to_dict(orient='records')}")

        anchor_keys = set(zip(self.df["video_id"].astype(str), self.df["frame_idx"].astype(int)))
        frame_keys = set(zip(df["video_id"].astype(str), df["frame_idx"].astype(int)))
        missing_anchors = sorted(anchor_keys - frame_keys)[:20]
        if missing_anchors:
            raise ValueError(
                "full_frame_index_csv does not contain all anchors. "
                f"missing_examples={missing_anchors}"
            )
        return df.reset_index(drop=True)

    def _build_full_frame_ref_lookup(self) -> Dict[Tuple[str, int], str]:
        if self.full_frame_df is None:
            return {}

        df = self.full_frame_df
        refs = [self._frame_index_row_ref(row) for _, row in df.iterrows()]

        keys = zip(df["video_id"].astype(str).tolist(), df["frame_idx"].astype(int).tolist())
        return {
            (str(video_id), int(frame_idx)): str(frame_ref).strip()
            for (video_id, frame_idx), frame_ref in zip(keys, refs)
            if str(frame_ref).strip().lower() not in {"", "nan", "none", "null"}
        }

    def _find_video_dir(self, video_id: str) -> Path | None:
        if self.frames_root is None:
            return None
        direct = self.frames_root / str(video_id)
        if direct.is_dir():
            return direct.resolve()
        target = normalize_study_id(video_id)
        matches = [
            p
            for p in self.frames_root.iterdir()
            if p.is_dir() and normalize_study_id(p.name) == target
        ]
        if len(matches) == 1:
            return matches[0].resolve()
        return None

    def _direct_frame_ref_from_value(self, value: Any) -> str | None:
        path_value = _optional_str(value).replace("\\", "/")
        if not path_value:
            return None
        path = Path(path_value)
        if path.is_absolute():
            return path.resolve().as_posix() if path.exists() else None
        if self.frames_root is not None:
            direct = self.frames_root / path_value
            if direct.exists():
                return direct.resolve().as_posix()
        return None

    def _row_frame_ref(self, row) -> str:
        path_value = str(row["path"]).strip().replace("\\", "/")
        direct_ref = self._direct_frame_ref_from_value(path_value)
        if direct_ref:
            return direct_ref

        frame_path = _optional_str(row.get("frame_path", ""))
        direct_ref = self._direct_frame_ref_from_value(frame_path)
        if direct_ref:
            return direct_ref

        indexed_ref = self._full_frame_ref_by_key.get((str(row["video_id"]), int(row["frame_idx"])))
        if indexed_ref:
            return indexed_ref

        frame_ref = _optional_str(row.get("frame_ref", ""))
        if frame_ref:
            return frame_ref

        if frame_path:
            return frame_path

        tar_file = _optional_str(row.get("tar_file", ""))
        frame_name = _optional_str(row.get("frame_name", "")) or Path(path_value).name
        if tar_file and frame_name:
            tar_path = resolve_galar_tar_path(self.frames_root or ".", tar_file)
            return build_galar_tar_member_path(tar_path, frame_name)

        return path_value

    def _frame_index_row_ref(self, row) -> str:
        path_value = _optional_str(row.get("path", ""))
        direct_ref = self._direct_frame_ref_from_value(path_value)
        if direct_ref:
            return direct_ref

        frame_path = _optional_str(row.get("frame_path", ""))
        direct_ref = self._direct_frame_ref_from_value(frame_path)
        if direct_ref:
            return direct_ref

        frame_ref = _optional_str(row.get("frame_ref", ""))
        if frame_ref:
            return frame_ref

        if frame_path:
            return frame_path

        tar_path = _optional_str(row.get("tar_path", ""))
        member_path = _optional_str(row.get("member_path", ""))
        if tar_path and member_path:
            return build_galar_tar_member_path(tar_path, member_path)

        tar_file = _optional_str(row.get("tar_file", ""))
        frame_name = _optional_str(row.get("frame_name", ""))
        if tar_file and frame_name:
            tar_path = resolve_galar_tar_path(self.frames_root or ".", tar_file)
            member = _optional_str(row.get("member_path", "")) or frame_name
            return build_galar_tar_member_path(tar_path, member)

        if path_value and self.frames_root is not None:
            return (self.frames_root / path_value).resolve().as_posix()
        if path_value:
            return path_value
        raise ValueError(f"Full frame index row has no loadable frame reference: {dict(row)}")

    def _load_pil(self, frame_ref: str):
        return self._tar_cache.load_pil_image(frame_ref)

    def _to_tensor(self, frame_ref: str) -> torch.Tensor:
        image = self._load_pil(frame_ref)
        tensor = self.transform(image) if self.transform is not None else T.ToTensor()(image)
        if not torch.is_tensor(tensor) or tensor.ndim != 3:
            raise ValueError(f"Transform must return a C,H,W tensor, got {type(tensor)}")
        return tensor

    def _clip_to_tensor(self, frame_refs: List[str]) -> torch.Tensor:
        flip = bool(self.input_already_image_size is not None and self.split == "train" and torch.rand(()) < 0.5)
        tensors: List[torch.Tensor] = []
        for ref in frame_refs:
            image = self._load_pil(ref)
            if flip:
                image = TF.hflip(image)
            tensor = self.transform(image) if self.transform is not None else T.ToTensor()(image)
            if not torch.is_tensor(tensor) or tensor.ndim != 3:
                raise ValueError(f"Transform must return a C,H,W tensor, got {type(tensor)}")
            tensors.append(tensor)
        return torch.stack(tensors, dim=0).permute(1, 0, 2, 3).contiguous()

    def _list_direct_video_frames(self, video_id: str) -> List[Tuple[int, str, str]]:
        video_dir = self._find_video_dir(video_id)
        if video_dir is None:
            return []
        records: List[Tuple[int, str, str]] = []
        for path in sorted(video_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            frame_idx = extract_frame_number_from_name(path.name)
            if frame_idx is None:
                continue
            records.append((int(frame_idx), path.resolve().as_posix(), path.name))
        records.sort(key=lambda x: (x[0], x[2]))
        return records

    def _list_anchor_video_frames(self, video_id: str) -> List[Tuple[int, str, str]]:
        group = self.df[self.df["video_id"].astype(str) == str(video_id)].sort_values(["frame_idx", "path"])
        records: List[Tuple[int, str, str]] = []
        for _, row in group.iterrows():
            records.append((int(row["frame_idx"]), self._row_frame_ref(row), str(row.get("frame_name", ""))))
        return records

    def _list_index_video_frames(self, video_id: str) -> List[Tuple[int, str, str]]:
        if self.full_frame_df is None:
            return []
        group = self.full_frame_df[
            self.full_frame_df["video_id"].astype(str) == str(video_id)
        ].sort_values(["frame_idx", "frame_name"])
        records: List[Tuple[int, str, str]] = []
        for _, row in group.iterrows():
            records.append((int(row["frame_idx"]), self._frame_index_row_ref(row), str(row.get("frame_name", ""))))
        return records

    def _video_frames(self, video_id: str) -> List[Tuple[int, str, str]]:
        key = str(video_id)
        cached = self._video_frame_cache.get(key)
        if cached is not None:
            return cached
        records = self._list_index_video_frames(key)
        if not records:
            records = self._list_direct_video_frames(key)
        if not records:
            records = self._list_anchor_video_frames(key)
        if not records:
            raise FileNotFoundError(f"No frames found for video_id={video_id}")
        self._video_frame_cache[key] = records
        return records

    def _clip_frame_refs(self, row) -> List[str]:
        video_id = str(row["video_id"])
        frame_idx = int(row["frame_idx"])
        frames = self._video_frames(video_id)
        indices = [r[0] for r in frames]
        exact = [i for i, idx in enumerate(indices) if int(idx) == frame_idx]
        if exact:
            center = int(exact[0])
        else:
            arr = np.asarray(indices, dtype=int)
            center = int(np.argmin(np.abs(arr - frame_idx)))

        half = self.clip_len // 2
        start = center - half * self.temporal_stride
        positions = [start + i * self.temporal_stride for i in range(self.clip_len)]
        padded = [max(0, min(len(frames) - 1, int(pos))) for pos in positions]
        center_slot = int(min(len(padded) - 1, half))
        if self.clip_order == "static":
            padded = [center for _ in padded]
        elif self.clip_order == "reversed":
            context_slots = [i for i in range(len(padded)) if i != center_slot]
            reversed_values = list(reversed([padded[i] for i in context_slots]))
            for slot, value in zip(context_slots, reversed_values):
                padded[slot] = int(value)
        elif self.clip_order == "shuffled":
            seed_text = f"{video_id}:{frame_idx}:{self.clip_len}:{self.temporal_stride}"
            seed = int(hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            context_slots = [i for i in range(len(padded)) if i != center_slot]
            shuffled_values = [padded[i] for i in context_slots]
            rng.shuffle(shuffled_values)
            for slot, value in zip(context_slots, shuffled_values):
                padded[slot] = int(value)
        return [frames[pos][1] for pos in padded]

    def _label_tensor(self, row) -> torch.Tensor:
        if self.task_type == "multiclass":
            return torch.as_tensor(int(row[self.class_column]), dtype=torch.long)
        return torch.as_tensor([float(row[col]) for col in self.target_columns], dtype=torch.float32)

    def _meta(self, row, frame_refs: List[str] | None = None) -> Dict[str, Any]:
        meta = {
            "path": str(row["path"]),
            "video_id": str(row["video_id"]),
            "frame_idx": int(row["frame_idx"]),
            "frame_name": str(row.get("frame_name", "")),
            "pool": str(row.get("pool", "")),
        }
        if "y_abnormal_any" in row:
            meta["y_abnormal_any"] = int(row["y_abnormal_any"])
        if self.task_type == "multiclass" and self.class_column in row:
            meta[self.class_column] = int(row[self.class_column])
        for col in dict.fromkeys([*SOURCE_COLUMNS, *self.target_columns, *DEFAULT_TARGET_COLUMNS]):
            if col not in row:
                continue
            meta[col] = int(row[col])
        for col in ("frame_ref", "tar_file", "tar_path", "member_path", "frame_path"):
            value = _optional_str(row.get(col, "")) if col in row else ""
            if value:
                meta[col] = value
        if frame_refs is not None:
            meta["clip_frame_refs"] = frame_refs
            meta["clip_order"] = self.clip_order
        return meta

    def _mmaction_item(self, inputs: torch.Tensor, labels: torch.Tensor, meta: Dict[str, Any]) -> Dict[str, Any]:
        if ActionDataSample is None:
            raise RuntimeError("mmaction2 is required for output_mode='mmaction'.")
        meta = dict(meta)
        meta["study_id"] = str(meta["video_id"])
        meta["anchor_idx"] = int(meta["frame_idx"])
        frame_name = str(meta.get("frame_name", "")).strip() or f"frame_{int(meta['frame_idx']):06d}"
        meta.setdefault("sample_id", f"{meta['video_id']}/{frame_name}")
        meta["task_target"] = labels.detach().cpu().float().tolist()
        sample = ActionDataSample()
        sample.set_gt_label(labels)
        sample.set_metainfo(meta)
        if inputs.ndim == 4:
            inputs = inputs.unsqueeze(0)
        return {"inputs": inputs, "data_samples": sample}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[int(idx)]
        labels = self._label_tensor(row)

        if self.mode in {"image", "2d"}:
            frame_ref = self._row_frame_ref(row)
            inputs = self._to_tensor(frame_ref)
            meta = self._meta(row)
        else:
            frame_refs = self._clip_frame_refs(row)
            inputs = self._clip_to_tensor(frame_refs)
            meta = self._meta(row, frame_refs=frame_refs)

        if self.output_mode == "mmaction":
            return self._mmaction_item(inputs=inputs, labels=labels, meta=meta)

        return {
            "inputs": inputs,
            "labels": labels,
            "task_target": labels,
            "study_id": meta["video_id"],
            "video_id": meta["video_id"],
            "frame_idx": meta["frame_idx"],
            "path": meta["path"],
            "y_abnormal_any": int(meta.get("y_abnormal_any", 0)),
            "metadata": meta,
            "meta": meta,
        }

    def __len__(self) -> int:
        return int(len(self.df))
