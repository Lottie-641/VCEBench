"""Context-block WebDataset reader for Galar temporal models."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from vcebench.utils.galar_tar_io import GalarTarArchiveCache

try:
    from mmaction.registry import DATASETS as MMACTION_DATASETS
    from mmaction.structures import ActionDataSample
except Exception:  # pragma: no cover
    MMACTION_DATASETS = None
    ActionDataSample = None


SECTION_NAMES = ["mouth", "esophagus", "stomach", "small_intestine", "colon"]
LOGGER = logging.getLogger(__name__)


def _register_dataset(cls):
    if MMACTION_DATASETS is not None:
        MMACTION_DATASETS.register_module(force=True)(cls)
    return cls


def _optional_str(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


@_register_dataset
class GalarContextBlockDataset(torch.utils.data.Dataset):
    """Read target-frame clips from context block tar shards.

    The target unit remains one frame. Blocks are only an I/O unit: each item
    loads one target frame's 8-frame center clip from the containing block.
    """

    def __init__(
        self,
        target_manifest_csv: str | Path | pd.DataFrame,
        *,
        context_block_root: str | Path,
        split: str = "train",
        mode: str = "clip",
        clip_len: int = 8,
        temporal_stride: int = 4,
        clip_order: str = "normal",
        relative_offsets: List[int] | Tuple[int, ...] | None = None,
        transform=None,
        image_size: int = 224,
        resize_short: int = 256,
        pre_resized_input: bool = True,
        input_already_image_size: bool | str | None = None,
        normalize: bool = True,
        mean: List[float] | None = None,
        std: List[float] | None = None,
        target_columns: List[str] | Tuple[str, ...] | None = None,
        task_type: str = "binary",
        class_column: str = "section_id",
        output_mode: str = "benchmark",
        max_open_archives: int = 16,
        max_cached_blocks: int = 16,
    ) -> None:
        self.target_manifest_csv = target_manifest_csv
        self.context_block_root = Path(context_block_root).resolve()
        self.split = str(split).strip().lower()
        self.mode = str(mode).strip().lower()
        self.clip_len = int(clip_len)
        self.temporal_stride = int(temporal_stride)
        self.clip_order = str(clip_order).strip().lower()
        self.image_size = int(image_size)
        self.resize_short = int(resize_short)
        self.pre_resized_input = bool(pre_resized_input)
        self.input_already_image_size = self._parse_input_size_flag(input_already_image_size)
        self.normalize = bool(normalize)
        self.mean = list(mean) if mean is not None else [0.485, 0.456, 0.406]
        self.std = list(std) if std is not None else [0.229, 0.224, 0.225]
        self.target_columns = list(target_columns) if target_columns is not None else ["y_anom"]
        self.task_type = str(task_type).strip().lower()
        self.class_column = str(class_column).strip() or "section_id"
        self.output_mode = str(output_mode).strip().lower()
        self.max_cached_blocks = max(1, int(max_cached_blocks))
        self._tar_cache = GalarTarArchiveCache(max_open_archives=max_open_archives)
        self._block_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.transform = transform

        if self.mode not in {"clip", "video", "3d", "temporal", "class2"}:
            raise ValueError("GalarContextBlockDataset only supports clip/temporal modes.")
        if self.output_mode not in {"benchmark", "mmaction"}:
            raise ValueError("output_mode must be benchmark or mmaction.")
        if self.task_type not in {"binary", "multiclass"}:
            raise ValueError("context_block_wds currently supports binary and multiclass tasks.")
        if self.clip_len <= 0:
            raise ValueError(f"clip_len must be > 0, got {self.clip_len}.")
        if self.clip_order not in {"normal", "static", "shuffled", "reversed"}:
            raise ValueError("clip_order must be one of normal/static/shuffled/reversed.")
        # Clip positions relative to the anchor, in stored-frame (segment position) units. By default
        # the anchor sits at slot clip_len // 2, e.g. 8x4 -> [-16, -12, -8, -4, 0, 4, 8, 12]. An explicit
        # list allows asymmetric windows (past-only / future-only) at evaluation time.
        if relative_offsets is None:
            offsets = (np.arange(self.clip_len) - self.clip_len // 2) * self.temporal_stride
        else:
            offsets = np.asarray([int(v) for v in relative_offsets])
        if offsets.size != self.clip_len or int(np.sum(offsets == 0)) != 1:
            raise ValueError(f"relative_offsets must have clip_len={self.clip_len} entries and exactly one 0, got {offsets.tolist()}.")
        self.relative_offsets = offsets.astype(np.int64)
        self.anchor_slot = int(np.flatnonzero(self.relative_offsets == 0)[0])

        self.df = self._load_target_manifest(target_manifest_csv)
        self._tar_by_shard = self._discover_shards()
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
                block = self._load_block(str(row["sample_key"]), int(row["shard_id"]), str(row["shard_dir"]))
                image = self._decode_context_image(block, int(row["target_local_index"]))
                sizes.append((int(image.size[0]), int(image.size[1])))
            except Exception as exc:
                LOGGER.warning("Context input-size auto-detection skipped sample %d: %s", idx, exc)
        if not sizes:
            LOGGER.warning(
                "Context input-size auto-detection found no readable samples; using resize to %dx%d.",
                self.image_size,
                self.image_size,
            )
            return False
        expected = (int(self.image_size), int(self.image_size))
        already = all(size == expected for size in sizes)
        LOGGER.info(
            "Context input-size auto-detection: expected=%s sampled_sizes=%s input_already_image_size=%s",
            expected,
            sizes[: int(max_samples)],
            already,
        )
        return bool(already)

    def _load_target_manifest(self, target_manifest_csv: str | Path | pd.DataFrame) -> pd.DataFrame:
        if isinstance(target_manifest_csv, pd.DataFrame):
            df = target_manifest_csv.copy()
        else:
            path = Path(target_manifest_csv).resolve()
            if not path.exists():
                raise FileNotFoundError(f"context target manifest not found: {path}")
            df = pd.read_csv(path)
        if df.empty:
            raise ValueError("context target manifest is empty.")

        normalized = [str(c).strip() for c in df.columns]
        df = df.rename(columns=dict(zip(df.columns, normalized))).copy()
        required = {
            "sample_key",
            "video_id",
            "segment_id",
            "block_id",
            "target_segment_pos",
            "target_video_pos",
            "target_frame_idx",
            "target_y_anom",
            "target_section_id",
            "target_local_index",
            "shard_id",
        }
        missing = sorted(required.difference(df.columns))
        if missing:
            raise ValueError(f"context target manifest missing required columns: {missing}")

        for col in (
            "video_id",
            "segment_id",
            "block_id",
            "target_segment_pos",
            "target_video_pos",
            "target_frame_idx",
            "target_y_anom",
            "target_section_id",
            "target_local_index",
            "shard_id",
        ):
            df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
        df["sample_key"] = df["sample_key"].astype(str).str.strip()
        df["frame_idx"] = df["target_frame_idx"].astype(int)
        df["anchor_idx"] = df["target_frame_idx"].astype(int)
        df["y_anom"] = (df["target_y_anom"].astype(int) > 0).astype(int)
        df["section_id"] = df["target_section_id"].astype(int)
        df["section"] = df["section_id"].map(lambda x: SECTION_NAMES[int(x)] if 0 <= int(x) < len(SECTION_NAMES) else str(x))
        df["path"] = df["sample_key"] + ":" + df["target_local_index"].astype(str)
        df["frame_name"] = df["sample_key"] + ".jpg"
        # GalarPack context shards were packed under the original train/val partition, so a row's
        # shard directory is whatever its manifest tar_path says - not the split it is loaded as.
        # Without a tar_path column (older manifests) the split name is still the right guess.
        if "tar_path" in df.columns:
            df["shard_dir"] = df["tar_path"].map(lambda value: Path(str(value)).parent.name or self.split)
            df["source_tar"] = df["tar_path"].map(lambda value: Path(str(value)).name)
        else:
            df["shard_dir"] = self.split
            df["source_tar"] = df["shard_id"].map(lambda x: f"galar-context-{self.split}-{int(x):06d}.tar")
        # Shard file names embed their directory (galar-context-train-* vs galar-context-val-*), so
        # source_tar alone is unique across directories and this key is unchanged for existing splits.
        df["context_block_key"] = df["source_tar"].astype(str) + "/" + df["sample_key"].astype(str)
        df["sampling_group"] = df["context_block_key"]
        df["storage_backend"] = "context_block_wds"
        if self.task_type == "binary":
            df["pool"] = np.where(df["y_anom"].to_numpy() > 0, "P", "N")
        else:
            df["pool"] = df["section"].astype(str)

        if self.task_type == "multiclass":
            bad = df[(df[self.class_column] < 0) | (df[self.class_column] >= len(SECTION_NAMES))]
            if not bad.empty:
                raise ValueError(f"Invalid section labels in '{self.class_column}'.")
        return df.reset_index(drop=True)

    def _discover_shards(self) -> Dict[Tuple[str, int], Path]:
        """Index every shard this manifest references, keyed by (shard directory, shard id)."""
        by_key: Dict[Tuple[str, int], Path] = {}
        for shard_dir in sorted(str(value) for value in self.df["shard_dir"].unique()):
            split_root = self.context_block_root / shard_dir
            if not split_root.is_dir():
                raise FileNotFoundError(f"context block shard dir not found: {split_root}")
            shards = sorted(split_root.glob("*.tar"))
            if not shards:
                raise FileNotFoundError(f"No context block tar shards found under: {split_root}")
            for path in shards:
                digits = "".join(ch for ch in path.stem.split("-")[-1] if ch.isdigit())
                if digits:
                    by_key[(shard_dir, int(digits))] = path.resolve()
        required = {(str(row_dir), int(row_id))
                    for row_dir, row_id in zip(self.df["shard_dir"], self.df["shard_id"])}
        missing = sorted(required - set(by_key))
        if missing:
            raise FileNotFoundError(f"Missing context tar shards for (dir, shard_id) examples: {missing[:10]}")
        return by_key

    def _block_key(self, sample_key: str, shard_id: int, shard_dir: str) -> str:
        return f"{shard_dir}/{int(shard_id):06d}/{sample_key}"

    def _load_block(self, sample_key: str, shard_id: int, shard_dir: str) -> Dict[str, Any]:
        cache_key = self._block_key(sample_key, shard_id, shard_dir)
        cached = self._block_cache.pop(cache_key, None)
        if cached is not None:
            self._block_cache[cache_key] = cached
            return cached

        tar_path = self._tar_by_shard[(str(shard_dir), int(shard_id))]
        bin_bytes = self._tar_cache.read_member_bytes(tar_path, f"{sample_key}.bin")
        npz_bytes = self._tar_cache.read_member_bytes(tar_path, f"{sample_key}.npz")
        json_bytes = self._tar_cache.read_member_bytes(tar_path, f"{sample_key}.json")
        with np.load(BytesIO(npz_bytes)) as npz:
            arrays = {key: np.asarray(npz[key]).copy() for key in npz.files}
        meta = json.loads(json_bytes.decode("utf-8"))
        block = {"bin": bin_bytes, "npz": arrays, "json": meta, "tar_path": tar_path.as_posix()}
        self._block_cache[cache_key] = block
        while len(self._block_cache) > self.max_cached_blocks:
            self._block_cache.popitem(last=False)
        return block

    def _decode_context_image(self, block: Dict[str, Any], local_index: int):
        offsets = np.asarray(block["npz"]["jpeg_offsets"], dtype=np.int64)
        idx = int(local_index)
        if idx < 0 or idx + 1 >= offsets.size:
            raise IndexError(f"context local index out of range: {idx}")
        start = int(offsets[idx])
        end = int(offsets[idx + 1])
        with Image.open(BytesIO(block["bin"][start:end])) as img:
            return img.convert("RGB")

    def _clip_local_indices(
        self,
        block: Dict[str, Any],
        target_segment_pos: int,
        *,
        video_id: str,
        frame_idx: int,
    ) -> np.ndarray:
        arrays = block["npz"]
        context_pos = np.asarray(arrays["context_segment_pos"], dtype=np.int64)
        offsets = self.relative_offsets
        # A block stores its pack's halo; frames beyond it live in the neighbouring block, so
        # clamping there would silently repeat the wrong frame. Only segment edges may clamp.
        pack_offsets = np.asarray(arrays["relative_offsets"], dtype=np.int64).reshape(-1)
        if offsets.min() < pack_offsets.min() or offsets.max() > pack_offsets.max():
            raise ValueError(
                f"Requested clip offsets {offsets.tolist()} exceed this context pack's halo "
                f"[{int(pack_offsets.min())}, {int(pack_offsets.max())}]; use a pack with a wider halo."
            )
        context_start = int(context_pos[0])
        context_end = int(context_pos[-1])
        raw = int(target_segment_pos) + offsets
        clipped = np.clip(raw, context_start, context_end)
        local = (clipped - context_start).astype(np.int64)
        center_slot = self.anchor_slot
        if self.clip_order == "static":
            local = np.full_like(local, int(local[center_slot]))
        elif self.clip_order == "reversed":
            context_slots = [i for i in range(local.size) if i != center_slot]
            reversed_values = list(reversed([int(local[i]) for i in context_slots]))
            for slot, value in zip(context_slots, reversed_values):
                local[slot] = int(value)
        elif self.clip_order == "shuffled":
            seed_text = f"{video_id}:{int(frame_idx)}:{self.clip_len}:{self.temporal_stride}"
            seed = int(hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            context_slots = [i for i in range(local.size) if i != center_slot]
            shuffled_values = [int(local[i]) for i in context_slots]
            rng.shuffle(shuffled_values)
            for slot, value in zip(context_slots, shuffled_values):
                local[slot] = int(value)
        return local

    def _label_tensor(self, row) -> torch.Tensor:
        if self.task_type == "multiclass":
            return torch.as_tensor(int(row[self.class_column]), dtype=torch.long)
        return torch.as_tensor([float(row[col]) for col in self.target_columns], dtype=torch.float32)

    def _meta(self, row, clip_indices: np.ndarray) -> Dict[str, Any]:
        return {
            "path": str(row["path"]),
            "sample_id": f"{row['video_id']}/frame_{int(row['frame_idx']):06d}",
            "video_id": str(row["video_id"]),
            "study_id": str(row["video_id"]),
            "frame_idx": int(row["frame_idx"]),
            "anchor_idx": int(row["frame_idx"]),
            "sample_key": str(row["sample_key"]),
            "target_local_index": int(row["target_local_index"]),
            "target_segment_pos": int(row["target_segment_pos"]),
            "source_tar": str(row["source_tar"]),
            "context_block_key": str(row["context_block_key"]),
            "shard_id": int(row["shard_id"]),
            "storage_backend": "context_block_wds",
            "clip_local_indices": [int(x) for x in clip_indices.tolist()],
            "clip_order": self.clip_order,
            "y_anom": int(row["y_anom"]),
            "section_id": int(row["section_id"]),
            "section": str(row["section"]),
            "pool": str(row["pool"]),
        }

    def _mmaction_item(self, inputs: torch.Tensor, labels: torch.Tensor, meta: Dict[str, Any]) -> Dict[str, Any]:
        if ActionDataSample is None:
            raise RuntimeError("mmaction2 is required for output_mode='mmaction'.")
        sample = ActionDataSample()
        sample.set_gt_label(labels)
        sample.set_metainfo({**meta, "task_target": labels.detach().cpu().float().tolist()})
        if inputs.ndim == 4:
            inputs = inputs.unsqueeze(0)
        return {"inputs": inputs, "data_samples": sample}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[int(idx)]
        block = self._load_block(str(row["sample_key"]), int(row["shard_id"]), str(row["shard_dir"]))
        local_indices = self._clip_local_indices(
            block,
            int(row["target_segment_pos"]),
            video_id=str(row["video_id"]),
            frame_idx=int(row["frame_idx"]),
        )
        flip = bool(self.input_already_image_size is not None and self.split == "train" and torch.rand(()) < 0.5)
        tensors = []
        for local_idx in local_indices:
            image = self._decode_context_image(block, int(local_idx))
            if flip:
                image = TF.hflip(image)
            tensor = self.transform(image) if self.transform is not None else T.ToTensor()(image)
            if not torch.is_tensor(tensor) or tensor.ndim != 3:
                raise ValueError(f"Transform must return C,H,W tensor, got {type(tensor)}")
            tensors.append(tensor)
        inputs = torch.stack(tensors, dim=0).permute(1, 0, 2, 3).contiguous()
        labels = self._label_tensor(row)
        meta = self._meta(row, local_indices)

        if self.output_mode == "mmaction":
            return self._mmaction_item(inputs=inputs, labels=labels, meta=meta)
        return {
            "inputs": inputs,
            "labels": labels,
            "task_target": labels,
            "study_id": meta["study_id"],
            "video_id": meta["video_id"],
            "frame_idx": meta["frame_idx"],
            "path": meta["path"],
            "metadata": meta,
            "meta": meta,
        }

    def __len__(self) -> int:
        return int(len(self.df))
