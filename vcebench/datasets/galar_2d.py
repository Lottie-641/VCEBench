"""2D frame dataset for Galar tasks."""

from __future__ import annotations

from typing import Dict

import torch
from torchvision import transforms as T

from vcebench.datasets.galar_base import GalarBaseDataset
from vcebench.utils.galar_tar_io import GalarTarArchiveCache, build_galar_tar_member_path


class Galar2DDataset(GalarBaseDataset):
    """Frame-level dataset returning image tensor + task target + full labels."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._default_transform = T.ToTensor()
        self._tar_cache = GalarTarArchiveCache()

    def _resolve_frame_ref(self, row) -> str:
        frame_path = str(row.get("frame_path", "")).strip()
        if frame_path:
            return frame_path

        tar_path = str(row.get("tar_path", "")).strip()
        frame_name = str(row.get("frame_name", "")).strip()
        if tar_path and frame_name:
            return build_galar_tar_member_path(tar_path, frame_name)

        tar_file = str(row.get("tar_file", "")).strip()
        if tar_file and frame_name:
            return build_galar_tar_member_path(tar_file, frame_name)

        raise KeyError("Row is missing frame_path or tar-backed frame metadata.")

    def load_image(self, frame_ref: str):
        """Load one RGB frame image."""
        return self._tar_cache.load_pil_image(frame_ref)

    def _to_task_tensor(self, target):
        task_type = self.task_spec["task_type"]
        if task_type in {"binary", "multilabel"}:
            return torch.as_tensor(target, dtype=torch.float32)
        return torch.as_tensor(int(target), dtype=torch.long)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[int(idx)]

        image = self.load_image(self._resolve_frame_ref(row))
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = self._default_transform(image)

        task_target = self.build_task_target(row)
        label_vec = self.build_full_label_vec(row)
        meta = self.build_meta(row)

        item = {
            "inputs": image_tensor,
            "task_target": self._to_task_tensor(task_target),
            "study_id": str(row["study_id"]),
            "frame_idx": int(row["frame_idx"]),
            "meta": meta,
        }

        if self.return_full_label_vec:
            item["label_vec"] = torch.as_tensor(label_vec, dtype=torch.float32)

        return item
