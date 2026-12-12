"""MMEngine samplers for tar-backed Galar 2D training."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Sampler

from vcebench.utils.galar_tar_io import parse_galar_tar_member_path

try:  # pragma: no cover - optional dependency during local static checks
    from mmengine.dist import get_dist_info, sync_random_seed
    from mmengine.registry import DATA_SAMPLERS
except ImportError:  # pragma: no cover
    DATA_SAMPLERS = None  # type: ignore[assignment]

    def get_dist_info():  # type: ignore[no-redef]
        return 0, 1

    def sync_random_seed():  # type: ignore[no-redef]
        return 0


if DATA_SAMPLERS is not None:

    @DATA_SAMPLERS.register_module(force=True)
    class GalarTarShardSampler(Sampler[int]):
        """Group samples by tar shard to reduce random large-tar switching.

        This sampler keeps epoch-level randomness, but emits indices in tar-local
        blocks so each worker can reuse open archive handles and member indices
        across many consecutive samples.
        """

        def __init__(
            self,
            dataset,
            shuffle: bool = True,
            seed: int | None = None,
            round_up: bool = True,
            shuffle_within_group: bool = True,
        ) -> None:
            rank, world_size = get_dist_info()
            self.dataset = dataset
            self.shuffle = bool(shuffle)
            self.seed = sync_random_seed() if seed is None else int(seed)
            self.round_up = bool(round_up)
            self.shuffle_within_group = bool(shuffle_within_group)
            self.rank = int(rank)
            self.world_size = int(world_size)
            self.epoch = 0

            self.group_to_indices = self._build_group_index()
            self.group_keys = list(self.group_to_indices.keys())

            if self.round_up:
                self.num_samples = math.ceil(len(self.dataset) / self.world_size)
                self.total_size = self.num_samples * self.world_size
            else:
                self.num_samples = math.ceil((len(self.dataset) - self.rank) / self.world_size)
                self.total_size = len(self.dataset)

        def _extract_data_info(self, idx: int) -> Dict[str, Any]:
            if hasattr(self.dataset, "get_data_info"):
                info = self.dataset.get_data_info(idx)
                if isinstance(info, dict):
                    return info

            data_list = getattr(self.dataset, "data_list", None)
            if isinstance(data_list, list) and idx < len(data_list):
                info = data_list[idx]
                if isinstance(info, dict):
                    return info

            return {}

        def _group_key(self, idx: int) -> str:
            info = self._extract_data_info(idx)
            for key in ("img_path", "img_filepath", "filename", "file_path", "path"):
                value = info.get(key)
                if not isinstance(value, str) or not value:
                    continue

                parsed = parse_galar_tar_member_path(value)
                if parsed is not None:
                    tar_path, _ = parsed
                    return f"tar::{tar_path.resolve().as_posix()}"

                path = Path(value)
                return f"dir::{path.parent.resolve().as_posix()}"
            return f"idx::{idx}"

        def _build_group_index(self) -> Dict[str, List[int]]:
            out: Dict[str, List[int]] = {}
            for idx in range(len(self.dataset)):
                key = self._group_key(idx)
                out.setdefault(key, []).append(idx)
            return out

        def _build_generator(self) -> torch.Generator:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            return generator

        def _ordered_group_keys(self, generator: torch.Generator) -> List[str]:
            if not self.group_keys:
                return []

            if not self.shuffle:
                return sorted(self.group_keys)

            group_perm = torch.randperm(len(self.group_keys), generator=generator).tolist()
            return [self.group_keys[group_pos] for group_pos in group_perm]

        def _group_indices(self, group_key: str, generator: torch.Generator) -> List[int]:
            indices = list(self.group_to_indices[group_key])
            if self.shuffle and self.shuffle_within_group and len(indices) > 1:
                local_perm = torch.randperm(len(indices), generator=generator).tolist()
                indices = [indices[i] for i in local_perm]
            return indices

        def _ordered_indices(self) -> List[int]:
            generator = self._build_generator()
            ordered = []
            for key in self._ordered_group_keys(generator):
                ordered.extend(self._group_indices(key, generator))
            return ordered

        def _distributed_group_shard_indices(self) -> List[int]:
            """Assign whole tar groups to ranks before sample-level padding.

            The previous implementation grouped by tar locally, then distributed
            by taking every world_size-th sample. That preserved epoch-level
            sample counts, but it fragmented each tar group across all ranks and
            defeated the main goal of this sampler under DDP: reduce repeated
            archive opens and cross-rank tar thrash.
            """
            if self.world_size <= 1:
                return self._ordered_indices()

            target = int(self.num_samples)
            generator = self._build_generator()
            ordered_group_keys = self._ordered_group_keys(generator)
            if not ordered_group_keys:
                return []

            per_rank_indices: List[List[int]] = [[] for _ in range(self.world_size)]
            per_rank_counts = [0 for _ in range(self.world_size)]
            for group_key in ordered_group_keys:
                group_indices = self._group_indices(group_key, generator)
                # Greedily assign the next tar-local block to the lightest rank.
                rank = min(range(self.world_size), key=lambda idx: (per_rank_counts[idx], idx))
                per_rank_indices[rank].extend(group_indices)
                per_rank_counts[rank] += len(group_indices)

            indices = per_rank_indices[self.rank]
            if not indices:
                return []

            if len(indices) < target:
                repeats = math.ceil(target / len(indices))
                indices = (indices * repeats)[:target]
            else:
                indices = indices[:target]
            return indices

        def __iter__(self):
            if self.world_size > 1 and self.shuffle and self.round_up:
                indices = self._distributed_group_shard_indices()
            else:
                indices = self._ordered_indices()
            if not indices:
                return iter([])

            if self.world_size > 1 and self.shuffle and self.round_up:
                return iter(indices)

            if self.round_up:
                if len(indices) < self.total_size:
                    repeats = math.ceil(self.total_size / len(indices))
                    indices = (indices * repeats)[: self.total_size]
                else:
                    indices = indices[: self.total_size]
                indices = indices[self.rank : self.total_size : self.world_size]
            else:
                indices = indices[self.rank :: self.world_size]

            return iter(indices)

        def __len__(self) -> int:
            return int(self.num_samples)

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)
