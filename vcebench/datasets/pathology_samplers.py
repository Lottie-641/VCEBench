"""Training samplers for pathology_coarse_mvp anchor datasets."""

from __future__ import annotations

from collections import defaultdict
import math
import logging
from typing import Dict, Iterator, List, Sequence

import numpy as np
from torch.utils.data import Sampler

LOGGER = logging.getLogger(__name__)

try:  # pragma: no cover - optional during local static checks
    from mmengine.dist import get_dist_info, sync_random_seed
    from mmengine.registry import DATA_SAMPLERS
except ImportError:  # pragma: no cover
    DATA_SAMPLERS = None  # type: ignore[assignment]

    def get_dist_info():  # type: ignore[no-redef]
        return 0, 1

    def sync_random_seed():  # type: ignore[no-redef]
        return 0


class _SamplerStats:
    def __init__(self) -> None:
        self.source_counts = defaultdict(int)
        self.source_unique = defaultdict(set)
        self.pool_counts = defaultdict(int)
        self.pool_unique = defaultdict(set)
        self.total = 0
        self.unique = set()

    def record(self, idx: int, *, source: str, pool: str) -> None:
        idx = int(idx)
        self.total += 1
        self.unique.add(idx)
        self.source_counts[source] += 1
        self.source_unique[source].add(idx)
        self.pool_counts[pool] += 1
        self.pool_unique[pool].add(idx)

    def to_dict(self) -> Dict[str, object]:
        source_keys = ["negative_source", "blood_positive_source", "nonblood_positive_source", "natural_source"]
        pool_keys = ["N", "B", "M", "BM"]
        return {
            "source_slot_sampling_counts": {
                f"sampled_from_{key}": int(self.source_counts.get(key, 0))
                for key in source_keys
            },
            "source_slot_unique_anchor_counts": {
                f"unique_from_{key}": int(len(self.source_unique.get(key, set())))
                for key in source_keys
            },
            "intrinsic_anchor_pool_counts": {
                f"sampled_intrinsic_{key}": int(self.pool_counts.get(key, 0))
                for key in pool_keys
            },
            "intrinsic_anchor_pool_unique_counts": {
                f"unique_intrinsic_{key}": int(len(self.pool_unique.get(key, set())))
                for key in pool_keys
            },
            "total_sampled_count": int(self.total),
            "unique_anchors_sampled": int(len(self.unique)),
        }


def _dataset_pools(dataset) -> np.ndarray:
    if not hasattr(dataset, "df") or "pool" not in dataset.df.columns:
        raise ValueError("Pathology samplers require dataset.df with a 'pool' column.")
    return dataset.df["pool"].astype(str).to_numpy()


def _dataset_shards(dataset) -> np.ndarray:
    if not hasattr(dataset, "df"):
        raise ValueError("Shard-local samplers require dataset.df.")
    for column in ("sampling_group", "context_block_key", "source_tar", "shard", "video_id"):
        if column in dataset.df.columns:
            return dataset.df[column].astype(str).to_numpy()
    raise ValueError("Shard-local sampler requires one of: sampling_group, source_tar, shard, video_id.")


class PathologyRandomReplacementBatchSampler(Sampler[List[int]]):
    """Uniform random anchor sampling with replacement."""

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        num_batches: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0
        self._iter_count = 0
        self.pools = _dataset_pools(dataset)
        self.stats = _SamplerStats()
        if len(self.pools) == 0:
            raise ValueError("Cannot sample from an empty dataset.")

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(
            self.seed + 1000003 * self.rank + 9176 * self.epoch + 104729 * self._iter_count
        )
        self._iter_count += 1
        for batch_idx in range(self.num_batches):
            batch = rng.integers(0, len(self.pools), size=self.batch_size).astype(int).tolist()
            for idx in batch:
                self.stats.record(idx, source="natural_source", pool=str(self.pools[idx]))
            yield batch

    def __len__(self) -> int:
        return int(self.num_batches)

    def summary(self) -> Dict[str, object]:
        out = self.stats.to_dict()
        out.update(
            {
                "sampler": "random",
                "replacement": True,
                "batch_size": self.batch_size,
                "num_batches": self.num_batches,
            }
        )
        return out

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class PathologyShuffledNoReplacementBatchSampler(Sampler[List[int]]):
    """Shuffle anchors without replacement, cycling only after a full pass."""

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        num_batches: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0
        self._iter_count = 0
        self.pools = _dataset_pools(dataset)
        self.stats = _SamplerStats()
        if len(self.pools) == 0:
            raise ValueError("Cannot sample from an empty dataset.")

    def _rank_permutation(self, rng: np.random.Generator) -> np.ndarray:
        perm = rng.permutation(len(self.pools)).astype(int)
        return perm[self.rank :: self.world_size]

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + 9176 * self.epoch + 104729 * self._iter_count)
        self._iter_count += 1
        order = self._rank_permutation(rng)
        if order.size == 0:
            raise ValueError(f"No samples assigned to rank={self.rank} world_size={self.world_size}.")
        pos = 0
        for _ in range(self.num_batches):
            batch: List[int] = []
            while len(batch) < self.batch_size:
                remaining = int(order.size - pos)
                take = min(int(self.batch_size - len(batch)), remaining)
                if take > 0:
                    batch.extend(order[pos : pos + take].astype(int).tolist())
                    pos += take
                if len(batch) < self.batch_size:
                    order = self._rank_permutation(rng)
                    pos = 0
            for idx in batch:
                self.stats.record(int(idx), source="natural_source", pool=str(self.pools[int(idx)]))
            yield batch

    def __len__(self) -> int:
        return int(self.num_batches)

    def summary(self) -> Dict[str, object]:
        out = self.stats.to_dict()
        out.update(
            {
                "sampler": "shuffled_no_replacement",
                "replacement": False,
                "batch_size": self.batch_size,
                "num_batches": self.num_batches,
            }
        )
        return out

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class PathologyShardLocalNoReplacementBatchSampler(Sampler[List[int]]):
    """Shuffle shards, shuffle within each shard, and sample without replacement per pass."""

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        num_batches: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0
        self._iter_count = 0
        self.pools = _dataset_pools(dataset)
        self.shards = _dataset_shards(dataset)
        self.stats = _SamplerStats()
        if len(self.pools) == 0:
            raise ValueError("Cannot sample from an empty dataset.")
        self.indices_by_shard: Dict[str, np.ndarray] = {
            str(shard): np.flatnonzero(self.shards == shard).astype(int)
            for shard in np.unique(self.shards)
        }
        if not self.indices_by_shard:
            raise ValueError("Cannot build shard-local sampler without shards.")

    def _rank_permutation(self, rng: np.random.Generator) -> np.ndarray:
        shard_keys = np.asarray(sorted(self.indices_by_shard.keys()), dtype=object)
        rng.shuffle(shard_keys)
        pieces: List[np.ndarray] = []
        for shard_key in shard_keys.tolist():
            indices = np.asarray(self.indices_by_shard[str(shard_key)], dtype=int).copy()
            rng.shuffle(indices)
            pieces.append(indices)
        perm = np.concatenate(pieces).astype(int) if pieces else np.asarray([], dtype=int)
        return perm[self.rank :: self.world_size]

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + 9176 * self.epoch + 104729 * self._iter_count)
        self._iter_count += 1
        order = self._rank_permutation(rng)
        if order.size == 0:
            raise ValueError(f"No samples assigned to rank={self.rank} world_size={self.world_size}.")
        pos = 0
        for _ in range(self.num_batches):
            batch: List[int] = []
            while len(batch) < self.batch_size:
                remaining = int(order.size - pos)
                take = min(int(self.batch_size - len(batch)), remaining)
                if take > 0:
                    batch.extend(order[pos : pos + take].astype(int).tolist())
                    pos += take
                if len(batch) < self.batch_size:
                    order = self._rank_permutation(rng)
                    pos = 0
            for idx in batch:
                self.stats.record(int(idx), source="natural_source", pool=str(self.pools[int(idx)]))
            yield batch

    def __len__(self) -> int:
        return int(self.num_batches)

    def summary(self) -> Dict[str, object]:
        out = self.stats.to_dict()
        out.update(
            {
                "sampler": "shard_local_shuffled_no_replacement",
                "replacement": False,
                "batch_size": self.batch_size,
                "num_batches": self.num_batches,
                "num_shards": int(len(self.indices_by_shard)),
            }
        )
        return out

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class PathologyShardContiguousDistributedSampler(Sampler[int]):
    """Deterministic validation sampler that assigns contiguous shard-sorted ranges."""

    def __init__(self, dataset, *, rank: int = 0, world_size: int = 1) -> None:
        self.dataset = dataset
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError(f"rank must be in [0, {self.world_size}), got {self.rank}.")
        self.shards = _dataset_shards(dataset)
        self.indices_by_shard: Dict[str, np.ndarray] = {
            str(shard): np.flatnonzero(self.shards == shard).astype(int)
            for shard in np.unique(self.shards)
        }
        shard_keys = np.asarray(sorted(self.indices_by_shard.keys()), dtype=object)
        pieces = [self.indices_by_shard[str(key)] for key in shard_keys.tolist()]
        global_order = np.concatenate(pieces).astype(int) if pieces else np.asarray([], dtype=int)
        if global_order.size == 0:
            self.indices = np.asarray([], dtype=int)
            self.assigned_shards: List[str] = []
            self.num_samples = 0
            self.total_size = 0
            return
        self.num_samples = int(math.ceil(float(global_order.size) / float(self.world_size)))
        self.total_size = int(self.num_samples * self.world_size)
        if self.total_size > global_order.size:
            padding = global_order[: self.total_size - global_order.size]
            global_order = np.concatenate([global_order, padding]).astype(int)
        start = int(self.rank * self.num_samples)
        end = int(start + self.num_samples)
        self.indices = global_order[start:end].astype(int)
        assigned = sorted(set(str(self.shards[int(idx)]) for idx in self.indices.tolist()))
        self.assigned_shards = assigned

    def __iter__(self) -> Iterator[int]:
        for idx in self.indices.tolist():
            yield int(idx)

    def __len__(self) -> int:
        return int(self.indices.size)

    def summary(self) -> Dict[str, object]:
        return {
            "sampler": "shard_contiguous_distributed",
            "rank": int(self.rank),
            "world_size": int(self.world_size),
            "num_shards_total": int(len(self.indices_by_shard)),
            "num_shards_rank": int(len(self.assigned_shards)),
            "num_samples_rank": int(len(self)),
            "total_size": int(self.total_size),
        }


class PathologyBalancedBatchSampler(Sampler[List[int]]):
    """Batch-level 50/25/25 negative/blood/nonblood source-slot sampler."""

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        num_batches: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0
        self._iter_count = 0
        self.pools = _dataset_pools(dataset)
        self.stats = _SamplerStats()
        self.indices_by_pool: Dict[str, np.ndarray] = {
            pool: np.flatnonzero(self.pools == pool).astype(int)
            for pool in ("N", "B", "M", "BM")
        }
        self.negative = self.indices_by_pool["N"]
        self.blood = np.concatenate([self.indices_by_pool["B"], self.indices_by_pool["BM"]])
        self.nonblood = np.concatenate([self.indices_by_pool["M"], self.indices_by_pool["BM"]])
        self.duplicate_source_batches = defaultdict(int)
        self.duplicate_source_extra_samples = defaultdict(int)
        self._warned_duplicate_sources: set[str] = set()
        for name, arr in (("negative_source", self.negative), ("blood_positive_source", self.blood), ("nonblood_positive_source", self.nonblood)):
            if len(arr) == 0:
                raise ValueError(f"Balanced sampler source slot has no eligible anchors: {name}")

    def _counts(self) -> tuple[int, int, int]:
        n_negative = int(round(0.50 * self.batch_size))
        n_blood = int(round(0.25 * self.batch_size))
        n_nonblood = int(self.batch_size - n_negative - n_blood)
        return n_negative, n_blood, n_nonblood

    def _draw_unique(
        self,
        rng: np.random.Generator,
        eligible: Sequence[int],
        count: int,
        used: set[int],
        *,
        source: str,
    ) -> List[int]:
        eligible_arr = np.asarray(eligible, dtype=int)
        if int(count) <= 0:
            return []
        if len(eligible_arr) == 0:
            raise RuntimeError(
                "Cannot build a balanced batch without duplicate anchors. "
                f"needed={count}, available=0"
            )

        used_arr = np.fromiter((int(idx) for idx in used), dtype=int) if used else np.asarray([], dtype=int)
        available = (
            eligible_arr
            if used_arr.size == 0
            else np.setdiff1d(eligible_arr, used_arr, assume_unique=True)
        )

        if len(available) >= int(count):
            return rng.choice(available, size=int(count), replace=False).astype(int).tolist()

        if len(eligible_arr) < int(count) or len(available) < int(count):
            if source not in self._warned_duplicate_sources:
                LOGGER.warning(
                    "Balanced sampler source '%s' has only %d available unique anchors "
                    "for required source slots per batch=%d; allowing within-source "
                    "duplicates for this source only when necessary.",
                    source,
                    len(available),
                    int(count),
                )
                self._warned_duplicate_sources.add(source)
            self.duplicate_source_batches[source] += 1
            drawn: List[int] = available.astype(int).tolist()
            remaining = int(count) - len(drawn)
            if remaining > 0:
                extra = rng.choice(eligible_arr, size=remaining, replace=True).astype(int).tolist()
                drawn.extend(extra)
            self.duplicate_source_extra_samples[source] += int(len(drawn) - len(set(drawn)))
            return drawn

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(
            self.seed + 1000003 * self.rank + 9176 * self.epoch + 104729 * self._iter_count
        )
        self._iter_count += 1
        n_negative, n_blood, n_nonblood = self._counts()
        for batch_idx in range(self.num_batches):
            used: set[int] = set()
            pieces: List[tuple[str, List[int]]] = []
            for source, eligible, count in (
                ("negative_source", self.negative, n_negative),
                ("blood_positive_source", self.blood, n_blood),
                ("nonblood_positive_source", self.nonblood, n_nonblood),
            ):
                drawn = self._draw_unique(rng, eligible, count, used, source=source)
                used.update(drawn)
                pieces.append((source, drawn))
            batch_items = [(source, idx) for source, part in pieces for idx in part]
            rng.shuffle(batch_items)
            batch = [int(idx) for _, idx in batch_items]
            for source, idx in batch_items:
                self.stats.record(int(idx), source=source, pool=str(self.pools[int(idx)]))
            yield batch

    def __len__(self) -> int:
        return int(self.num_batches)

    def summary(self) -> Dict[str, object]:
        n_negative, n_blood, n_nonblood = self._counts()
        out = self.stats.to_dict()
        out.update(
            {
                "sampler": "balanced",
                "replacement": True,
                "batch_size": self.batch_size,
                "num_batches": self.num_batches,
                "target_source_slots_per_batch": {
                    "negative_source": n_negative,
                    "blood_positive_source": n_blood,
                    "nonblood_positive_source": n_nonblood,
                },
                "within_batch_duplicate_source_fallback": {
                    "batches": {
                        key: int(self.duplicate_source_batches.get(key, 0))
                        for key in ("negative_source", "blood_positive_source", "nonblood_positive_source")
                    },
                    "extra_duplicate_samples": {
                        key: int(self.duplicate_source_extra_samples.get(key, 0))
                        for key in ("negative_source", "blood_positive_source", "nonblood_positive_source")
                    },
                },
            }
        )
        return out

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


def _resolve_mmengine_num_batches(
    *,
    dataset,
    batch_size: int,
    num_batches: int | None = None,
    steps_per_epoch: int | None = None,
    total_steps: int | None = None,
) -> int:
    for value in (num_batches, steps_per_epoch, total_steps):
        if value is not None and int(value) > 0:
            return int(value)
    return int(math.ceil(float(len(dataset)) / float(max(1, int(batch_size)))))


if DATA_SAMPLERS is not None:

    @DATA_SAMPLERS.register_module(force=True)
    class PathologyRandomReplacementSampler(PathologyRandomReplacementBatchSampler):
        """MMEngine sampler that emits random anchor indices with replacement.

        MMEngine's dataloader groups the emitted flat index stream into batches.
        ``num_batches`` therefore controls the number of optimizer steps produced
        before the dataloader is exhausted.
        """

        def __init__(
            self,
            dataset,
            batch_size: int,
            num_batches: int | None = None,
            steps_per_epoch: int | None = None,
            total_steps: int | None = None,
            seed: int | None = None,
            replacement: bool = True,
            **kwargs,
        ) -> None:
            if not replacement:
                raise ValueError("PathologyRandomReplacementSampler requires replacement=True.")
            rank, world_size = get_dist_info()
            seed_value = sync_random_seed() if seed is None else int(seed)
            super().__init__(
                dataset,
                batch_size=int(batch_size),
                num_batches=_resolve_mmengine_num_batches(
                    dataset=dataset,
                    batch_size=int(batch_size),
                    num_batches=num_batches,
                    steps_per_epoch=steps_per_epoch,
                    total_steps=total_steps,
                ),
                seed=int(seed_value),
                rank=int(rank),
                world_size=int(world_size),
            )

        def __iter__(self) -> Iterator[int]:
            for batch in super().__iter__():
                for idx in batch:
                    yield int(idx)

        def __len__(self) -> int:
            return int(self.batch_size * self.num_batches)

    @DATA_SAMPLERS.register_module(force=True)
    class PathologyBalancedSampler(PathologyBalancedBatchSampler):
        """MMEngine sampler with per-batch 50/25/25 source-slot composition."""

        def __init__(
            self,
            dataset,
            batch_size: int,
            num_batches: int | None = None,
            steps_per_epoch: int | None = None,
            total_steps: int | None = None,
            seed: int | None = None,
            replacement: bool = True,
            **kwargs,
        ) -> None:
            if not replacement:
                raise ValueError("PathologyBalancedSampler requires replacement=True.")
            rank, world_size = get_dist_info()
            seed_value = sync_random_seed() if seed is None else int(seed)
            super().__init__(
                dataset,
                batch_size=int(batch_size),
                num_batches=_resolve_mmengine_num_batches(
                    dataset=dataset,
                    batch_size=int(batch_size),
                    num_batches=num_batches,
                    steps_per_epoch=steps_per_epoch,
                    total_steps=total_steps,
                ),
                seed=int(seed_value),
                rank=int(rank),
                world_size=int(world_size),
            )

        def __iter__(self) -> Iterator[int]:
            for batch in super().__iter__():
                for idx in batch:
                    yield int(idx)

        def __len__(self) -> int:
            return int(self.batch_size * self.num_batches)

    @DATA_SAMPLERS.register_module(force=True)
    class PathologyShuffledNoReplacementSampler(PathologyShuffledNoReplacementBatchSampler):
        """MMEngine sampler that shuffles anchors without replacement per pass."""

        def __init__(
            self,
            dataset,
            batch_size: int,
            num_batches: int | None = None,
            steps_per_epoch: int | None = None,
            total_steps: int | None = None,
            seed: int | None = None,
            replacement: bool = False,
            **kwargs,
        ) -> None:
            if replacement:
                raise ValueError("PathologyShuffledNoReplacementSampler requires replacement=False.")
            rank, world_size = get_dist_info()
            seed_value = sync_random_seed() if seed is None else int(seed)
            super().__init__(
                dataset,
                batch_size=int(batch_size),
                num_batches=_resolve_mmengine_num_batches(
                    dataset=dataset,
                    batch_size=int(batch_size),
                    num_batches=num_batches,
                    steps_per_epoch=steps_per_epoch,
                    total_steps=total_steps,
                ),
                seed=int(seed_value),
                rank=int(rank),
                world_size=int(world_size),
            )

        def __iter__(self) -> Iterator[int]:
            for batch in super().__iter__():
                for idx in batch:
                    yield int(idx)

        def __len__(self) -> int:
            return int(self.batch_size * self.num_batches)

    @DATA_SAMPLERS.register_module(force=True)
    class PathologyShardLocalNoReplacementSampler(PathologyShardLocalNoReplacementBatchSampler):
        """MMEngine sampler that preserves shard locality while sampling each pass once."""

        def __init__(
            self,
            dataset,
            batch_size: int,
            num_batches: int | None = None,
            steps_per_epoch: int | None = None,
            total_steps: int | None = None,
            seed: int | None = None,
            replacement: bool = False,
            **kwargs,
        ) -> None:
            if replacement:
                raise ValueError("PathologyShardLocalNoReplacementSampler requires replacement=False.")
            rank, world_size = get_dist_info()
            seed_value = sync_random_seed() if seed is None else int(seed)
            super().__init__(
                dataset,
                batch_size=int(batch_size),
                num_batches=_resolve_mmengine_num_batches(
                    dataset=dataset,
                    batch_size=int(batch_size),
                    num_batches=num_batches,
                    steps_per_epoch=steps_per_epoch,
                    total_steps=total_steps,
                ),
                seed=int(seed_value),
                rank=int(rank),
                world_size=int(world_size),
            )

        def __iter__(self) -> Iterator[int]:
            for batch in super().__iter__():
                for idx in batch:
                    yield int(idx)

        def __len__(self) -> int:
            return int(self.batch_size * self.num_batches)

    @DATA_SAMPLERS.register_module(force=True)
    class PathologyShardContiguousDistributedValSampler(PathologyShardContiguousDistributedSampler):
        """MMEngine validation sampler that assigns whole shards to ranks."""

        def __init__(self, dataset, **kwargs) -> None:
            rank, world_size = get_dist_info()
            super().__init__(dataset, rank=int(rank), world_size=int(world_size))
