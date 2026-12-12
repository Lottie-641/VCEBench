"""Helpers for loading Galar 2D frames from tar-backed storage."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import tarfile
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

GALAR_TAR_URI_SEPARATOR = "::"


class GalarTarLoadError(RuntimeError):
    """Raised when a tar-backed Galar frame cannot be resolved or loaded."""


def build_galar_tar_member_path(tar_path: str | Path, frame_name: str) -> str:
    """Encode one tar member as a stable frame locator string."""
    tar = Path(tar_path).resolve().as_posix()
    member = str(frame_name).strip().replace("\\", "/")
    if not tar:
        raise ValueError("tar_path must not be empty")
    if not member:
        raise ValueError("frame_name must not be empty")
    return f"{tar}{GALAR_TAR_URI_SEPARATOR}{member}"


def parse_galar_tar_member_path(path_value: str | Path) -> Optional[Tuple[Path, str]]:
    """Decode a tar-backed frame locator or return None for regular file paths."""
    text = str(path_value).strip()
    if not text or GALAR_TAR_URI_SEPARATOR not in text:
        return None

    tar_text, member_name = text.rsplit(GALAR_TAR_URI_SEPARATOR, 1)
    tar_text = tar_text.strip()
    member_name = member_name.strip().replace("\\", "/")
    if not tar_text or not member_name:
        raise GalarTarLoadError(f"Invalid Galar tar frame locator: {path_value!r}")
    return Path(tar_text), member_name


def resolve_galar_tar_path(frames_root: str | Path, tar_file: str) -> Path:
    """Resolve one relative Galar tar shard path from dataset root or raw_data root."""
    root = Path(frames_root).resolve()
    tar_text = str(tar_file).strip().replace("\\", "/")
    if not tar_text:
        raise GalarTarLoadError("Empty tar_file value in split CSV.")
    rel = Path(tar_text)

    if rel.is_absolute():
        return rel.resolve()

    candidates = [root / rel]
    raw_root = root / "raw_data"
    if raw_root != root:
        candidates.append(raw_root / rel)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    # Preserve the most direct candidate in the error path for easier debugging.
    return candidates[0].resolve()


@dataclass
class _TarArchiveState:
    """Compact per-shard index: sorted member names with their data offset and size.

    A shard holds ~8k members. Keeping a TarFile plus dicts of TarInfo objects costs ~6 MB per shard,
    which at 700 cached shards x 16 dataloader workers is ~65 GB and was enough to OOM a 128 GB
    container. Three numpy arrays per shard cost ~0.3 MB and carry everything a read needs.
    """

    fd: int
    names: np.ndarray        # sorted, dtype "S<n>"; exact member names and their basenames
    offsets: np.ndarray      # int64 data offsets aligned with `names`
    sizes: np.ndarray        # int64 member sizes aligned with `names`
    lower_names: np.ndarray  # same three arrays keyed by lower-cased name (aliases the exact
    lower_offsets: np.ndarray  # arrays when every name is already lower case)
    lower_sizes: np.ndarray

    def find(self, key: str) -> Optional[Tuple[int, int]]:
        return _lookup(self.names, self.offsets, self.sizes, key)

    def find_lower(self, key: str) -> Optional[Tuple[int, int]]:
        return _lookup(self.lower_names, self.lower_offsets, self.lower_sizes, key.lower())


def _lookup(names: np.ndarray, offsets: np.ndarray, sizes: np.ndarray, key: str) -> Optional[Tuple[int, int]]:
    if names.size == 0:
        return None
    needle = key.encode("utf-8")
    if len(needle) > names.dtype.itemsize:
        return None
    idx = int(np.searchsorted(names, needle))
    if idx < names.size and names[idx] == needle:
        return int(offsets[idx]), int(sizes[idx])
    return None


def _pack_index(entries: Dict[str, Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not entries:
        empty = np.zeros(0, dtype=np.int64)
        return np.zeros(0, dtype="S1"), empty, empty
    keys = sorted(entries, key=lambda k: k.encode("utf-8"))
    names = np.array([k.encode("utf-8") for k in keys])
    offsets = np.fromiter((entries[k][0] for k in keys), dtype=np.int64, count=len(keys))
    sizes = np.fromiter((entries[k][1] for k in keys), dtype=np.int64, count=len(keys))
    return names, offsets, sizes


class GalarTarArchiveCache:
    """Small LRU cache of open tar files for repeated frame reads."""

    def __init__(self, *, max_open_archives: int = 16) -> None:
        self.max_open_archives = max(1, int(max_open_archives))
        self._archives: "OrderedDict[str, _TarArchiveState]" = OrderedDict()
        self._pid = os.getpid()

    def _reset_if_forked(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self.close()
        self._pid = pid

    def _index_members(self, path: Path) -> _TarArchiveState:
        """Scan one shard and keep only (name -> data offset, size); first occurrence of a name wins."""
        exact: Dict[str, Tuple[int, int]] = {}
        lower: Dict[str, Tuple[int, int]] = {}
        # Plain "r:" only: offsets index the raw file, so the shard must be an uncompressed tar.
        with tarfile.open(path, mode="r:") as handle:
            for member in handle.getmembers():
                if not member.isfile():
                    continue
                name = str(member.name).replace("\\", "/")
                base = Path(name).name
                location = (int(member.offset_data), int(member.size))
                for key in (name, base):
                    if key and key not in exact:
                        exact[key] = location
                    lower_key = key.lower()
                    if lower_key and lower_key not in lower:
                        lower[lower_key] = location
        names, offsets, sizes = _pack_index(exact)
        if lower == exact:
            lower_names, lower_offsets, lower_sizes = names, offsets, sizes
        else:
            lower_names, lower_offsets, lower_sizes = _pack_index(lower)
        return _TarArchiveState(
            fd=os.open(path, os.O_RDONLY),
            names=names, offsets=offsets, sizes=sizes,
            lower_names=lower_names, lower_offsets=lower_offsets, lower_sizes=lower_sizes,
        )

    def _get_archive(self, tar_path: str | Path) -> _TarArchiveState:
        self._reset_if_forked()
        path = Path(tar_path).resolve()
        key = path.as_posix()
        state = self._archives.pop(key, None)
        if state is None:
            if not path.exists():
                raise FileNotFoundError(f"Galar tar shard not found: {path}")
            if path.suffix.lower() != ".tar":
                raise GalarTarLoadError(
                    f"Galar tar shards must be uncompressed .tar files for offset-based reads: {path}"
                )
            state = self._index_members(path)
        self._archives[key] = state

        while len(self._archives) > self.max_open_archives:
            _, old_state = self._archives.popitem(last=False)
            try:
                os.close(old_state.fd)
            except Exception:
                pass
        return state

    def read_member_bytes(self, tar_path: str | Path, member_name: str) -> bytes:
        state = self._get_archive(tar_path)
        normalized = str(member_name).strip().replace("\\", "/")
        candidates = [normalized, Path(normalized).name]

        location = None
        for key in candidates:
            location = state.find(key)
            if location is not None:
                break
            location = state.find_lower(key)
            if location is not None:
                break

        if location is None:
            path = Path(tar_path).resolve()
            raise FileNotFoundError(
                f"Frame '{member_name}' not found inside Galar tar shard: {path}"
            )

        offset, size = location
        # pread carries its own offset, so the shared descriptor has no seek state to corrupt.
        data = os.pread(state.fd, size, offset) if size > 0 else b""
        if len(data) != size:
            raise GalarTarLoadError(
                f"Short read for '{member_name}' from tar shard: {Path(tar_path).resolve()} "
                f"(expected {size} bytes, got {len(data)})"
            )
        if not data:
            raise GalarTarLoadError(
                f"Loaded empty frame bytes for '{member_name}' from tar shard: {Path(tar_path).resolve()}"
            )
        return data

    def load_pil_image(self, frame_ref: str | Path):
        parsed = parse_galar_tar_member_path(frame_ref)
        if parsed is None:
            path = Path(frame_ref)
            if not path.exists():
                raise FileNotFoundError(f"Frame not found: {path}")
            try:
                with Image.open(path) as img:
                    return img.convert("RGB")
            except Exception as exc:
                raise GalarTarLoadError(f"Failed to decode image file: path={path}") from exc

        tar_path, member_name = parsed
        image_bytes = self.read_member_bytes(tar_path, member_name)
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                return img.convert("RGB")
        except Exception as exc:
            raise GalarTarLoadError(
                "Failed to decode image from tar member: "
                f"tar_path={Path(tar_path).resolve()} member={member_name} bytes={len(image_bytes)}"
            ) from exc

    def close(self) -> None:
        for state in self._archives.values():
            try:
                os.close(state.fd)
            except Exception:
                pass
        self._archives.clear()

    def __del__(self) -> None:  # pragma: no cover
        self.close()
