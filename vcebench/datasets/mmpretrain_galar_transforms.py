"""MMPreTrain transforms for Galar 2D frame loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from vcebench.utils.galar_tar_io import GalarTarArchiveCache, parse_galar_tar_member_path

try:  # pragma: no cover - optional dependency during local static checks
    import mmcv
    from mmcv.transforms import BaseTransform
except ImportError:  # pragma: no cover
    mmcv = None

    class BaseTransform:  # type: ignore[no-redef]
        pass

try:  # pragma: no cover - optional dependency during local static checks
    from mmpretrain.registry import TRANSFORMS
except ImportError:  # pragma: no cover
    try:
        from mmengine.registry import TRANSFORMS  # type: ignore[assignment]
    except ImportError:
        TRANSFORMS = None  # type: ignore[assignment]


if TRANSFORMS is not None and mmcv is not None:

    @TRANSFORMS.register_module(force=True)
    class LoadGalarImageFromFile(BaseTransform):
        """Load a Galar 2D frame from a normal file path or `tar::member` locator."""

        def __init__(
            self,
            to_float32: bool = False,
            color_type: str = "color",
            imdecode_backend: str = "cv2",
            ignore_empty: bool = False,
            max_open_archives: int = 16,
        ) -> None:
            self.to_float32 = bool(to_float32)
            self.color_type = str(color_type)
            self.imdecode_backend = str(imdecode_backend)
            self.ignore_empty = bool(ignore_empty)
            self._tar_cache = GalarTarArchiveCache(max_open_archives=max_open_archives)

        def _resolve_img_path(self, results: Dict[str, Any]) -> str:
            for key in ("img_path", "img_filepath", "filename", "file_path", "path"):
                value = results.get(key)
                if isinstance(value, str) and value:
                    return value
            raise KeyError(
                "LoadGalarImageFromFile requires one of img_path/img_filepath/filename/file_path/path in results."
            )

        def _read_bytes(self, img_path: str) -> bytes:
            parsed = parse_galar_tar_member_path(img_path)
            if parsed is None:
                path = Path(img_path)
                if not path.exists():
                    raise FileNotFoundError(f"Image file not found: {path}")
                return path.read_bytes()

            tar_path, member_name = parsed
            return self._tar_cache.read_member_bytes(tar_path, member_name)

        def transform(self, results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            img_path = self._resolve_img_path(results)
            try:
                img_bytes = self._read_bytes(img_path)
                img = mmcv.imfrombytes(
                    img_bytes,
                    flag=self.color_type,
                    backend=self.imdecode_backend,
                )
                if img is None:
                    raise ValueError(f"Failed to decode image bytes for: {img_path}")
            except Exception:
                if self.ignore_empty:
                    return None
                raise

            if self.to_float32:
                img = img.astype(np.float32)

            results["img_path"] = img_path
            results["filename"] = img_path
            results["ori_filename"] = Path(str(img_path)).name
            results["img"] = img
            results["img_shape"] = img.shape[:2]
            results["ori_shape"] = img.shape[:2]
            return results

        def __repr__(self) -> str:
            return (
                f"{self.__class__.__name__}("
                f"to_float32={self.to_float32}, "
                f"color_type={self.color_type!r}, "
                f"imdecode_backend={self.imdecode_backend!r}, "
                f"ignore_empty={self.ignore_empty})"
            )
