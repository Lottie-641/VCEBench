"""VideoMamba backbone adapter registered for MMAction configs."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import os
import sys
import importlib
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

try:
    from mmaction.registry import MODELS
except Exception:  # pragma: no cover - mmaction is optional for local linting.
    MODELS = None

try:
    from mmengine.logging import print_log
    from mmengine.model import BaseModule
except Exception:  # pragma: no cover - mmengine is optional for local linting.
    print_log = None
    BaseModule = nn.Module

try:
    from mmengine.runner.checkpoint import CheckpointLoader, load_state_dict
except Exception:  # pragma: no cover - mmengine is optional for local linting.
    CheckpointLoader = None
    load_state_dict = None


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRETRAINED = (
    "https://huggingface.co/OpenGVLab/VideoMamba/resolve/main/"
    "videomamba_t16_k400_f8_res224.pth"
)
_DEFAULT_PRETRAINED_SENTINEL = object()
VIDEOMAMBA_MODEL_SPECS = {
    "videomamba_tiny": {
        "embed_dim": 192,
        "depth": 24,
        "checkpoint_env": "VIDEOMAMBA_T16_CHECKPOINT",
        "pretrained": DEFAULT_PRETRAINED,
    },
    "videomamba_small": {
        "embed_dim": 384,
        "depth": 24,
        "checkpoint_env": "VIDEOMAMBA_S16_CHECKPOINT",
        "pretrained": (
            "https://huggingface.co/OpenGVLab/VideoMamba/resolve/main/"
            "videomamba_s16_k400_f8_res224.pth"
        ),
    },
    "videomamba_middle": {
        "embed_dim": 576,
        "depth": 32,
        "checkpoint_env": "VIDEOMAMBA_M16_CHECKPOINT",
        "pretrained": (
            "https://huggingface.co/OpenGVLab/VideoMamba/resolve/main/"
            "videomamba_m16_k400_f8_res224.pth"
        ),
    },
}


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    for env_name in ("VIDEOMAMBA_ROOT",):
        value = os.environ.get(env_name, "").strip()
        if value:
            roots.append(Path(value).expanduser())
    vendor_root = os.environ.get("VCEBENCH_VENDOR_ROOT", "").strip()
    if vendor_root:
        roots.append(Path(vendor_root).expanduser() / "VideoMamba")
    roots.append(PROJECT_ROOT / "vendor" / "VideoMamba")
    return roots


def _official_module_path(root: Path) -> Path:
    return root / "videomamba" / "video_sm" / "models" / "videomamba.py"


def _resolve_official_root() -> Path:
    for root in _candidate_roots():
        if _official_module_path(root).is_file():
            return root.resolve()
    searched = ", ".join(str(path) for path in _candidate_roots())
    raise FileNotFoundError(
        "OpenGVLab VideoMamba source was not found. Set VIDEOMAMBA_ROOT or clone "
        f"the repository to vendor/VideoMamba. Searched: {searched}"
    )


def _install_mamba_layernorm_compat() -> None:
    """Allow VideoMamba to run with Vim's mamba-ssm 1.1.1 layout.

    OpenGVLab VideoMamba imports ``mamba_ssm.ops.triton.layernorm``. Some Vim
    installs expose the same symbols from ``layer_norm`` instead.
    """

    if "mamba_ssm.ops.triton.layernorm" in sys.modules:
        return
    try:
        importlib.import_module("mamba_ssm.ops.triton.layernorm")
        return
    except Exception:
        pass
    try:
        legacy = importlib.import_module("mamba_ssm.ops.triton.layer_norm")
    except Exception:
        return
    sys.modules["mamba_ssm.ops.triton.layernorm"] = legacy


def _patch_official_mamba_api(module: Any) -> None:
    """Map VideoMamba's ``bimamba`` kwarg to Vim's ``bimamba_type`` API."""

    mamba_cls = getattr(module, "Mamba", None)
    if mamba_cls is None or getattr(mamba_cls, "_vcebench_bimamba_compat", False):
        return
    try:
        parameters = inspect.signature(mamba_cls.__init__).parameters
    except (TypeError, ValueError):
        return
    if "bimamba" in parameters:
        return
    accepts_bimamba_type = "bimamba_type" in parameters

    def compatible_mamba(*args: Any, bimamba: Optional[bool] = None, **kwargs: Any) -> Any:
        if accepts_bimamba_type and bimamba is not None and "bimamba_type" not in kwargs:
            kwargs["bimamba_type"] = "v2" if bimamba else "none"
        return mamba_cls(*args, **kwargs)

    compatible_mamba._vcebench_bimamba_compat = True  # type: ignore[attr-defined]
    module.Mamba = compatible_mamba


def _load_official_module() -> Any:
    root = _resolve_official_root()
    module_path = _official_module_path(root)
    module_name = "_vcebench_vendor_videomamba"
    if module_name in sys.modules:
        module = sys.modules[module_name]
        _patch_official_mamba_api(module)
        return module
    _install_mamba_layernorm_compat()
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load VideoMamba module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _patch_official_mamba_api(module)
    return module


def _strip_prefix_if_present(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if not any(key.startswith(prefix) for key in state_dict):
        return state_dict
    return {key[len(prefix) :] if key.startswith(prefix) else key: value for key, value in state_dict.items()}


def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "module", "model_state"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")
    state_dict = {str(key): value for key, value in checkpoint.items() if torch.is_tensor(value)}
    for _ in range(4):
        before = tuple(state_dict.keys())
        for prefix in ("module.", "model.", "backbone.", "encoder."):
            state_dict = _strip_prefix_if_present(state_dict, prefix)
        if tuple(state_dict.keys()) == before:
            break
    return state_dict


def _drop_classifier_weights(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    drop_prefixes = ("head.", "fc.", "classifier.", "cls_head.")
    return {
        key: value
        for key, value in state_dict.items()
        if not any(key.startswith(prefix) for prefix in drop_prefixes)
    }


class _VideoMambaBackbone(BaseModule):
    """Adapter from OpenGVLab VideoMamba to MMAction Recognizer3D.

    The official model returns a clip-level CLS feature from
    ``forward_features``. MMAction ``I3DHead`` expects a 5D feature map, so this
    wrapper reshapes the feature to ``N,C,1,1,1`` and leaves the existing E9
    training, evaluation, sampler, and metric pipeline untouched.
    """

    def __init__(
        self,
        *,
        model_name: str = "videomamba_tiny",
        pretrained: Any = _DEFAULT_PRETRAINED_SENTINEL,
        checkpoint_env: Optional[str] = None,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 8,
        kernel_size: int = 1,
        channels: int = 3,
        embed_dim: Optional[int] = None,
        depth: Optional[int] = None,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        fc_drop_rate: float = 0.0,
        fused_add_norm: bool = True,
        rms_norm: bool = True,
        residual_in_fp32: bool = True,
        bimamba: bool = True,
        use_checkpoint: bool = False,
        checkpoint_num: int = 0,
        init_cfg: Optional[dict] = None,
        **kwargs: Any,
    ) -> None:
        if BaseModule is nn.Module:
            super().__init__()
        else:
            super().__init__(init_cfg=init_cfg)
        model_key = str(model_name).strip().lower()
        if model_key not in VIDEOMAMBA_MODEL_SPECS:
            supported = ", ".join(sorted(VIDEOMAMBA_MODEL_SPECS))
            raise ValueError(f"Unsupported VideoMamba model_name={model_name!r}. Supported: {supported}.")
        spec = VIDEOMAMBA_MODEL_SPECS[model_key]
        resolved_embed_dim = int(embed_dim if embed_dim is not None else spec["embed_dim"])
        resolved_depth = int(depth if depth is not None else spec["depth"])
        resolved_checkpoint_env = str(checkpoint_env or spec["checkpoint_env"])
        resolved_pretrained = spec["pretrained"] if pretrained is _DEFAULT_PRETRAINED_SENTINEL else pretrained

        official = _load_official_module()
        if not hasattr(official, "VisionMamba"):
            raise AttributeError("Official VideoMamba module does not define VisionMamba.")
        vision_mamba = official.VisionMamba
        self.model_name = model_key
        self.embed_dim = resolved_embed_dim
        self.depth = resolved_depth
        self.pretrained = self._resolve_pretrained(resolved_pretrained, resolved_checkpoint_env)
        self._pretrained_loaded = False
        self.model = vision_mamba(
            img_size=int(img_size),
            patch_size=int(patch_size),
            depth=resolved_depth,
            embed_dim=resolved_embed_dim,
            channels=int(channels),
            num_classes=0,
            drop_rate=float(drop_rate),
            drop_path_rate=float(drop_path_rate),
            fc_drop_rate=float(fc_drop_rate),
            fused_add_norm=bool(fused_add_norm),
            rms_norm=bool(rms_norm),
            residual_in_fp32=bool(residual_in_fp32),
            bimamba=bool(bimamba),
            kernel_size=int(kernel_size),
            num_frames=int(num_frames),
            use_checkpoint=bool(use_checkpoint),
            checkpoint_num=int(checkpoint_num),
            **kwargs,
        )

    @staticmethod
    def _resolve_pretrained(pretrained: Optional[str], checkpoint_env: str) -> Optional[str]:
        env_value = os.environ.get(str(checkpoint_env), "").strip()
        if env_value:
            return env_value
        if pretrained is None:
            return None
        text = str(pretrained).strip()
        if text.lower() in {"", "none", "null"}:
            return None
        return text

    def init_weights(self) -> None:
        if not self.pretrained or self._pretrained_loaded:
            return
        if CheckpointLoader is None:
            raise RuntimeError("mmengine is required to load VideoMamba pretrained checkpoints.")
        checkpoint = CheckpointLoader.load_checkpoint(self.pretrained, map_location="cpu")
        state_dict = _drop_classifier_weights(_extract_state_dict(checkpoint))
        if load_state_dict is not None:
            incompatible = load_state_dict(self.model, state_dict, strict=False)
        else:
            incompatible = self.model.load_state_dict(state_dict, strict=False)
        self._pretrained_loaded = True
        message = f"Loaded VideoMamba checkpoint from {self.pretrained}"
        if incompatible is not None:
            message = f"{message}; incompatible={incompatible}"
        if print_log is not None:
            print_log(message, logger="current", level=logging.INFO)
        else:
            LOGGER.info(message)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"VideoMambaBackbone expects N,C,T,H,W input, got {tuple(x.shape)}")
        feats = self.model.forward_features(x)
        if feats.ndim != 2:
            raise RuntimeError(f"VideoMamba forward_features returned shape {tuple(feats.shape)}; expected N,C")
        return feats[:, :, None, None, None].contiguous()


if MODELS is not None:
    VideoMambaBackbone = MODELS.register_module(name="VideoMambaBackbone")(_VideoMambaBackbone)
else:  # pragma: no cover - local environments without mmaction.
    VideoMambaBackbone = _VideoMambaBackbone


__all__ = ["VideoMambaBackbone"]
