"""VideoMAE V2-style video ViT backbone registered for MMAction configs."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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

try:
    from timm.layers import trunc_normal_
    from timm.models.vision_transformer import Block
except Exception as exc:  # pragma: no cover - raised at model construction time.
    trunc_normal_ = None
    Block = None
    _TIMM_IMPORT_ERROR = exc
else:
    _TIMM_IMPORT_ERROR = None


LOGGER = logging.getLogger(__name__)


def _make_timm_block(
    *,
    embed_dims: int,
    num_heads: int,
    mlp_ratio: float,
    qkv_bias: bool,
    drop_rate: float,
    attn_drop_rate: float,
    drop_path_rate: float,
) -> nn.Module:
    common = dict(
        dim=embed_dims,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        qkv_bias=qkv_bias,
        attn_drop=attn_drop_rate,
        drop_path=drop_path_rate,
    )
    try:
        return Block(**common, proj_drop=drop_rate)
    except TypeError:
        return Block(**common, drop=drop_rate)


class VideoTubeletPatchEmbed(nn.Module):
    """3D tubelet patch embedding used by VideoMAE-style ViT backbones."""

    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 8,
        tubelet_size: int = 2,
        in_channels: int = 3,
        embed_dims: int = 768,
    ) -> None:
        super().__init__()
        if num_frames % tubelet_size != 0:
            raise ValueError(f"num_frames={num_frames} must be divisible by tubelet_size={tubelet_size}.")
        if img_size % patch_size != 0:
            raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}.")
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.num_frames = int(num_frames)
        self.tubelet_size = int(tubelet_size)
        self.grid_size = (
            self.num_frames // self.tubelet_size,
            self.img_size // self.patch_size,
            self.img_size // self.patch_size,
        )
        self.num_patches = int(self.grid_size[0] * self.grid_size[1] * self.grid_size[2])
        self.proj = nn.Conv3d(
            in_channels,
            embed_dims,
            kernel_size=(self.tubelet_size, self.patch_size, self.patch_size),
            stride=(self.tubelet_size, self.patch_size, self.patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2).contiguous()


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
    drop_prefixes = ("head.", "fc.", "classifier.", "cls_head.", "decode_head.")
    return {
        key: value
        for key, value in state_dict.items()
        if not any(key.startswith(prefix) for prefix in drop_prefixes)
    }


def _resize_video_pos_embed(
    pos_embed: torch.Tensor,
    *,
    target_grid: Tuple[int, int, int],
) -> torch.Tensor:
    """Interpolate VideoMAE positional embeddings to the active clip geometry."""

    if pos_embed.ndim != 3:
        return pos_embed
    target_t, target_h, target_w = [int(x) for x in target_grid]
    target_tokens = target_t * target_h * target_w
    source = pos_embed
    source_tokens = int(source.shape[1])
    if source_tokens == target_tokens:
        return source
    if source_tokens == target_tokens + 1:
        return source[:, 1:, :]

    # Some ViT checkpoints include a class token; remove it if doing so yields
    # a valid video grid for the current spatial resolution.
    if (source_tokens - 1) > 0 and (source_tokens - 1) % (target_h * target_w) == 0:
        source = source[:, 1:, :]
        source_tokens -= 1

    if source_tokens % (target_h * target_w) != 0:
        return pos_embed
    source_t = source_tokens // (target_h * target_w)
    channels = int(source.shape[-1])
    source = source.reshape(1, source_t, target_h, target_w, channels).permute(0, 4, 1, 2, 3)
    resized = F.interpolate(
        source,
        size=(target_t, target_h, target_w),
        mode="trilinear",
        align_corners=False,
    )
    return resized.permute(0, 2, 3, 4, 1).reshape(1, target_tokens, channels).contiguous()


class _VideoMAEV2ViTBackbone(BaseModule):
    """ViT-B/16 video tubelet encoder compatible with MMAction Recognizer3D.

    The module keeps VideoMAE's tubelet tokenization and transformer encoder,
    then reshapes tokens back to a 5D feature map so existing MMAction heads can
    apply spatiotemporal average pooling. This lets E8 compare it as a class3
    video model without changing the dataset, sampler, loss, or validation code.
    """

    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 8,
        tubelet_size: int = 2,
        in_channels: int = 3,
        embed_dims: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        pretrained: Optional[str] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        if BaseModule is nn.Module:
            super().__init__()
        else:
            super().__init__(init_cfg=init_cfg)
        if Block is None:
            raise RuntimeError("timm is required for VideoMAEV2ViTBackbone.") from _TIMM_IMPORT_ERROR

        self.embed_dims = int(embed_dims)
        self.pretrained = str(pretrained) if pretrained else None
        self.patch_embed = VideoTubeletPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            in_channels=in_channels,
            embed_dims=embed_dims,
        )
        self.grid_size = self.patch_embed.grid_size
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dims))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = torch.linspace(0, float(drop_path_rate), int(depth)).tolist()
        self.blocks = nn.ModuleList(
            [
                _make_timm_block(
                    embed_dims=embed_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[i],
                )
                for i in range(int(depth))
            ]
        )
        self.norm = nn.LayerNorm(embed_dims)

    def init_weights(self) -> None:
        if trunc_normal_ is not None:
            trunc_normal_(self.pos_embed, std=0.02)
            trunc_normal_(self.patch_embed.proj.weight, std=0.02)
        if self.patch_embed.proj.bias is not None:
            nn.init.zeros_(self.patch_embed.proj.bias)
        self.apply(self._init_transformer_weights)

        if self.pretrained:
            self._load_pretrained(self.pretrained)

    @staticmethod
    def _init_transformer_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            if trunc_normal_ is not None:
                trunc_normal_(module.weight, std=0.02)
            else:
                nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _load_pretrained(self, checkpoint_path: str) -> None:
        if CheckpointLoader is None:
            raise RuntimeError("mmengine is required to load VideoMAE V2 pretrained checkpoints.")
        checkpoint = CheckpointLoader.load_checkpoint(checkpoint_path, map_location="cpu")
        state_dict = _drop_classifier_weights(_extract_state_dict(checkpoint))
        if "pos_embed" in state_dict and state_dict["pos_embed"].shape != self.pos_embed.shape:
            state_dict["pos_embed"] = _resize_video_pos_embed(
                state_dict["pos_embed"],
                target_grid=self.grid_size,
            )
        if load_state_dict is not None:
            incompatible = load_state_dict(self, state_dict, strict=False)
        else:
            incompatible = self.load_state_dict(state_dict, strict=False)
        message = f"Loaded VideoMAE V2 checkpoint from {checkpoint_path}"
        if incompatible is not None:
            message = f"{message}; incompatible={incompatible}"
        if print_log is not None:
            print_log(message, logger="current", level=logging.INFO)
        else:
            LOGGER.info(message)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        bsz, _, channels = x.shape
        t, h, w = self.grid_size
        return x.transpose(1, 2).reshape(bsz, channels, t, h, w).contiguous()


if MODELS is not None:
    VideoMAEV2ViTBackbone = MODELS.register_module(name="VideoMAEV2ViTBackbone")(
        _VideoMAEV2ViTBackbone
    )
else:  # pragma: no cover - local environments without mmaction.
    VideoMAEV2ViTBackbone = _VideoMAEV2ViTBackbone


__all__ = ["VideoMAEV2ViTBackbone"]
