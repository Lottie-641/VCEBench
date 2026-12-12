"""Lightweight 2D+temporal models for anchor-centered Galar clips."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
from torchvision import models


def _pretrained_enabled(backbone_cfg: Dict[str, Any]) -> bool:
    init_cfg = backbone_cfg.get("init_cfg", {})
    if not isinstance(init_cfg, dict):
        return True
    checkpoint = str(init_cfg.get("checkpoint", "")).strip().lower()
    return checkpoint not in {"", "none", "null"}


def temporal_shift(x: torch.Tensor, *, fold_div: int = 8) -> torch.Tensor:
    """Apply the TSM channel shift to N,T,C,H,W tensors."""
    if x.ndim != 5:
        raise ValueError(f"temporal_shift expects N,T,C,H,W, got {tuple(x.shape)}")
    n, t, c, h, w = x.shape
    fold = c // int(fold_div)
    if fold <= 0 or t <= 1:
        return x

    out = torch.zeros_like(x)
    out[:, :-1, :fold] = x[:, 1:, :fold]
    out[:, 1:, fold : 2 * fold] = x[:, :-1, fold : 2 * fold]
    out[:, :, 2 * fold :] = x[:, :, 2 * fold :]
    return out


class TSMResNet50(nn.Module):
    """ResNet-50 with temporal shifts before residual blocks."""

    def __init__(self, *, num_outputs: int, pretrained: bool = True, fold_div: int = 8) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        base = models.resnet50(weights=weights)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.feature_dim = int(base.fc.in_features)
        self.fold_div = int(fold_div)
        self.head = nn.Linear(self.feature_dim, int(num_outputs))

    def _run_tsm_layer(self, x: torch.Tensor, layer: nn.Sequential) -> torch.Tensor:
        n, t, c, h, w = x.shape
        for block in layer:
            shifted = temporal_shift(x, fold_div=self.fold_div)
            flat = shifted.reshape(n * t, c, h, w)
            out = block(flat)
            _, c, h, w = out.shape
            x = out.reshape(n, t, c, h, w)
        return x

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 5:
            raise ValueError(f"TSMResNet50 expects N,C,T,H,W, got {tuple(inputs.shape)}")
        x = inputs.permute(0, 2, 1, 3, 4).contiguous()
        n, t, c, h, w = x.shape
        x = x.reshape(n * t, c, h, w)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        _, c, h, w = x.shape
        x = x.reshape(n, t, c, h, w)
        x = self._run_tsm_layer(x, self.layer1)
        x = self._run_tsm_layer(x, self.layer2)
        x = self._run_tsm_layer(x, self.layer3)
        x = self._run_tsm_layer(x, self.layer4)
        n, t, c, h, w = x.shape
        feats = self.avgpool(x.reshape(n * t, c, h, w)).flatten(1)
        feats = feats.reshape(n, t, self.feature_dim).mean(dim=1)
        return self.head(feats)


class TDNResNet50(nn.Module):
    """ResNet-50 with local and global temporal-difference fusion."""

    def __init__(
        self,
        *,
        num_outputs: int,
        pretrained: bool = True,
        motion_hidden_dim: int = 512,
        dropout: float = 0.2,
        use_abs_diff: bool = True,
        motion_scale: float = 1.0,
        excitation_scale: float = 1.0,
        excitation_reduction: int = 16,
    ) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        base = models.resnet50(weights=weights)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.feature_dim = int(base.fc.in_features)
        self.motion_dim = 512
        self.use_abs_diff = bool(use_abs_diff)
        self.motion_scale = float(motion_scale)
        self.excitation_scale = float(excitation_scale)

        self.local_motion_proj = nn.Sequential(
            nn.LayerNorm(self.motion_dim),
            nn.Linear(self.motion_dim, int(motion_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(int(motion_hidden_dim), self.feature_dim),
        )
        reduction = max(1, int(excitation_reduction))
        excitation_hidden = max(1, self.feature_dim // reduction)
        self.global_diff_excitation = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, excitation_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(excitation_hidden, self.feature_dim),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(self.feature_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(self.feature_dim, int(num_outputs))

    def _temporal_diff(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] <= 1:
            return torch.zeros_like(x[:, :1])
        diff = x[:, 1:] - x[:, :-1]
        return diff.abs() if self.use_abs_diff else diff

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 5:
            raise ValueError(f"TDNResNet50 expects N,C,T,H,W, got {tuple(inputs.shape)}")
        n, c, t, h, w = inputs.shape
        x = inputs.permute(0, 2, 1, 3, 4).contiguous().reshape(n * t, c, h, w)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        _, c2, h2, w2 = x.shape
        layer2_feats = x.reshape(n, t, c2, h2, w2)

        x = self.layer3(x)
        x = self.layer4(x)
        frame_feats = self.avgpool(x).flatten(1).reshape(n, t, self.feature_dim)
        rgb_feat = frame_feats.mean(dim=1)

        local_diff = self._temporal_diff(layer2_feats)
        local_motion = local_diff.mean(dim=(1, 3, 4))
        local_motion = self.local_motion_proj(local_motion)

        global_diff = self._temporal_diff(frame_feats).mean(dim=1)
        global_gate = self.global_diff_excitation(global_diff)

        fused = rgb_feat + self.motion_scale * local_motion
        fused = fused + self.excitation_scale * rgb_feat * global_gate
        fused = self.dropout(self.fusion_norm(fused))
        return self.head(fused)


class SwinTinyTCN(nn.Module):
    """Swin-Tiny frame encoder followed by a small temporal Conv1d head."""

    def __init__(
        self,
        *,
        num_outputs: int,
        pretrained: bool = True,
        hidden_dim: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not hasattr(models, "swin_t"):
            raise RuntimeError("This torchvision version does not provide models.swin_t.")
        weights_cls = getattr(models, "Swin_T_Weights", None)
        weights = weights_cls.DEFAULT if pretrained and weights_cls is not None else None
        self.backbone = models.swin_t(weights=weights)
        self.feature_dim = int(self.backbone.head.in_features)
        self.backbone.head = nn.Identity()
        self.tcn = nn.Sequential(
            nn.Conv1d(self.feature_dim, int(hidden_dim), kernel_size=3, padding=1),
            nn.BatchNorm1d(int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Conv1d(int(hidden_dim), int(hidden_dim), kernel_size=3, padding=1),
            nn.BatchNorm1d(int(hidden_dim)),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(int(hidden_dim), int(num_outputs))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 5:
            raise ValueError(f"SwinTinyTCN expects N,C,T,H,W, got {tuple(inputs.shape)}")
        n, c, t, h, w = inputs.shape
        frames = inputs.permute(0, 2, 1, 3, 4).reshape(n * t, c, h, w)
        feats = self.backbone(frames).reshape(n, t, self.feature_dim)
        temporal_feats = self.tcn(feats.transpose(1, 2)).mean(dim=-1)
        return self.head(temporal_feats)


class UniFormerV2TemporalBlock(nn.Module):
    """UniFormerV2-style local/global temporal aggregation over frame features."""

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        conv_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        padding = int(conv_kernel_size) // 2
        hidden_dim = int(round(float(dim) * float(mlp_ratio)))
        self.norm_local = nn.LayerNorm(int(dim))
        self.local_mixer = nn.Conv1d(
            int(dim),
            int(dim),
            kernel_size=int(conv_kernel_size),
            padding=padding,
            groups=int(dim),
        )
        self.local_proj = nn.Sequential(nn.GELU(), nn.Linear(int(dim), int(dim)), nn.Dropout(float(dropout)))
        self.norm_attn = nn.LayerNorm(int(dim))
        self.attn = nn.MultiheadAttention(int(dim), int(num_heads), dropout=float(dropout), batch_first=True)
        self.norm_mlp = nn.LayerNorm(int(dim))
        self.mlp = nn.Sequential(
            nn.Linear(int(dim), hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, int(dim)),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.norm_local(x).transpose(1, 2)
        local = self.local_mixer(local).transpose(1, 2)
        x = x + self.local_proj(local)
        attn_in = self.norm_attn(x)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        x = x + attn_out
        return x + self.mlp(self.norm_mlp(x))


class UniFormerV2B(nn.Module):
    """ViT-B/16 frame encoder with UniFormerV2-style temporal local/global blocks."""

    def __init__(
        self,
        *,
        num_outputs: int,
        pretrained: bool = True,
        frame_model_name: str = "vit_base_patch16_clip_224.openai",
        temporal_depth: int = 4,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        conv_kernel_size: int = 3,
        temporal_pool: str = "mean",
        max_clip_len: int = 32,
        freeze_frame_encoder: bool = False,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError("UniFormerV2-B requires timm in the training environment.") from exc

        model_name = str(frame_model_name).strip()
        try:
            self.frame_encoder = timm.create_model(
                model_name,
                pretrained=bool(pretrained),
                num_classes=0,
                global_pool="token",
            )
        except Exception as exc:
            available = []
            try:
                available = list(timm.list_models("*clip*"))[:20]
            except Exception:
                available = []
            hint = f" Available timm CLIP/ViT models include: {available}." if available else ""
            raise RuntimeError(
                f"Failed to build UniFormerV2-B frame encoder '{model_name}'. "
                "Check that the installed timm version provides this CLIP ViT-B/16 model."
                f"{hint}"
            ) from exc

        self.feature_dim = int(getattr(self.frame_encoder, "num_features", 768))
        self.temporal_pool = str(temporal_pool).strip().lower()
        if self.temporal_pool not in {"mean", "center", "cls"}:
            raise ValueError(f"Unsupported UniFormerV2 temporal_pool: {self.temporal_pool!r}")
        self.max_clip_len = int(max_clip_len)
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, self.max_clip_len, self.feature_dim))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        self.temporal_blocks = nn.Sequential(
            *[
                UniFormerV2TemporalBlock(
                    dim=self.feature_dim,
                    num_heads=int(num_heads),
                    mlp_ratio=float(mlp_ratio),
                    dropout=float(dropout),
                    conv_kernel_size=int(conv_kernel_size),
                )
                for _ in range(int(temporal_depth))
            ]
        )
        self.norm = nn.LayerNorm(self.feature_dim)
        self.head = nn.Linear(self.feature_dim, int(num_outputs))

        if bool(freeze_frame_encoder):
            for param in self.frame_encoder.parameters():
                param.requires_grad = False

    def _encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        feats = self.frame_encoder(frames)
        if feats.ndim > 2:
            feats = feats.flatten(2).mean(dim=-1)
        return feats

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 5:
            raise ValueError(f"UniFormerV2B expects N,C,T,H,W, got {tuple(inputs.shape)}")
        n, c, t, h, w = inputs.shape
        if t > self.max_clip_len:
            raise ValueError(f"UniFormerV2B clip length {t} exceeds max_clip_len={self.max_clip_len}")
        frames = inputs.permute(0, 2, 1, 3, 4).reshape(n * t, c, h, w)
        feats = self._encode_frames(frames).reshape(n, t, self.feature_dim)
        feats = feats + self.temporal_pos_embed[:, :t, :]
        feats = self.norm(self.temporal_blocks(feats))
        if self.temporal_pool in {"center", "cls"}:
            pooled = feats[:, t // 2, :]
        else:
            pooled = feats.mean(dim=1)
        return self.head(pooled)


def build_pathology_temporal_model(cfg: Any, task_spec: Dict[str, Any]) -> nn.Module:
    model_cfg = cfg.get("model", {})
    backbone_cfg = model_cfg.get("backbone", {}) if isinstance(model_cfg, dict) else {}
    model_type = str(backbone_cfg.get("type", model_cfg.get("type", ""))).strip().lower()
    num_outputs = int(task_spec["num_outputs"])
    pretrained = _pretrained_enabled(backbone_cfg)

    if model_type in {"tsmresnet", "tsmresnet50", "tsm_resnet50", "resnettsm"}:
        return TSMResNet50(
            num_outputs=num_outputs,
            pretrained=pretrained,
            fold_div=int(backbone_cfg.get("fold_div", 8)),
        )
    if model_type in {"tdnresnet", "tdnresnet50", "tdn_resnet50", "resnettdn", "tdn-resnet50"}:
        tdn_cfg = model_cfg.get("tdn", {}) if isinstance(model_cfg.get("tdn", {}), dict) else {}
        return TDNResNet50(
            num_outputs=num_outputs,
            pretrained=pretrained,
            motion_hidden_dim=int(tdn_cfg.get("motion_hidden_dim", 512)),
            dropout=float(tdn_cfg.get("dropout", 0.2)),
            use_abs_diff=bool(tdn_cfg.get("use_abs_diff", True)),
            motion_scale=float(tdn_cfg.get("motion_scale", 1.0)),
            excitation_scale=float(tdn_cfg.get("excitation_scale", 1.0)),
            excitation_reduction=int(tdn_cfg.get("excitation_reduction", 16)),
        )
    if model_type in {"swintinytcn", "swin_tiny_tcn", "swin-tiny-tcn"}:
        tcn_cfg = model_cfg.get("tcn", {}) if isinstance(model_cfg.get("tcn", {}), dict) else {}
        return SwinTinyTCN(
            num_outputs=num_outputs,
            pretrained=pretrained,
            hidden_dim=int(tcn_cfg.get("hidden_dim", 512)),
            dropout=float(tcn_cfg.get("dropout", 0.2)),
        )
    if model_type in {"uniformerv2b", "uniformerv2_b", "uniformer_v2_b", "uniformer-v2-b", "uniformerv2-base"}:
        uniformer_cfg = model_cfg.get("uniformerv2", {}) if isinstance(model_cfg.get("uniformerv2", {}), dict) else {}
        return UniFormerV2B(
            num_outputs=num_outputs,
            pretrained=pretrained,
            frame_model_name=str(backbone_cfg.get("frame_model_name", "vit_base_patch16_clip_224.openai")),
            temporal_depth=int(uniformer_cfg.get("temporal_depth", 4)),
            num_heads=int(uniformer_cfg.get("num_heads", 12)),
            mlp_ratio=float(uniformer_cfg.get("mlp_ratio", 4.0)),
            dropout=float(uniformer_cfg.get("dropout", 0.1)),
            conv_kernel_size=int(uniformer_cfg.get("conv_kernel_size", 3)),
            temporal_pool=str(uniformer_cfg.get("temporal_pool", "mean")),
            max_clip_len=int(uniformer_cfg.get("max_clip_len", 32)),
            freeze_frame_encoder=bool(uniformer_cfg.get("freeze_frame_encoder", False)),
        )

    raise ValueError(f"Unsupported pathology temporal model type: {model_type!r}")
