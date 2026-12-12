"""MoViNet backbones registered for MMAction configs."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

try:
    from mmaction.registry import MODELS
except Exception:  # pragma: no cover - mmaction is optional for local linting.
    MODELS = None

try:
    from mmengine.model import BaseModule
except Exception:  # pragma: no cover - mmengine is optional for local linting.
    BaseModule = nn.Module


class _AtzeMoViNetFeatureExtractor(nn.Module):
    """Feature extractor for Atze00/MoViNet-pytorch classifiers."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        for name in ("conv1", "blocks", "conv7"):
            if not hasattr(model, name):
                raise RuntimeError(f"MoViNet-pytorch model does not expose required module {name!r}.")
        self.conv1 = model.conv1
        self.blocks = model.blocks
        self.conv7 = model.conv7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.blocks(x)
        x = self.conv7(x)
        return x


class _MoViNetBackbone(BaseModule):
    """MoViNet backbone adapter for MMAction ``Recognizer3D``.

    Available torchvision builds often do not include MoViNet. This adapter
    therefore tries torchvision first for compatibility, then falls back to the
    Atze00/MoViNet-pytorch package and keeps only the feature extractor.
    """

    _OUT_CHANNELS = {"a0": 480}

    def __init__(
        self,
        *,
        arch: str = "a0",
        pretrained: bool | str | None = True,
        causal: bool = False,
        progress: bool = True,
        init_cfg: Optional[dict] = None,
    ) -> None:
        if BaseModule is nn.Module:
            super().__init__()
        else:
            super().__init__(init_cfg=init_cfg)

        arch = str(arch).lower().replace("-", "_")
        if arch != "a0":
            raise ValueError(f"Only MoViNet-A0 is currently supported, got arch={arch!r}.")
        if bool(causal):
            raise ValueError("Torchvision MoViNet-A0 adapter only supports causal=False for offline clips.")

        self.arch = arch
        self.pretrained = bool(pretrained)
        self.out_channels = self._OUT_CHANNELS[arch]
        self.features = self._build_features(pretrained=self.pretrained, progress=bool(progress))

    @staticmethod
    def _build_features(*, pretrained: bool, progress: bool) -> nn.Module:
        torchvision_error: Exception | None = None
        try:
            from torchvision.models.video import movinet_a0
        except Exception as exc:
            torchvision_error = exc
        else:
            if pretrained:
                try:
                    from torchvision.models.video import MoViNet_A0_Weights

                    weights = MoViNet_A0_Weights.KINETICS400_V1
                    return movinet_a0(weights=weights, progress=progress).features
                except TypeError:
                    try:
                        return movinet_a0(pretrained=True, progress=progress).features
                    except Exception as exc:
                        raise RuntimeError("Failed to load pretrained torchvision MoViNet-A0 weights.") from exc
                except Exception as exc:
                    raise RuntimeError("Failed to load pretrained torchvision MoViNet-A0 weights.") from exc

            try:
                model = movinet_a0(weights=None, progress=progress)
            except TypeError:
                model = movinet_a0(pretrained=False, progress=progress)

            features = getattr(model, "features", None)
            if features is None:
                raise RuntimeError("torchvision MoViNet-A0 model does not expose a 'features' module.")
            return features

        try:
            from movinets import MoViNet as AtzeMoViNet
            from movinets.config import _C
        except Exception as exc:
            raise RuntimeError(
                "MoViNet-A0 requires either torchvision.models.video.movinet_a0 "
                "or the Atze00 MoViNet-pytorch package. Install it with: "
                "python -m pip install 'git+https://github.com/Atze00/MoViNet-pytorch.git'"
            ) from exc

        try:
            model = AtzeMoViNet(_C.MODEL.MoViNetA0, causal=False, pretrained=pretrained)
        except Exception as exc:
            detail = f" torchvision_error={type(torchvision_error).__name__}: {torchvision_error}" if torchvision_error else ""
            raise RuntimeError(f"Failed to build Atze00 MoViNet-A0 backend.{detail}") from exc
        return _AtzeMoViNetFeatureExtractor(model)

    def init_weights(self) -> None:
        # Torchvision constructors initialize weights and optionally load
        # pretrained parameters, so no MMEngine-side initialization is needed.
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"MoViNet expects input N,C,T,H,W, got {tuple(x.shape)}.")
        out = self.features(x)
        if isinstance(out, (tuple, list)):
            out = out[-1]
        if out.ndim != 5:
            raise ValueError(f"MoViNet features must be 5D N,C,T,H,W, got {tuple(out.shape)}.")
        return out


if MODELS is not None:
    MoViNet = MODELS.register_module(name="MoViNet")(_MoViNetBackbone)
else:  # pragma: no cover - local environments without mmaction.
    MoViNet = _MoViNetBackbone


__all__ = ["MoViNet"]
