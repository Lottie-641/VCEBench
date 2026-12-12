"""Multiclass focal loss registered into MMAction2 MODELS registry."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmaction.registry import MODELS


@MODELS.register_module()
class FocalLoss(nn.Module):
    """Multiclass focal loss for single-label classification."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        reduction: str = "mean",
        loss_weight: float = 1.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction='{reduction}'.")
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.reduction = reduction
        self.loss_weight = float(loss_weight)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        avg_factor: Optional[float] = None,
        reduction_override: Optional[str] = None,
        **kwargs,
    ) -> torch.Tensor:
        reduction = reduction_override if reduction_override is not None else self.reduction
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction='{reduction}'.")

        if pred.ndim != 2:
            raise ValueError(f"pred must have shape (N, C), got {tuple(pred.shape)}")

        target = target.long().reshape(-1)
        if target.numel() != pred.shape[0]:
            raise ValueError(
                f"target length ({target.numel()}) must match batch size ({pred.shape[0]})."
            )

        valid_mask = target != self.ignore_index
        if not torch.any(valid_mask):
            return pred.sum() * 0.0

        pred = pred[valid_mask]
        target = target[valid_mask]

        log_prob = F.log_softmax(pred, dim=1)
        log_pt = log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()

        focal_weight = (1.0 - pt).pow(self.gamma)
        alpha_weight = torch.full_like(pt, fill_value=self.alpha)
        loss = -alpha_weight * focal_weight * log_pt

        if weight is not None:
            weight = weight.reshape(-1)
            if weight.numel() != valid_mask.numel():
                raise ValueError(
                    f"weight length ({weight.numel()}) must match batch size ({valid_mask.numel()})."
                )
            loss = loss * weight[valid_mask].to(loss.dtype)

        if reduction == "sum":
            loss = loss.sum()
        elif reduction == "mean":
            if avg_factor is None:
                loss = loss.mean()
            else:
                loss = loss.sum() / float(avg_factor)

        return loss * self.loss_weight


@MODELS.register_module()
class MultiLabelBCELoss(nn.Module):
    """Multilabel BCEWithLogits loss for MMAction heads."""

    def __init__(
        self,
        reduction: str = "mean",
        loss_weight: float = 1.0,
        pos_weight: Optional[list[float]] = None,
    ) -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction='{reduction}'.")
        self.reduction = str(reduction)
        self.loss_weight = float(loss_weight)
        if pos_weight is None:
            self._pos_weight = None
        else:
            self._pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        avg_factor: Optional[float] = None,
        reduction_override: Optional[str] = None,
        **kwargs,
    ) -> torch.Tensor:
        reduction = reduction_override if reduction_override is not None else self.reduction
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Unsupported reduction='{reduction}'.")

        if pred.ndim != 2:
            raise ValueError(f"pred must have shape (N, C), got {tuple(pred.shape)}")

        if target.ndim == 1:
            target = target.reshape(-1, 1)
        elif target.ndim > 2:
            target = target.reshape(target.shape[0], -1)

        target = target.to(dtype=pred.dtype, device=pred.device)
        if target.shape != pred.shape:
            raise ValueError(
                f"target shape {tuple(target.shape)} must match pred shape {tuple(pred.shape)}."
            )

        pos_weight = None
        if self._pos_weight is not None:
            pos_weight = self._pos_weight.to(device=pred.device, dtype=pred.dtype)
            if pos_weight.numel() != pred.shape[1]:
                raise ValueError(
                    f"pos_weight length ({pos_weight.numel()}) must equal num_classes ({pred.shape[1]})."
                )

        loss = F.binary_cross_entropy_with_logits(
            pred,
            target,
            weight=None,
            pos_weight=pos_weight,
            reduction="none",
        )

        if weight is not None:
            weight = weight.to(device=pred.device, dtype=pred.dtype)
            if weight.ndim == 1:
                weight = weight.reshape(-1, 1)
            loss = loss * weight

        if reduction == "sum":
            loss = loss.sum()
        elif reduction == "mean":
            if avg_factor is None:
                loss = loss.mean()
            else:
                loss = loss.sum() / float(avg_factor)

        return loss * self.loss_weight


@MODELS.register_module()
class TwoHeadBCELoss(nn.Module):
    """Two-head BCEWithLogits loss: mean of blood and nonblood head losses."""

    def __init__(
        self,
        loss_weight: float = 1.0,
        pos_weight: Optional[list[float]] = None,
        max_pos_weight: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.loss_weight = float(loss_weight)
        del max_pos_weight
        if isinstance(pos_weight, str) and pos_weight.strip().lower() == "auto":
            pos_weight = None
        if pos_weight is None:
            self._pos_weight = None
        else:
            self._pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        avg_factor: Optional[float] = None,
        reduction_override: Optional[str] = None,
        **kwargs,
    ) -> torch.Tensor:
        if pred.ndim != 2 or pred.shape[1] != 2:
            raise ValueError(f"pred must have shape (N, 2), got {tuple(pred.shape)}")
        if target.ndim == 1:
            target = target.reshape(-1, 1)
        elif target.ndim > 2:
            target = target.reshape(target.shape[0], -1)
        target = target.to(dtype=pred.dtype, device=pred.device)
        if target.shape != pred.shape:
            raise ValueError(
                f"target shape {tuple(target.shape)} must match pred shape {tuple(pred.shape)}."
            )
        if weight is not None:
            raise ValueError("TwoHeadBCELoss does not support sample weights for this MVP protocol.")
        pos_weight = None
        if self._pos_weight is not None:
            pos_weight = self._pos_weight.to(device=pred.device, dtype=pred.dtype)
            if pos_weight.numel() != 2:
                raise ValueError(f"pos_weight length ({pos_weight.numel()}) must equal 2.")
        loss_blood = F.binary_cross_entropy_with_logits(
            pred[:, 0],
            target[:, 0],
            pos_weight=pos_weight[0:1] if pos_weight is not None else None,
            reduction="mean",
        )
        loss_nonblood = F.binary_cross_entropy_with_logits(
            pred[:, 1],
            target[:, 1],
            pos_weight=pos_weight[1:2] if pos_weight is not None else None,
            reduction="mean",
        )
        return ((loss_blood + loss_nonblood) / 2.0) * self.loss_weight
