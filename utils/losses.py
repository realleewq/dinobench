"""Segmentation losses that take raw logits.

Multi-class losses expect logits ``(B, C, H, W)`` and class-index targets
``(B, H, W)``; binary losses expect a single-channel logit map ``(B, 1, H, W)``
(or ``(B, H, W)``) and 0/1 targets.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["DiceLoss", "FocalLoss", "CrossEntropyDiceLoss"]

Alpha = Union[float, Sequence[float]]


class DiceLoss(nn.Module):
    """Soft Dice loss, averaged over the batch and classes.

    Args:
        mode: ``"multiclass"`` (softmax over channels, class-index targets) or
            ``"binary"`` (sigmoid, 0/1 targets).
        smooth: Term added to numerator and denominator; also keeps classes
            with no pixels from contributing a loss.
        ignore_index: Target value excluded from the loss. ``None`` uses every
            pixel.
    """

    def __init__(self, mode: str = "multiclass", smooth: float = 1.0, ignore_index: Optional[int] = None):
        super().__init__()
        if mode not in ("multiclass", "binary"):
            raise ValueError(f"mode must be 'multiclass' or 'binary', got {mode!r}")
        self.mode = mode
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.mode == "binary":
            return self._binary(logits, target)
        return self._multiclass(logits, target)

    def _binary(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        if probs.dim() == target.dim() + 1 and probs.size(1) == 1:
            probs = probs.squeeze(1)
        target = target.to(probs.dtype)
        if self.ignore_index is not None:
            valid = target != self.ignore_index
            probs, target = probs[valid], target[valid]
        intersection = (probs * target).sum()
        cardinality = probs.sum() + target.sum()
        return 1 - (2 * intersection + self.smooth) / (cardinality + self.smooth)

    def _multiclass(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        target = target.long()
        valid = target != self.ignore_index if self.ignore_index is not None else None
        if valid is not None:
            target = target.masked_fill(~valid, 0)
        one_hot = F.one_hot(target, logits.size(1)).permute(0, 3, 1, 2).to(probs.dtype)
        if valid is not None:
            probs = probs * valid.unsqueeze(1)
            one_hot = one_hot * valid.unsqueeze(1)
        intersection = (probs * one_hot).sum(dim=(2, 3))
        cardinality = probs.sum(dim=(2, 3)) + one_hot.sum(dim=(2, 3))
        return 1 - ((2 * intersection + self.smooth) / (cardinality + self.smooth)).mean()


class CrossEntropyDiceLoss(nn.Module):
    """Cross-entropy plus soft Dice, both on raw logits.

    ``ce_weight * CE + dice_weight * Dice``; the cross-entropy term keeps a
    per-pixel gradient on rare classes (Dice alone tends to suppress classes
    that are absent from most images). ``ignore_index`` is honoured by both
    terms: multiclass CE ignores those target pixels, and the Dice term masks
    them.

    Args:
        mode: ``"multiclass"`` (softmax over channels, class-index targets) or
            ``"binary"`` (sigmoid, 0/1 targets).
        ce_weight: Weight of the cross-entropy term (default 0.5).
        dice_weight: Weight of the Dice term (default 0.5).
        ignore_index: Target value excluded from both terms.
        smooth: Smoothing term passed to :class:`DiceLoss`.
    """

    def __init__(
        self,
        mode: str = "multiclass",
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: Optional[int] = None,
        smooth: float = 1.0,
    ):
        super().__init__()
        if mode not in ("multiclass", "binary"):
            raise ValueError(f"mode must be 'multiclass' or 'binary', got {mode!r}")
        if ce_weight < 0 or dice_weight < 0 or (ce_weight == 0 and dice_weight == 0):
            raise ValueError(
                f"weights must be non-negative and not both zero, got "
                f"ce_weight={ce_weight}, dice_weight={dice_weight}"
            )
        self.mode = mode
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.dice = DiceLoss(mode=mode, smooth=smooth, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice = self.dice(logits, target)
        if self.mode == "binary":
            if logits.dim() == target.dim() + 1 and logits.size(1) == 1:
                logits = logits.squeeze(1)
            target = target.to(logits.dtype)
            ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            if self.ignore_index is not None:
                ce = ce[target != self.ignore_index]
            ce = ce.mean()
        else:
            ignore = self.ignore_index if self.ignore_index is not None else -100
            ce = F.cross_entropy(logits, target.long(), ignore_index=ignore)
        if self.ce_weight == 0:
            return self.dice_weight * dice
        if self.dice_weight == 0:
            return self.ce_weight * ce
        return self.ce_weight * ce + self.dice_weight * dice


class FocalLoss(nn.Module):
    """Focal loss ``-alpha_t * (1 - p_t) ** gamma * log(p_t)``, averaged over pixels.

    Args:
        mode: ``"multiclass"`` (softmax over channels, class-index targets) or
            ``"binary"`` (sigmoid, 0/1 targets).
        alpha: Optional class balance weight: a per-class sequence for
            multiclass, or a scalar weighting the positive class for binary
            (``alpha_t = alpha * t + (1 - alpha) * (1 - t)``).
        gamma: Focusing parameter; ``0`` reduces the loss to cross entropy.
        ignore_index: Target value excluded from the loss. ``None`` uses every
            pixel.
    """

    def __init__(
        self,
        mode: str = "multiclass",
        alpha: Optional[Alpha] = None,
        gamma: float = 2.0,
        ignore_index: Optional[int] = None,
    ):
        super().__init__()
        if mode not in ("multiclass", "binary"):
            raise ValueError(f"mode must be 'multiclass' or 'binary', got {mode!r}")
        self.mode = mode
        self.alpha = torch.as_tensor(alpha, dtype=torch.float32) if alpha is not None else None
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.mode == "binary":
            return self._binary(logits, target)
        return self._multiclass(logits, target)

    def _multiclass(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.long()
        valid = target != self.ignore_index if self.ignore_index is not None else None
        safe_target = target.masked_fill(~valid, 0) if valid is not None else target
        log_pt = F.log_softmax(logits, dim=1).gather(1, safe_target.unsqueeze(1)).squeeze(1)
        loss = (1 - log_pt.exp()) ** self.gamma * -log_pt
        if self.alpha is not None:
            alpha = self.alpha.to(logits.device)
            loss = (alpha[safe_target] if alpha.dim() else alpha) * loss
        if valid is not None:
            loss = loss[valid]
        return loss.mean()

    def _binary(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.dim() == target.dim() + 1 and logits.size(1) == 1:
            logits = logits.squeeze(1)
        target = target.to(logits.dtype)
        if self.ignore_index is not None:
            valid = target != self.ignore_index
            logits, target = logits[valid], target[valid]
        log_pt = target * F.logsigmoid(logits) + (1 - target) * F.logsigmoid(-logits)
        loss = (1 - log_pt.exp()) ** self.gamma * -log_pt
        if self.alpha is not None:
            alpha = self.alpha.to(logits.device)
            loss = (alpha * target + (1 - alpha) * (1 - target)) * loss
        return loss.mean()
