"""SegFormer-style decoder over the four ``DINOv3_Adapter`` levels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .common import LEVEL_STRIDES


class SegFormerDecoder(nn.Module):
    """SegFormer-style decoder over the four backbone levels.

    Each level is projected to ``hidden_dim`` with a 1x1 convolution, resized to
    the finest level's resolution, concatenated, and fused by a 1x1 convolution
    before the classifier. Returns stride-4 logits.
    """

    def __init__(self, embed_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(embed_dim, hidden_dim, 1) for _ in LEVEL_STRIDES])
        self.fuse = nn.Sequential(
            nn.Conv2d(len(LEVEL_STRIDES) * hidden_dim, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.classifier = nn.Conv2d(hidden_dim, num_classes, 1)

    def forward(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        keys = sorted(LEVEL_STRIDES, key=LEVEL_STRIDES.get)
        projected = [proj(feats[key]) for proj, key in zip(self.projections, keys)]
        size = projected[0].shape[-2:]
        resized = [
            p if p.shape[-2:] == size else F.interpolate(p, size=size, mode="bilinear", align_corners=False)
            for p in projected
        ]
        return self.classifier(self.fuse(torch.cat(resized, dim=1)))
