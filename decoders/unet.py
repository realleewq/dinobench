"""UNet-style decoder over the four ``DINOv3_Adapter`` levels."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .common import DoubleConv


class UNetDecoder(nn.Module):
    """UNet-style decoder fusing the four backbone levels with skip connections.

    Starts from the coarsest level ("4", stride 32), doubles the resolution at
    each stage and concatenates the matching backbone level before refining with
    two convolutions. Returns stride-4 logits.
    """

    def __init__(self, embed_dim: int, num_classes: int, dims: Sequence[int] = (512, 256, 128, 64)):
        super().__init__()
        if len(dims) != 4:
            raise ValueError(f"dims must have 4 entries (one per level), got {len(dims)}")
        d0, d1, d2, d3 = dims
        # Deepest stage sees the concatenation of the upsampled coarser map and level "3".
        self.stages = nn.ModuleList(
            [
                DoubleConv(2 * embed_dim, d0),
                DoubleConv(d0 + embed_dim, d1),
                DoubleConv(d1 + embed_dim, d2),
                DoubleConv(d2, d3),
            ]
        )
        self.classifier = nn.Conv2d(d3, num_classes, 1)

    def forward(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        x = feats["4"]
        for stage, key in zip(self.stages[:-1], ("3", "2", "1")):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = stage(torch.cat([x, feats[key]], dim=1))
        return self.classifier(self.stages[-1](x))
