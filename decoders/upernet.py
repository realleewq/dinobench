"""UPerNet decoder over the four ``DINOv3_Adapter`` levels."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .common import ConvBNAct


class _PPM(nn.Module):
    """Pyramid pooling module.

    Each branch averages a level into a fixed-size grid, projects it to
    ``channels`` with a 1x1 convolution and resizes it back to the input
    resolution. The input feature is concatenated with all pooled branches.
    """

    def __init__(self, in_channels: int, channels: int, pool_bins: Sequence[int], use_batchnorm: bool):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(bin_size),
                    ConvBNAct(in_channels, channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm),
                )
                for bin_size in pool_bins
            ]
        )
        self.out_channels = in_channels + len(pool_bins) * channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        pooled = [
            F.interpolate(branch(x), size=size, mode="bilinear", align_corners=False)
            for branch in self.branches
        ]
        return torch.cat([x, *pooled], dim=1)


class UPerNetDecoder(nn.Module):
    """UPerNet decoder with stride-4 output.

    The pyramid pooling module runs on level "4" (stride 32); levels "4".."1"
    are then fused top-down through an FPN with 1x1 lateral projections and
    3x3 output convolutions. A 3x3 fusion conv, dropout and a 1x1 classifier
    produce the stride-4 logits.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        channels: int = 256,
        pool_bins: Sequence[int] = (1, 2, 3, 6),
        dropout: float = 0.1,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        self.ppm = _PPM(embed_dim, channels, pool_bins, use_batchnorm)
        self.fpn_in = nn.ModuleList(
            [
                ConvBNAct(
                    self.ppm.out_channels,
                    channels,
                    kernel_size=1,
                    padding=0,
                    use_batchnorm=use_batchnorm,
                )
            ]
            + [
                ConvBNAct(embed_dim, channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm)
                for _ in range(3)
            ]
        )
        self.fpn_out = nn.ModuleList(
            [ConvBNAct(channels, channels, use_batchnorm=use_batchnorm) for _ in range(4)]
        )
        self.fuse = ConvBNAct(channels, channels, use_batchnorm=use_batchnorm)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Conv2d(channels, num_classes, 1)

    def forward(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        levels = [feats["4"], feats["3"], feats["2"], feats["1"]]

        x = self.fpn_out[0](self.fpn_in[0](self.ppm(levels[0])))
        for index, level in enumerate(levels[1:], start=1):
            lateral = self.fpn_in[index](level)
            if x.shape[-2:] != lateral.shape[-2:]:
                x = F.interpolate(x, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            x = self.fpn_out[index](lateral + x)
        return self.classifier(self.dropout(self.fuse(x)))
