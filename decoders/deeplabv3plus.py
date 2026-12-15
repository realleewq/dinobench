"""DeepLabV3+ decoder over the four ``DINOv3_Adapter`` levels."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .common import ConvBNAct


class _ASPP(nn.Module):
    """Atrous spatial pyramid pooling.

    A 1x1 branch, one dilated 3x3 branch per rate, and an image-level branch
    (global average pooling) whose output is bilinearly resized back to the
    input resolution. The five branches are concatenated and projected.
    """

    def __init__(self, in_channels: int, out_channels: int, rates: Sequence[int], use_batchnorm: bool):
        super().__init__()
        self.branches = nn.ModuleList(
            [ConvBNAct(in_channels, out_channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm)]
            + [
                ConvBNAct(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=rate,
                    dilation=rate,
                    use_batchnorm=use_batchnorm,
                )
                for rate in rates
            ]
        )
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNAct(in_channels, out_channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm),
        )
        self.project = ConvBNAct(
            (len(rates) + 2) * out_channels, out_channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        global_feat = F.interpolate(self.global_branch(x), size=size, mode="bilinear", align_corners=False)
        return self.project(torch.cat([branch(x) for branch in self.branches] + [global_feat], dim=1))


class DeepLabV3PlusDecoder(nn.Module):
    """DeepLabV3+ decoder with output stride 16 and stride-4 output.

    ASPP runs on level "3" (stride 16) with the standard OS=16 rates; its output
    is upsampled and fused with a 1x1-reduced level "1" (stride 4) low-level
    branch, then refined by two 3x3 convolutions. Returns stride-4 logits.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        aspp_channels: int = 256,
        low_level_channels: int = 48,
        atrous_rates: Sequence[int] = (6, 12, 18),
        use_batchnorm: bool = True,
    ):
        super().__init__()
        self.aspp = _ASPP(embed_dim, aspp_channels, atrous_rates, use_batchnorm)
        self.low_level = ConvBNAct(embed_dim, low_level_channels, kernel_size=1, padding=0, use_batchnorm=use_batchnorm)
        self.fuse = nn.Sequential(
            ConvBNAct(low_level_channels + aspp_channels, aspp_channels, use_batchnorm=use_batchnorm),
            ConvBNAct(aspp_channels, aspp_channels, use_batchnorm=use_batchnorm),
        )
        self.classifier = nn.Conv2d(aspp_channels, num_classes, 1)

    def forward(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        low = self.low_level(feats["1"])
        x = self.aspp(feats["3"])
        if x.shape[-2:] != low.shape[-2:]:
            x = F.interpolate(x, size=low.shape[-2:], mode="bilinear", align_corners=False)
        return self.classifier(self.fuse(torch.cat([x, low], dim=1)))
