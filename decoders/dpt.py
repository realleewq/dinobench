"""DPT decoder over the four same-resolution ViT feature maps."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class _Reassemble(nn.Module):
    """Project each ViT map and rescale it from stride 16 to strides 4/8/16/32."""

    def __init__(self, in_channels: int, out_channels: Sequence[int], use_batchnorm: bool = False):
        super().__init__()
        self.norms = nn.ModuleList(
            [nn.BatchNorm2d(in_channels) if use_batchnorm else nn.Identity() for _ in out_channels]
        )
        self.projects = nn.ModuleList([nn.Conv2d(in_channels, c, 1) for c in out_channels])
        c0, c1, _, c3 = out_channels
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(c0, c0, kernel_size=4, stride=4),
                nn.ConvTranspose2d(c1, c1, kernel_size=2, stride=2),
                nn.Identity(),
                nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1),
            ]
        )

    def forward(self, feats: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return [
            resize(project(norm(feat)))
            for norm, project, resize, feat in zip(self.norms, self.projects, self.resize_layers, feats)
        ]


class _ResidualConvUnit(nn.Module):
    """Pre-activation residual unit: ReLU-3x3-ReLU-3x3 plus the input."""

    def __init__(self, channels: int):
        super().__init__()
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(x)
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)
        return out + x


class _DPTFusionBlock(nn.Module):
    """Fuse a skip feature into the running state, then optionally upsample 2x."""

    def __init__(self, channels: int, upsample: bool = True, use_skip: bool = True):
        super().__init__()
        self.upsample = upsample
        self.rcu1 = _ResidualConvUnit(channels) if use_skip else None
        self.rcu2 = _ResidualConvUnit(channels)

    def forward(self, state: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None and self.rcu1 is not None:
            if skip.shape[-2:] != state.shape[-2:]:
                skip = F.interpolate(skip, size=state.shape[-2:], mode="bilinear", align_corners=False)
            state = state + self.rcu1(skip)
        state = self.rcu2(state)
        if self.upsample:
            state = F.interpolate(state, scale_factor=2, mode="bilinear", align_corners=False)
        return state


class DPTDecoder(nn.Module):
    """DPT (Dense Prediction Transformer) decoder.

    Consumes four same-resolution feature maps from
    ``backbone.get_intermediate_layers(x, n=<4 blocks>, reshape=True,
    return_class_token=False, norm=True)`` (stride 16 for patch size 16).
    Reassembles them to strides 4/8/16/32, fuses them coarse-to-fine, and
    returns stride-4 logits.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: int = 256,
        post_process_channels: Sequence[int] | None = None,
        use_batchnorm: bool = False,
    ):
        super().__init__()
        if post_process_channels is None:
            post_process_channels = [in_channels // 8, in_channels // 4, in_channels // 2, in_channels]
        if len(post_process_channels) != 4:
            raise ValueError(
                f"post_process_channels must have 4 entries (one per level), got {len(post_process_channels)}"
            )
        self.reassemble = _Reassemble(in_channels, post_process_channels, use_batchnorm)
        self.convs = nn.ModuleList([nn.Conv2d(c, channels, 3, padding=1, bias=False) for c in post_process_channels])
        # Coarse-to-fine fusion: the finest block must not upsample, so that the
        # output stays at stride 4.
        self.fusion_blocks = nn.ModuleList(
            [_DPTFusionBlock(channels, upsample=i < 3, use_skip=i > 0) for i in range(4)]
        )
        self.classifier = nn.Conv2d(channels, num_classes, 1)

    def forward(self, feats: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(feats) != 4:
            raise ValueError(f"DPTDecoder expects 4 same-resolution feature maps, got {len(feats)}")
        x = [conv(feat) for conv, feat in zip(self.convs, self.reassemble(feats))]
        out = self.fusion_blocks[0](x[-1])
        for i in range(1, len(self.fusion_blocks)):
            out = self.fusion_blocks[i](out, x[-(i + 1)])
        return self.classifier(out)
