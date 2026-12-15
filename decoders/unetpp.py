"""UNet++ (nested, dense skip connections) decoder over the four adapter levels."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .common import LEVEL_KEYS, DoubleConv


class UNetPPDecoder(nn.Module):
    """UNet++ decoder fusing the four backbone levels through a dense node grid.

    Nodes ``X^{i,j}`` live on a grid: row ``i`` is the feature level (row 0 is
    stride 4, row 3 is stride 32) and column ``j`` is the nesting depth. Column 0
    holds the backbone features; ``X^{i,j}`` (``j >= 1``) concatenates every node
    of its row with smaller ``j`` plus the upsampled ``X^{i+1,j-1}``. Row 3 has
    no computed nodes, leaving six: ``X^{2,1}``, ``X^{1,1}``, ``X^{1,2}``,
    ``X^{0,1}``, ``X^{0,2}`` and ``X^{0,3}``. Returns stride-4 logits from
    ``X^{0,3}``.
    """

    def __init__(self, embed_dim: int, num_classes: int, decoder_channels: Sequence[int] = (256, 128, 64, 32)):
        super().__init__()
        if len(decoder_channels) != 4:
            raise ValueError(f"decoder_channels must have 4 entries (one per level), got {len(decoder_channels)}")
        self.decoder_channels = tuple(decoder_channels)
        # Computed nodes bottom-up (row 2 -> 1 -> 0), left-to-right within a row.
        self.node_order = tuple(
            (i, j) for i in range(len(LEVEL_KEYS) - 2, -1, -1) for j in range(1, len(LEVEL_KEYS) - i)
        )
        self.nodes = nn.ModuleDict(
            {
                f"x_{i}_{j}": DoubleConv(self._node_in_channels(embed_dim, i, j), self.decoder_channels[i])
                for i, j in self.node_order
            }
        )
        self.classifier = nn.Conv2d(self.decoder_channels[0], num_classes, 1)

    def _node_in_channels(self, embed_dim: int, i: int, j: int) -> int:
        # Same-row inputs: X^{i,0} (embed_dim) and X^{i,1..j-1} (decoder_channels[i]).
        same_row = embed_dim + (j - 1) * self.decoder_channels[i]
        # Vertical input: raw level i+1 features at j == 1, else the node below.
        vertical = embed_dim if j == 1 else self.decoder_channels[i + 1]
        return same_row + vertical

    def forward(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        xs: dict[int, dict[int, torch.Tensor]] = {i: {0: feats[key]} for i, key in enumerate(LEVEL_KEYS)}
        for i, j in self.node_order:
            vertical = xs[i + 1][j - 1]
            size = xs[i][0].shape[-2:]
            if vertical.shape[-2:] != size:
                vertical = F.interpolate(vertical, size=size, mode="bilinear", align_corners=False)
            inputs = [xs[i][k] for k in range(j)] + [vertical]
            xs[i][j] = self.nodes[f"x_{i}_{j}"](torch.cat(inputs, dim=1))
        return self.classifier(xs[0][3])
