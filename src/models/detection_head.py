from __future__ import annotations

import torch
from torch import nn


def _head(in_channels: int, hidden_channels: int, output_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(hidden_channels),
        nn.SiLU(inplace=True),
        nn.Conv2d(hidden_channels, output_channels, 1),
    )


class CenterDetectionHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, num_classes: int = 1):
        super().__init__()
        self.heatmap = _head(in_channels, hidden_channels, num_classes)
        self.size = _head(in_channels, hidden_channels, 2)
        self.offset = _head(in_channels, hidden_channels, 2)

    def forward(self, feature: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "heatmap_logits": self.heatmap(feature),
            "size": torch.nn.functional.softplus(self.size(feature)),
            "offset": torch.sigmoid(self.offset(feature)),
        }

