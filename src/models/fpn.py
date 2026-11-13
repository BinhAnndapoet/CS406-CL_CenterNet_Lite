from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn


class LightweightFPN(nn.Module):
    def __init__(self, input_channels: list[int], output_channels: int = 96):
        super().__init__()
        if len(input_channels) != 4:
            raise ValueError("FPN expects C2, C3, C4, C5 channel dimensions")
        self.lateral = nn.ModuleList(nn.Conv2d(channel, output_channels, 1) for channel in input_channels)
        self.smooth = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.SiLU(inplace=True),
            )
            for _ in input_channels
        )

    def forward(self, features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        c2, c3, c4, c5 = features
        p5 = self.lateral[3](c5)
        p4 = self.lateral[2](c4) + functional.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral[1](c3) + functional.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lateral[0](c2) + functional.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        pyramids = (p2, p3, p4, p5)
        return tuple(layer(feature) for layer, feature in zip(self.smooth, pyramids))

