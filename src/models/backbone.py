from __future__ import annotations

import torch
from torch import nn


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv2(self.conv1(inputs)) + self.skip(inputs))


class LightweightBackbone(nn.Module):
    """Five-level residual CNN. C2, C3, C4 and C5 have strides 4–32."""

    def __init__(self, input_channels: int = 2, channels: list[int] | None = None, blocks_per_stage: int = 2):
        super().__init__()
        channels = channels or [24, 32, 64, 128, 192]
        if len(channels) != 5:
            raise ValueError("backbone_channels must contain five values")
        self.stem = ConvNormAct(input_channels, channels[0], 3, stride=2)
        self.c2 = self._stage(channels[0], channels[1], blocks_per_stage, stride=2)
        self.c3 = self._stage(channels[1], channels[2], blocks_per_stage, stride=2)
        self.c4 = self._stage(channels[2], channels[3], blocks_per_stage, stride=2)
        self.c5 = self._stage(channels[3], channels[4], blocks_per_stage, stride=2)
        self.out_channels = channels[1:]

    @staticmethod
    def _stage(in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers: list[nn.Module] = [ResidualBlock(in_channels, out_channels, stride)]
        layers.extend(ResidualBlock(out_channels, out_channels) for _ in range(max(1, blocks) - 1))
        return nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        stem = self.stem(inputs)
        c2 = self.c2(stem)
        c3 = self.c3(c2)
        c4 = self.c4(c3)
        c5 = self.c5(c4)
        return c2, c3, c4, c5

