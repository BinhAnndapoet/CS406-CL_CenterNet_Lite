from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .backbone import LightweightBackbone
from .detection_head import CenterDetectionHead
from .fpn import LightweightFPN


class CLCenterNetLite(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        if config.get("pretrained", False) or config.get("load_external_weights", False):
            raise ValueError("CL-CenterNet-Lite only supports random initialization")
        channels = list(config.get("backbone_channels", [24, 32, 64, 128, 192]))
        self.backbone = LightweightBackbone(
            input_channels=int(config.get("input_channels", 2)),
            channels=channels,
            blocks_per_stage=int(config.get("blocks_per_stage", 2)),
        )
        fpn_channels = int(config.get("fpn_channels", 96))
        self.fpn = LightweightFPN(self.backbone.out_channels, fpn_channels)
        self.head = CenterDetectionHead(
            fpn_channels,
            hidden_channels=int(config.get("head_channels", 64)),
            num_classes=int(config.get("num_classes", 1)),
        )
        self.stride = int(config.get("detection_stride", 4))
        self.initialize_weights()

    def initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.constant_(self.head.heatmap[-1].bias, -2.19)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        p2, _, _, _ = self.fpn(self.backbone(inputs))
        return self.head(p2)


def build_model(config: dict[str, Any]) -> CLCenterNetLite:
    return CLCenterNetLite(config)

