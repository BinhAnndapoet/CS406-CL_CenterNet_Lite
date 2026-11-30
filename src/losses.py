from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn


def modified_focal_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Keep this loss in FP32 even when the model forward pass uses autocast.
    # In FP16, 1 - 1e-4 can round to exactly 1, making log(1 - p) = -inf.
    logits = logits.float()
    targets = targets.float()
    predictions = logits.sigmoid()
    positive = targets.eq(1.0)
    negative = targets.lt(1.0)
    negative_weights = torch.pow(1.0 - targets, 4.0)
    # log-sigmoid forms are numerically stable for very positive/negative logits.
    positive_loss = functional.logsigmoid(logits) * torch.pow(1.0 - predictions, 2.0) * positive
    negative_loss = functional.logsigmoid(-logits) * torch.pow(predictions, 2.0) * negative_weights * negative
    positive_count = positive.sum()
    if positive_count > 0:
        return -(positive_loss.sum() + negative_loss.sum()) / positive_count
    return -negative_loss.sum()


def gather_at_indices(feature: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch, channels, _, _ = feature.shape
    flattened = feature.view(batch, channels, -1).permute(0, 2, 1).contiguous()
    expanded = indices.unsqueeze(-1).expand(-1, -1, channels)
    return flattened.gather(1, expanded)


def aligned_giou_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    intersection_min = torch.maximum(predicted[:, :2], target[:, :2])
    intersection_max = torch.minimum(predicted[:, 2:], target[:, 2:])
    intersection = (intersection_max - intersection_min).clamp(min=0).prod(dim=1)
    predicted_area = (predicted[:, 2:] - predicted[:, :2]).clamp(min=0).prod(dim=1)
    target_area = (target[:, 2:] - target[:, :2]).clamp(min=0).prod(dim=1)
    union = predicted_area + target_area - intersection
    iou = intersection / union.clamp(min=1e-7)
    enclosing_min = torch.minimum(predicted[:, :2], target[:, :2])
    enclosing_max = torch.maximum(predicted[:, 2:], target[:, 2:])
    enclosing_area = (enclosing_max - enclosing_min).clamp(min=0).prod(dim=1)
    giou = iou - (enclosing_area - union) / enclosing_area.clamp(min=1e-7)
    return (1.0 - giou).mean()


class CenterNetLoss(nn.Module):
    def __init__(self, config: dict, output_width: int):
        super().__init__()
        self.lambda_size = float(config.get("lambda_size", 0.1))
        self.lambda_offset = float(config.get("lambda_offset", 1.0))
        self.use_giou = bool(config.get("use_giou", False))
        self.lambda_giou = float(config.get("lambda_giou", 0.2))
        self.output_width = output_width

    def forward(self, predictions: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        heatmap_loss = modified_focal_loss(predictions["heatmap_logits"], targets["heatmap"])
        predicted_size = gather_at_indices(predictions["size"], targets["indices"])
        predicted_offset = gather_at_indices(predictions["offset"], targets["indices"])
        mask = targets["mask"]
        if mask.any():
            size_loss = functional.smooth_l1_loss(predicted_size[mask], targets["sizes"][mask], reduction="mean")
            offset_loss = functional.smooth_l1_loss(predicted_offset[mask], targets["offsets"][mask], reduction="mean")
        else:
            size_loss = predictions["size"].sum() * 0.0
            offset_loss = predictions["offset"].sum() * 0.0

        giou_loss = predictions["size"].sum() * 0.0
        if self.use_giou and mask.any():
            x = (targets["indices"] % self.output_width).float()
            y = torch.div(targets["indices"], self.output_width, rounding_mode="floor").float()
            centers = torch.stack([x, y], dim=-1) + predicted_offset
            half_size = predicted_size / 2.0
            predicted_boxes = torch.cat([centers - half_size, centers + half_size], dim=-1)
            giou_loss = aligned_giou_loss(predicted_boxes[mask], targets["boxes"][mask])

        total = heatmap_loss + self.lambda_size * size_loss + self.lambda_offset * offset_loss
        if self.use_giou:
            total = total + self.lambda_giou * giou_loss
        return {
            "loss": total,
            "heatmap_loss": heatmap_loss.detach(),
            "size_loss": size_loss.detach(),
            "offset_loss": offset_loss.detach(),
            "giou_loss": giou_loss.detach(),
        }

