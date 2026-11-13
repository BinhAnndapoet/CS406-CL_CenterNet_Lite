from __future__ import annotations

import torch
import torch.nn.functional as functional

from .losses import gather_at_indices


def decode_predictions(
    predictions: dict[str, torch.Tensor],
    stride: int = 4,
    topk: int = 100,
    score_threshold: float = 0.2,
    nms_iou_threshold: float | None = 0.5,
    image_size: int | tuple[int, int] | None = None,
) -> list[dict[str, torch.Tensor]]:
    heatmap = predictions["heatmap_logits"].sigmoid()
    pooled = functional.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
    heatmap = heatmap * heatmap.eq(pooled)
    batch, classes, height, width = heatmap.shape
    count = min(int(topk), classes * height * width)
    scores, indices = torch.topk(heatmap.reshape(batch, -1), count)
    spatial_indices = indices % (height * width)
    class_ids = torch.div(indices, height * width, rounding_mode="floor")
    sizes = gather_at_indices(predictions["size"], spatial_indices)
    offsets = gather_at_indices(predictions["offset"], spatial_indices)
    x = (spatial_indices % width).float() + offsets[..., 0]
    y = torch.div(spatial_indices, width, rounding_mode="floor").float() + offsets[..., 1]
    box_width = sizes[..., 0]
    box_height = sizes[..., 1]
    boxes = torch.stack(
        [x - box_width / 2.0, y - box_height / 2.0, x + box_width / 2.0, y + box_height / 2.0],
        dim=-1,
    ) * stride

    if image_size is None:
        image_height, image_width = height * stride, width * stride
    elif isinstance(image_size, int):
        image_height = image_width = image_size
    else:
        image_height, image_width = image_size
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clamp(0, image_width - 1)
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clamp(0, image_height - 1)

    results: list[dict[str, torch.Tensor]] = []
    for batch_index in range(batch):
        keep = scores[batch_index] >= score_threshold
        current_boxes = boxes[batch_index][keep]
        current_scores = scores[batch_index][keep]
        current_labels = class_ids[batch_index][keep] + 1
        valid = (current_boxes[:, 2] > current_boxes[:, 0]) & (current_boxes[:, 3] > current_boxes[:, 1])
        current_boxes, current_scores, current_labels = current_boxes[valid], current_scores[valid], current_labels[valid]
        if nms_iou_threshold is not None and len(current_boxes):
            try:
                from torchvision.ops import batched_nms

                selected = batched_nms(current_boxes, current_scores, current_labels, float(nms_iou_threshold))
                current_boxes, current_scores, current_labels = (
                    current_boxes[selected], current_scores[selected], current_labels[selected]
                )
            except (ImportError, RuntimeError):
                pass
        results.append({"boxes": current_boxes, "scores": current_scores, "labels": current_labels})
    return results
