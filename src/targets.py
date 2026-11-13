from __future__ import annotations

import math

import torch


def gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> float:
    a1, b1 = 1.0, height + width
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    radius1 = (b1 + math.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))) / 2.0
    a2, b2 = 4.0, 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    radius2 = (b2 + math.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))) / 2.0
    a3, b3 = 4.0 * min_overlap, -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    radius3 = (b3 + math.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))) / 2.0
    return max(0.0, min(radius1, radius2, radius3))


def draw_gaussian(heatmap: torch.Tensor, center_x: int, center_y: int, radius: int) -> None:
    diameter = 2 * radius + 1
    sigma = max(diameter / 6.0, 1e-6)
    coordinates = torch.arange(diameter, dtype=heatmap.dtype, device=heatmap.device) - radius
    gaussian = torch.exp(-(coordinates[:, None] ** 2 + coordinates[None, :] ** 2) / (2.0 * sigma**2))
    height, width = heatmap.shape
    left, right = min(center_x, radius), min(width - center_x - 1, radius)
    top, bottom = min(center_y, radius), min(height - center_y - 1, radius)
    masked_heatmap = heatmap[center_y - top : center_y + bottom + 1, center_x - left : center_x + right + 1]
    masked_gaussian = gaussian[radius - top : radius + bottom + 1, radius - left : radius + right + 1]
    torch.maximum(masked_heatmap, masked_gaussian, out=masked_heatmap)


class CenterTargetEncoder:
    def __init__(self, output_size: int, stride: int = 4, max_objects: int = 32):
        self.output_size = output_size
        self.stride = stride
        self.max_objects = max_objects

    def encode(self, boxes: torch.Tensor) -> dict[str, torch.Tensor]:
        device = boxes.device
        heatmap = torch.zeros((1, self.output_size, self.output_size), dtype=torch.float32, device=device)
        indices = torch.zeros(self.max_objects, dtype=torch.long, device=device)
        mask = torch.zeros(self.max_objects, dtype=torch.bool, device=device)
        sizes = torch.zeros((self.max_objects, 2), dtype=torch.float32, device=device)
        offsets = torch.zeros((self.max_objects, 2), dtype=torch.float32, device=device)
        gt_boxes = torch.zeros((self.max_objects, 4), dtype=torch.float32, device=device)
        collisions = torch.zeros((), dtype=torch.float32, device=device)
        if boxes.numel() == 0:
            return {"heatmap": heatmap, "indices": indices, "mask": mask, "sizes": sizes, "offsets": offsets, "boxes": gt_boxes, "collisions": collisions}

        boxes_feature = boxes.float() / self.stride
        widths = boxes_feature[:, 2] - boxes_feature[:, 0]
        heights = boxes_feature[:, 3] - boxes_feature[:, 1]
        valid = (widths > 0) & (heights > 0) & torch.isfinite(boxes_feature).all(dim=1)
        boxes_feature = boxes_feature[valid]
        widths, heights = widths[valid], heights[valid]
        if not len(boxes_feature):
            return {"heatmap": heatmap, "indices": indices, "mask": mask, "sizes": sizes, "offsets": offsets, "boxes": gt_boxes, "collisions": collisions}

        order = torch.argsort(widths * heights, descending=True)
        occupied: set[int] = set()
        object_index = 0
        for source_index in order.tolist():
            if object_index >= self.max_objects:
                break
            box = boxes_feature[source_index]
            width, height = float(widths[source_index]), float(heights[source_index])
            center = torch.stack([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
            center_int = center.floor().long()
            x, y = int(center_int[0]), int(center_int[1])
            if not (0 <= x < self.output_size and 0 <= y < self.output_size):
                continue
            radius = max(0, int(gaussian_radius(height, width)))
            draw_gaussian(heatmap[0], x, y, radius)
            flat_index = y * self.output_size + x
            if flat_index in occupied:
                collisions += 1
                continue
            occupied.add(flat_index)
            indices[object_index] = flat_index
            mask[object_index] = True
            sizes[object_index] = torch.tensor([width, height], device=device)
            offsets[object_index] = center - center_int.float()
            gt_boxes[object_index] = box
            object_index += 1
        return {"heatmap": heatmap, "indices": indices, "mask": mask, "sizes": sizes, "offsets": offsets, "boxes": gt_boxes, "collisions": collisions}

    def encode_batch(self, targets: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
        encoded = [self.encode(target["boxes"].to(device)) for target in targets]
        return {key: torch.stack([item[key] for item in encoded]) for key in encoded[0]}
