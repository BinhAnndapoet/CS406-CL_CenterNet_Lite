from __future__ import annotations

import math
import random

import cv2
import numpy as np


def clip_and_filter_boxes(boxes: np.ndarray, width: int, height: int, min_size: float = 1.0) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if not len(boxes):
        return boxes
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)
    valid = (boxes[:, 2] - boxes[:, 0] >= min_size) & (boxes[:, 3] - boxes[:, 1] >= min_size)
    return boxes[valid]


class DetectionAugment:
    """Small, anatomy-preserving transforms with synchronized xyxy boxes."""

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.flip_probability = float(config.get("horizontal_flip", 0.0))
        self.rotation = float(config.get("rotation_degrees", 0.0))
        self.shift = float(config.get("shift_fraction", 0.0))
        self.scale = float(config.get("scale_fraction", 0.0))
        self.brightness_contrast = float(config.get("brightness_contrast", 0.0))

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, width = image.shape[:2]
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        if random.random() < self.flip_probability:
            image = np.ascontiguousarray(image[:, ::-1])
            if len(boxes):
                old_x1 = boxes[:, 0].copy()
                boxes[:, 0] = width - boxes[:, 2]
                boxes[:, 2] = width - old_x1

        if self.rotation or self.shift or self.scale:
            angle = random.uniform(-self.rotation, self.rotation)
            scale = random.uniform(1.0 - self.scale, 1.0 + self.scale)
            shift_x = random.uniform(-self.shift, self.shift) * width
            shift_y = random.uniform(-self.shift, self.shift) * height
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
            matrix[:, 2] += [shift_x, shift_y]
            image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if len(boxes):
                corners = np.stack(
                    [
                        boxes[:, [0, 1]], boxes[:, [2, 1]],
                        boxes[:, [2, 3]], boxes[:, [0, 3]],
                    ],
                    axis=1,
                )
                homogeneous = np.concatenate([corners, np.ones((*corners.shape[:2], 1), dtype=np.float32)], axis=2)
                transformed = homogeneous @ matrix.T
                boxes = np.concatenate([transformed.min(axis=1), transformed.max(axis=1)], axis=1)

        if self.brightness_contrast > 0:
            alpha = random.uniform(1.0 - self.brightness_contrast, 1.0 + self.brightness_contrast)
            beta = random.uniform(-self.brightness_contrast, self.brightness_contrast) * 255.0
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return image, clip_and_filter_boxes(boxes, width, height)

