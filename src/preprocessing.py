from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm", ".dicom"}


def _normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError("Image contains no finite pixels")
    low, high = np.percentile(image[finite], [0.5, 99.5])
    if high <= low:
        low, high = float(image[finite].min()), float(image[finite].max())
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    image = np.clip((image - low) / (high - low), 0.0, 1.0)
    return np.round(image * 255.0).astype(np.uint8)


def read_grayscale(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        try:
            import pydicom
        except ImportError as error:
            raise ImportError("Install pydicom to read DICOM images") from error
        dataset = pydicom.dcmread(str(path))
        pixels = dataset.pixel_array.astype(np.float32)
        slope = float(getattr(dataset, "RescaleSlope", 1.0))
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
        pixels = pixels * slope + intercept
        image = _normalize_to_uint8(pixels)
        if str(getattr(dataset, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            image = 255 - image
        return image
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype != np.uint8:
        image = _normalize_to_uint8(image)
    return image


def resize_image_and_boxes(
    image: np.ndarray, boxes: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    height, width = image.shape[:2]
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA if max(height, width) > size else cv2.INTER_LINEAR)
    scale_x, scale_y = size / width, size / height
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if len(boxes):
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y
    return resized, boxes, (scale_x, scale_y)


def apply_clahe(image: np.ndarray, clip_limit: float, tile_grid: tuple[int, int]) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(map(int, tile_grid)))
    return clahe.apply(image)


def build_channels(
    image: np.ndarray,
    use_clahe: bool,
    clip_limit: float,
    tile_grid: tuple[int, int],
) -> np.ndarray:
    original = image.astype(np.float32) / 255.0
    if not use_clahe:
        return original[..., None]
    enhanced = apply_clahe(image, clip_limit, tile_grid).astype(np.float32) / 255.0
    return np.stack([original, enhanced], axis=-1)


def normalize_channels(image: np.ndarray, mean: list[float], std: list[float]) -> np.ndarray:
    mean_array = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
    std_array = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
    if image.shape[-1] != len(mean) or len(mean) != len(std):
        raise ValueError("Normalization statistics do not match input channel count")
    return (image - mean_array) / np.maximum(std_array, 1e-6)


def compute_channel_statistics(
    image_paths: Iterable[str | Path],
    size: int,
    use_clahe: bool,
    clip_limit: float,
    tile_grid: tuple[int, int],
) -> dict[str, list[float] | int]:
    channel_sum = np.zeros(2 if use_clahe else 1, dtype=np.float64)
    channel_square_sum = np.zeros_like(channel_sum)
    pixel_count = 0
    image_count = 0
    for path in image_paths:
        image = read_grayscale(path)
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        channels = build_channels(image, use_clahe, clip_limit, tile_grid).astype(np.float64)
        channel_sum += channels.sum(axis=(0, 1))
        channel_square_sum += np.square(channels).sum(axis=(0, 1))
        pixel_count += size * size
        image_count += 1
    if image_count == 0:
        raise ValueError("Cannot compute normalization statistics from an empty training split")
    mean = channel_sum / pixel_count
    variance = channel_square_sum / pixel_count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 1e-12))
    return {"mean": mean.tolist(), "std": std.tolist(), "num_images": image_count}


def load_statistics(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)

