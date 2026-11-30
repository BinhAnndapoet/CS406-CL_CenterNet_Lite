from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocessing import SUPPORTED_EXTENSIONS, build_channels, normalize_channels, read_grayscale, resize_image_and_boxes
from .transforms import DetectionAugment, clip_and_filter_boxes


@dataclass
class ImageRecord:
    image_id: str
    patient_id: str
    image_path: str
    boxes: np.ndarray
    split: str | None = None


def _first_existing(columns: list[str], candidates: list[str]) -> str | None:
    lookup = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def canonicalize_annotations(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    image_column = _first_existing(frame.columns.tolist(), ["image_id", "patientId", "patient_id", "id"])
    if image_column is None:
        raise ValueError("Annotation CSV needs image_id or patientId")
    patient_column = _first_existing(frame.columns.tolist(), ["patient_id", "patientId", "image_id"])
    path_column = _first_existing(frame.columns.tolist(), ["image_path", "path", "filepath", "file_path"])
    split_column = _first_existing(frame.columns.tolist(), ["split", "subset", "fold"])
    target_column = _first_existing(frame.columns.tolist(), ["Target", "target", "label", "positive"])

    output = pd.DataFrame(index=frame.index)
    output["image_id"] = frame[image_column].astype(str)
    output["patient_id"] = frame[patient_column].astype(str) if patient_column else output["image_id"]
    output["image_path"] = frame[path_column].astype(str) if path_column else ""
    output["split"] = frame[split_column].astype(str) if split_column else ""

    x1 = _first_existing(frame.columns.tolist(), ["x1", "xmin", "x_min"])
    y1 = _first_existing(frame.columns.tolist(), ["y1", "ymin", "y_min"])
    x2 = _first_existing(frame.columns.tolist(), ["x2", "xmax", "x_max"])
    y2 = _first_existing(frame.columns.tolist(), ["y2", "ymax", "y_max"])
    x = _first_existing(frame.columns.tolist(), ["x"])
    y = _first_existing(frame.columns.tolist(), ["y"])
    width = _first_existing(frame.columns.tolist(), ["width", "w"])
    height = _first_existing(frame.columns.tolist(), ["height", "h"])

    if all(column is not None for column in [x1, y1, x2, y2]):
        output[["x1", "y1", "x2", "y2"]] = frame[[x1, y1, x2, y2]].apply(pd.to_numeric, errors="coerce")
    elif all(column is not None for column in [x, y, width, height]):
        output["x1"] = pd.to_numeric(frame[x], errors="coerce")
        output["y1"] = pd.to_numeric(frame[y], errors="coerce")
        output["x2"] = output["x1"] + pd.to_numeric(frame[width], errors="coerce")
        output["y2"] = output["y1"] + pd.to_numeric(frame[height], errors="coerce")
    else:
        output[["x1", "y1", "x2", "y2"]] = np.nan

    geometric_positive = output[["x1", "y1", "x2", "y2"]].notna().all(axis=1)
    if target_column:
        declared = pd.to_numeric(frame[target_column], errors="coerce").fillna(0).astype(int) > 0
        output["positive"] = declared & geometric_positive
    else:
        output["positive"] = geometric_positive
    return output.reset_index(drop=True)


def build_image_index(images_dir: str | Path) -> dict[str, str]:
    root = Path(images_dir)
    if not root.exists():
        raise FileNotFoundError(f"Images directory does not exist: {root}")
    index: dict[str, str] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            index.setdefault(path.stem, str(path.resolve()))
            index.setdefault(path.name, str(path.resolve()))
    return index


def load_records(
    annotations: str | Path,
    images_dir: str | Path,
    split: str | None = None,
    require_images: bool = True,
) -> list[ImageRecord]:
    table = canonicalize_annotations(pd.read_csv(annotations))
    if split is not None:
        table = table[table["split"].str.lower() == split.lower()]
    if table.empty:
        raise ValueError(f"No annotation rows found for split={split!r}")
    image_index = build_image_index(images_dir)
    records: list[ImageRecord] = []
    missing: list[str] = []
    for image_id, group in table.groupby("image_id", sort=False):
        explicit = next((value for value in group["image_path"] if value and value.lower() != "nan"), "")
        if explicit:
            explicit_path = Path(explicit)
            if not explicit_path.is_absolute():
                explicit_path = Path(images_dir) / explicit_path
            # Annotation files may contain paths from another machine (for
            # example Kaggle). Prefer that path only when it exists locally.
            image_path = str(explicit_path.resolve()) if explicit_path.is_file() else image_index.get(str(image_id), "")
        else:
            image_path = image_index.get(str(image_id), "")
        if not image_path or not Path(image_path).exists():
            missing.append(str(image_id))
            if require_images:
                continue
        positive = group[group["positive"]]
        boxes = positive[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32).reshape(-1, 4)
        records.append(
            ImageRecord(
                image_id=str(image_id),
                patient_id=str(group["patient_id"].iloc[0]),
                image_path=image_path,
                boxes=boxes,
                split=str(group["split"].iloc[0]) or None,
            )
        )
    if require_images and missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(f"Missing images for {len(missing)} IDs (first: {preview})")
    return records


class RSNADetectionDataset(Dataset):
    def __init__(
        self,
        records: list[ImageRecord],
        image_config: dict[str, Any],
        normalization: dict[str, list[float]],
        training: bool = False,
    ):
        self.records = records
        self.size = int(image_config["size"])
        self.use_clahe = bool(image_config.get("use_clahe", False))
        self.clip_limit = float(image_config.get("clahe_clip_limit", 2.0))
        self.tile_grid = tuple(image_config.get("clahe_tile_grid", [8, 8]))
        self.mean = normalization["mean"]
        self.std = normalization["std"]
        self.augment = DetectionAugment(image_config.get("augmentation")) if training else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        record = self.records[index]
        image = read_grayscale(record.image_path)
        original_height, original_width = image.shape[:2]
        image, boxes, scale = resize_image_and_boxes(image, record.boxes, self.size)
        boxes = clip_and_filter_boxes(boxes, self.size, self.size)
        if self.augment is not None:
            image, boxes = self.augment(image, boxes)
        channels = build_channels(image, self.use_clahe, self.clip_limit, self.tile_grid)
        channels = normalize_channels(channels, self.mean, self.std)
        tensor = torch.from_numpy(np.ascontiguousarray(channels.transpose(2, 0, 1))).float()
        target: dict[str, Any] = {
            "boxes": torch.from_numpy(boxes).float(),
            "labels": torch.ones(len(boxes), dtype=torch.long),
            "image_id": record.image_id,
            "patient_id": record.patient_id,
            "original_size": torch.tensor([original_height, original_width], dtype=torch.long),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "image_path": record.image_path,
        }
        return tensor, target


def detection_collate(batch: list[tuple[torch.Tensor, dict]]) -> tuple[torch.Tensor, list[dict]]:
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def assert_disjoint_patients(**splits: list[ImageRecord]) -> None:
    patient_sets = {name: {record.patient_id for record in records} for name, records in splits.items()}
    names = list(patient_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = patient_sets[left] & patient_sets[right]
            if overlap:
                preview = ", ".join(sorted(overlap)[:5])
                raise ValueError(f"Patient leakage between {left} and {right}: {preview}")

