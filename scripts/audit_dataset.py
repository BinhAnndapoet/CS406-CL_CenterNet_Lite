from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import build_image_index, canonicalize_annotations
from src.preprocessing import read_grayscale


def file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit RSNA images and annotations")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output-dir", default="results/data_audit")
    parser.add_argument("--masks-dir", help="Optional processed-mask directory to inspect")
    parser.add_argument("--hash", action="store_true", help="Compute SHA-256 to locate exact duplicate files")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.annotations)
    table = canonicalize_annotations(raw)
    image_index = build_image_index(args.images_dir)
    mask_index = build_image_index(args.masks_dir) if args.masks_dir else {}
    rows: list[dict] = []
    invalid_rows: list[dict] = []
    for image_id, group in table.groupby("image_id", sort=False):
        explicit = next((value for value in group["image_path"] if value and value.lower() != "nan"), "")
        if explicit:
            path = Path(explicit)
            if not path.is_absolute():
                path = Path(args.images_dir) / path
            image_path = str(path.resolve()) if path.is_file() else image_index.get(str(image_id), "")
        else:
            image_path = image_index.get(str(image_id), "")
        record = {
            "image_id": image_id,
            "patient_id": group["patient_id"].iloc[0],
            "image_path": image_path,
            "exists": bool(image_path and Path(image_path).exists()),
            "readable": False,
            "height": np.nan,
            "width": np.nan,
            "box_count": int(group["positive"].sum()),
            "positive": int(group["positive"].any()),
            "mask_exists": False,
            "mask_components_rectangular": np.nan,
        }
        positive = group[group["positive"]]
        for row_index, box in positive.iterrows():
            if not np.isfinite(box[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)).all() or box["x2"] <= box["x1"] or box["y2"] <= box["y1"]:
                invalid_rows.append({"row": int(row_index), "image_id": image_id, "reason": "invalid_box_geometry"})
        if record["exists"]:
            try:
                image = read_grayscale(image_path)
                record["height"], record["width"] = image.shape[:2]
                record["readable"] = True
                if args.hash:
                    record["sha256"] = file_hash(image_path)
                for row_index, box in positive.iterrows():
                    if box["x1"] < 0 or box["y1"] < 0 or box["x2"] > image.shape[1] or box["y2"] > image.shape[0]:
                        invalid_rows.append({"row": int(row_index), "image_id": image_id, "reason": "box_outside_image"})
            except Exception as error:
                record["read_error"] = str(error)
        mask_path = mask_index.get(str(image_id), "")
        if mask_path:
            try:
                mask = read_grayscale(mask_path) > 0
                record["mask_exists"] = True
                component_count, labels = cv2.connectedComponents(mask.astype(np.uint8))
                rectangular = []
                for component in range(1, component_count):
                    ys, xs = np.where(labels == component)
                    if len(xs):
                        rectangle_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
                        rectangular.append(len(xs) / max(rectangle_area, 1) >= 0.98)
                record["mask_components_rectangular"] = bool(rectangular and all(rectangular))
            except Exception as error:
                record["mask_error"] = str(error)
        rows.append(record)

    audit = pd.DataFrame(rows)
    audit.to_csv(output_dir / "data_audit.csv", index=False)
    pd.DataFrame(invalid_rows, columns=["row", "image_id", "reason"]).to_csv(output_dir / "invalid_annotations.csv", index=False)
    box_rows = table[table["positive"]].copy()
    if not box_rows.empty:
        box_rows["box_width"] = box_rows["x2"] - box_rows["x1"]
        box_rows["box_height"] = box_rows["y2"] - box_rows["y1"]
        box_rows["box_area"] = box_rows["box_width"] * box_rows["box_height"]
        box_rows["aspect_ratio"] = box_rows["box_width"] / box_rows["box_height"].replace(0, np.nan)
        box_rows["center_x"] = (box_rows["x1"] + box_rows["x2"]) / 2.0
        box_rows["center_y"] = (box_rows["y1"] + box_rows["y2"]) / 2.0
        box_rows.to_csv(output_dir / "box_statistics.csv", index=False)

    summary = {
        "annotation_rows": len(raw),
        "unique_images": int(table["image_id"].nunique()),
        "unique_patients": int(table["patient_id"].nunique()),
        "image_files_indexed": len(set(image_index.values())),
        "positive_images": int(audit["positive"].sum()),
        "negative_images": int((audit["positive"] == 0).sum()),
        "boxes": int(audit["box_count"].sum()),
        "missing_images": int((~audit["exists"]).sum()),
        "unreadable_images": int((audit["exists"] & ~audit["readable"]).sum()),
        "invalid_annotations": len(invalid_rows),
    }
    if args.masks_dir:
        summary["masks_found"] = int(audit["mask_exists"].sum())
        summary["masks_with_rectangular_components"] = int((audit["mask_components_rectangular"] == True).sum())
    if args.hash and "sha256" in audit:
        summary["duplicate_files"] = int(audit["sha256"].dropna().duplicated().sum())
    pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()]).to_csv(output_dir / "summary.csv", index=False)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

