from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import load_records
from src.metrics import box_iou
from src.preprocessing import read_grayscale


def draw_box(image: np.ndarray, box: np.ndarray, color: tuple[int, int, int], label: str) -> None:
    x1, y1, x2, y2 = np.round(box).astype(int)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, label, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create FP/FN/localization-error tables and overlays")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--input-size", type=int, default=384, help="Coordinate size used in predictions.csv")
    parser.add_argument("--output-dir", default="results/failure_analysis")
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--all-images", action="store_true", help="Render overlays for correct as well as failed cases")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    image_output = output_dir / "overlays"
    image_output.mkdir(parents=True, exist_ok=True)
    records = load_records(args.annotations, args.images_dir, args.split)
    predictions = pd.read_csv(args.predictions)
    if predictions.empty:
        predictions = pd.DataFrame(columns=["image_id", "x1", "y1", "x2", "y2", "score"])
    predictions["image_id"] = predictions["image_id"].astype(str)
    rows: list[dict] = []
    rendered = 0
    for record in records:
        image = read_grayscale(record.image_path)
        height, width = image.shape
        group = predictions[(predictions["image_id"] == record.image_id) & (predictions["score"] >= args.threshold)]
        predicted_boxes = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32).reshape(-1, 4)
        predicted_scores = group["score"].to_numpy(dtype=np.float32)
        if len(predicted_boxes):
            predicted_boxes[:, [0, 2]] *= width / args.input_size
            predicted_boxes[:, [1, 3]] *= height / args.input_size
        target_boxes = record.boxes.copy()
        overlaps = box_iou(predicted_boxes, target_boxes)
        best_prediction_iou = overlaps.max(axis=1) if overlaps.size else np.zeros(len(predicted_boxes))
        best_target_iou = overlaps.max(axis=0) if overlaps.size else np.zeros(len(target_boxes))
        false_positives = int((best_prediction_iou < args.iou).sum())
        false_negatives = int((best_target_iou < args.iou).sum())
        matched = int((best_target_iou >= args.iou).sum())
        category = "correct"
        partial_overlap = bool(len(best_target_iou) and np.any((best_target_iou >= 0.1) & (best_target_iou < args.iou)))
        if false_negatives and partial_overlap:
            category = "localization_error"
        elif false_negatives:
            category = "false_negative"
        elif false_positives:
            category = "false_positive"
        rows.append(
            {
                "image_id": record.image_id,
                "category": category,
                "gt_boxes": len(target_boxes),
                "predicted_boxes": len(predicted_boxes),
                "matched_gt": matched,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "best_iou": float(best_target_iou.max()) if len(best_target_iou) else np.nan,
                "max_score": float(predicted_scores.max()) if len(predicted_scores) else 0.0,
            }
        )
        within_limit = args.max_images <= 0 or rendered < args.max_images
        if (args.all_images or category != "correct") and within_limit:
            canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            for box in target_boxes:
                draw_box(canvas, box, (40, 200, 40), "GT")
            for box, score in zip(predicted_boxes, predicted_scores):
                draw_box(canvas, box, (30, 30, 240), f"P {score:.2f}")
            cv2.imwrite(str(image_output / f"{record.image_id}_{category}.jpg"), canvas)
            rendered += 1
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "failure_cases.csv", index=False)
    print(f"Saved {len(rows)} case records and {rendered} overlays to {output_dir}")


if __name__ == "__main__":
    main()
