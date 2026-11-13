from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import load_records


def allocate_groups(groups: list[str], train_ratio: float, val_ratio: float, rng: random.Random) -> dict[str, str]:
    groups = list(groups)
    rng.shuffle(groups)
    count = len(groups)
    train_end = round(count * train_ratio)
    val_end = train_end + round(count * val_ratio)
    assignment = {group: "train" for group in groups[:train_end]}
    assignment.update({group: "val" for group in groups[train_end:val_end]})
    assignment.update({group: "test" for group in groups[val_end:]})
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description="Create patient-disjoint train/val/test splits")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output", default="data/splits.csv")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        raise ValueError("Train, validation and test ratios must sum to 1")

    records = load_records(args.annotations, args.images_dir, split=None, require_images=True)
    patient_records: dict[str, list] = defaultdict(list)
    for record in records:
        patient_records[record.patient_id].append(record)
    positive_patients = [patient for patient, items in patient_records.items() if any(len(item.boxes) for item in items)]
    negative_patients = [patient for patient, items in patient_records.items() if not any(len(item.boxes) for item in items)]
    rng = random.Random(args.seed)
    assignment = allocate_groups(positive_patients, args.train, args.val, rng)
    assignment.update(allocate_groups(negative_patients, args.train, args.val, rng))

    rows: list[dict] = []
    for record in records:
        base = {
            "image_id": record.image_id,
            "patient_id": record.patient_id,
            "image_path": str(Path(record.image_path).resolve()),
            "split": assignment[record.patient_id],
        }
        if len(record.boxes):
            for box in record.boxes:
                rows.append({**base, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "Target": 1})
        else:
            rows.append({**base, "x1": None, "y1": None, "x2": None, "y2": None, "Target": 0})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    for split, group in frame.groupby("split"):
        unique = group.drop_duplicates("image_id")
        print(f"{split}: {len(unique)} images, {unique['patient_id'].nunique()} patients, {int(unique['Target'].sum())} positive images")
    patient_sets = {split: set(group["patient_id"]) for split, group in frame.groupby("split")}
    names = list(patient_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if patient_sets[left] & patient_sets[right]:
                raise RuntimeError(f"Patient leakage detected between {left} and {right}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

