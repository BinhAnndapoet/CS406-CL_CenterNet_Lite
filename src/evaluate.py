from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import RSNADetectionDataset, detection_collate, load_records
from .decode import decode_predictions
from .metrics import compute_metrics, find_best_image_threshold
from .models import build_model
from .utils import dataloader_workers, load_config, resolve_device, save_json, seed_worker


@torch.inference_mode()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
    decode_threshold: float = 0.01,
) -> tuple[list[dict], list[dict]]:
    model.eval()
    predictions: list[dict] = []
    targets_output: list[dict] = []
    evaluation = config["evaluation"]
    image_size = int(config["image"]["size"])
    stride = int(config["model"].get("detection_stride", 4))
    for images, targets in tqdm(loader, desc="Inference", leave=False):
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        decoded = decode_predictions(
            outputs,
            stride=stride,
            topk=int(evaluation.get("topk", 100)),
            score_threshold=decode_threshold,
            nms_iou_threshold=evaluation.get("nms_iou_threshold", 0.5),
            image_size=image_size,
        )
        predictions.extend(
            {key: value.detach().cpu() for key, value in prediction.items()} for prediction in decoded
        )
        targets_output.extend(
            {"boxes": target["boxes"].detach().cpu(), "image_id": target["image_id"]} for target in targets
        )
    return predictions, targets_output


def make_loader(config: dict, split: str, normalization: dict, batch_size: int | None = None) -> DataLoader:
    data_config = config["data"]
    split_name = data_config.get(f"{split}_split", split)
    records = load_records(data_config["annotations"], data_config["images_dir"], split_name)
    dataset = RSNADetectionDataset(records, config["image"], normalization, training=False)
    workers = dataloader_workers(int(data_config.get("num_workers", 4)))
    return DataLoader(
        dataset,
        batch_size=batch_size or int(config["training"].get("batch_size", 8)),
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        collate_fn=detection_collate,
        worker_init_fn=seed_worker,
    )


def prediction_rows(predictions: list[dict], targets: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for prediction, target in zip(predictions, targets):
        for box, score in zip(prediction["boxes"].numpy(), prediction["scores"].numpy()):
            rows.append(
                {"image_id": target["image_id"], "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "score": score}
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CL-CenterNet-Lite")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--search-threshold", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    normalization = checkpoint.get("normalization")
    if normalization is None:
        raise ValueError("Checkpoint does not contain training-split normalization statistics")
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    loader = make_loader(config, args.split, normalization)
    predictions, targets = run_inference(model, loader, device, config)

    threshold = args.threshold
    if args.search_threshold:
        if args.split == "test":
            raise ValueError("Do not select a threshold on the test split")
        threshold, best_f1 = find_best_image_threshold(predictions, targets)
        print(f"Best validation image threshold: {threshold:.2f} (F1={best_f1:.4f})")
    if threshold is None:
        threshold = float(checkpoint.get("score_threshold", config["evaluation"].get("score_threshold", 0.2)))
    metrics = compute_metrics(
        predictions,
        targets,
        config["evaluation"]["rsna_iou_thresholds"],
        config["evaluation"]["ap_iou_thresholds"],
        threshold,
    )
    output_dir = Path(args.output_dir or config.get("output_dir", "results")) / f"evaluation_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(metrics, output_dir / "metrics.json")
    columns = ["image_id", "x1", "y1", "x2", "y2", "score"]
    pd.DataFrame(prediction_rows(predictions, targets), columns=columns).to_csv(output_dir / "predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

