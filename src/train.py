from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import RSNADetectionDataset, assert_disjoint_patients, detection_collate, load_records
from .evaluate import prediction_rows, run_inference
from .losses import CenterNetLoss
from .metrics import compute_metrics
from .models import build_model
from .preprocessing import compute_channel_statistics, load_statistics
from .targets import CenterTargetEncoder
from .utils import (
    count_parameters,
    dataloader_workers,
    load_config,
    resolve_device,
    save_json,
    save_yaml,
    seed_worker,
    set_seed,
)


def build_loader(dataset, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        collate_fn=detection_collate,
        worker_init_fn=seed_worker,
        drop_last=False,
    )


def train_epoch(model, loader, optimizer, scaler, criterion, encoder, device, amp_enabled, gradient_clip):
    model.train()
    loss_names = ["loss", "heatmap_loss", "size_loss", "offset_loss", "giou_loss"]
    totals = {key: 0.0 for key in loss_names + ["center_collisions"]}
    steps = 0
    progress = tqdm(loader, desc="Train", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        encoded = encoder.encode_batch(targets, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images)
            losses = criterion(outputs, encoded)
        if not torch.isfinite(losses["loss"]):
            details = {key: float(value.detach().float().cpu()) for key, value in losses.items()}
            raise FloatingPointError(f"Non-finite training loss at step {steps + 1}: {details}")
        scaler.scale(losses["loss"]).backward()
        if gradient_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        steps += 1
        for key in loss_names:
            totals[key] += float(losses[key])
        totals["center_collisions"] += float(encoded["collisions"].sum())
        progress.set_postfix(loss=f"{totals['loss'] / steps:.4f}")
    return {key: value / max(steps, 1) for key, value in totals.items()}


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, config, normalization, score_threshold):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "config": config,
            "normalization": normalization,
            "score_threshold": score_threshold,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CL-CenterNet-Lite from random initialization")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--disable-early-stopping", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["max_epochs"] = args.epochs
    output_dir = Path(args.output_dir or config.get("output_dir", f"results/{config['experiment']}"))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(config, output_dir / "config.yaml")
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = resolve_device(args.device)
    print(f"Device: {device}; pretrained weights: disabled")

    data_config = config["data"]
    train_records = load_records(data_config["annotations"], data_config["images_dir"], data_config.get("train_split", "train"))
    val_records = load_records(data_config["annotations"], data_config["images_dir"], data_config.get("val_split", "val"))
    try:
        test_records = load_records(data_config["annotations"], data_config["images_dir"], data_config.get("test_split", "test"))
    except ValueError:
        test_records = []
    if test_records:
        assert_disjoint_patients(train=train_records, val=val_records, test=test_records)
    else:
        assert_disjoint_patients(train=train_records, val=val_records)
    if args.limit_train:
        train_records = train_records[: args.limit_train]
    resume_checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    stats_path = output_dir / "normalization.json"
    if resume_checkpoint and resume_checkpoint.get("normalization"):
        normalization = resume_checkpoint["normalization"]
    elif stats_path.exists():
        normalization = load_statistics(stats_path)
    else:
        image_config = config["image"]
        print("Computing normalization statistics from the training split...")
        normalization = compute_channel_statistics(
            [record.image_path for record in train_records],
            int(image_config["size"]),
            bool(image_config.get("use_clahe", False)),
            float(image_config.get("clahe_clip_limit", 2.0)),
            tuple(image_config.get("clahe_tile_grid", [8, 8])),
        )
        save_json(normalization, stats_path)

    train_dataset = RSNADetectionDataset(train_records, config["image"], normalization, training=True)
    val_dataset = RSNADetectionDataset(val_records, config["image"], normalization, training=False)
    workers = dataloader_workers(int(data_config.get("num_workers", 4)))
    batch_size = int(config["training"].get("batch_size", 8))
    train_loader = build_loader(train_dataset, batch_size, True, workers)
    val_loader = build_loader(val_dataset, batch_size, False, workers)
    test_loader = None
    if test_records:
        test_dataset = RSNADetectionDataset(test_records, config["image"], normalization, training=False)
        test_loader = build_loader(test_dataset, batch_size, False, workers)

    model = build_model(config["model"]).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"].get("lr", 1e-3)),
        weight_decay=float(config["training"].get("weight_decay", 1e-4)),
    )
    max_epochs = int(config["training"].get("max_epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_epochs, 1))
    stride = int(config["model"].get("detection_stride", 4))
    image_size = int(config["image"]["size"])
    if image_size % stride:
        raise ValueError("Image size must be divisible by detection stride")
    encoder = CenterTargetEncoder(image_size // stride, stride, int(config["loss"].get("max_objects", 32)))
    criterion = CenterNetLoss(config["loss"], image_size // stride)
    amp_enabled = bool(config["training"].get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    start_epoch, best_metric = 0, -math.inf
    if resume_checkpoint:
        model.load_state_dict(resume_checkpoint["model"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        scheduler.load_state_dict(resume_checkpoint["scheduler"])
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        best_metric = float(resume_checkpoint.get("best_metric", -math.inf))
        print(f"Resumed from epoch {start_epoch}")

    evaluation = config["evaluation"]
    score_threshold = float(evaluation.get("score_threshold", 0.2))
    selection_metric = evaluation.get("select_checkpoint_by", "rsna_score")
    patience = int(config["training"].get("early_stopping_patience", 10))
    min_delta = float(config["training"].get("min_delta", 1e-4))
    stale_epochs = 0
    history_path = output_dir / "history.csv"
    history: list[dict] = pd.read_csv(history_path).to_dict("records") if args.resume and history_path.exists() else []
    training_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs):
        epoch_start = time.perf_counter()
        train_losses = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            encoder,
            device,
            amp_enabled,
            float(config["training"].get("gradient_clip", 1.0)),
        )
        scheduler.step()
        predictions, targets = run_inference(model, val_loader, device, config)
        metrics = compute_metrics(
            predictions,
            targets,
            evaluation["rsna_iou_thresholds"],
            evaluation["ap_iou_thresholds"],
            score_threshold,
        )
        elapsed = time.perf_counter() - epoch_start
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "epoch_seconds": elapsed}
        row.update({f"train_{key}": value for key, value in train_losses.items()})
        row.update({f"val_{key}": value for key, value in metrics.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        save_json(metrics, output_dir / "last_val_metrics.json")
        current = float(metrics[selection_metric])
        improved = current > best_metric + min_delta
        if improved:
            best_metric = current
            stale_epochs = 0
            save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, epoch, best_metric, config, normalization, score_threshold)
            save_json(metrics, output_dir / "best_val_metrics.json")
        else:
            stale_epochs += 1
        save_checkpoint(output_dir / "last.pt", model, optimizer, scheduler, epoch, best_metric, config, normalization, score_threshold)
        print(
            f"Epoch {epoch + 1}/{max_epochs} loss={train_losses['loss']:.4f} "
            f"{selection_metric}={current:.4f} best={best_metric:.4f} time={elapsed:.1f}s"
        )
        if not args.disable_early_stopping and stale_epochs >= patience:
            print(f"Early stopping after {stale_epochs} epochs without improvement")
            break

    summary = {
        "best_metric_name": selection_metric,
        "best_metric": best_metric,
        "training_seconds": time.perf_counter() - training_start,
        "parameters": count_parameters(model),
        "device": str(device),
    }
    if device.type == "cuda":
        summary["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024**2)

    if test_loader is not None:
        best_checkpoint_path = output_dir / "best.pt"
        if not best_checkpoint_path.is_file():
            raise FileNotFoundError(f"Best checkpoint was not created: {best_checkpoint_path}")
        best_checkpoint = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_checkpoint["model"])
        model.to(device)
        test_predictions, test_targets = run_inference(model, test_loader, device, config)
        test_threshold = float(best_checkpoint.get("score_threshold", score_threshold))
        test_metrics = compute_metrics(
            test_predictions,
            test_targets,
            evaluation["rsna_iou_thresholds"],
            evaluation["ap_iou_thresholds"],
            test_threshold,
        )
        test_output_dir = output_dir / "evaluation_test"
        test_output_dir.mkdir(parents=True, exist_ok=True)
        save_json(test_metrics, test_output_dir / "metrics.json")
        columns = ["image_id", "x1", "y1", "x2", "y2", "score"]
        pd.DataFrame(prediction_rows(test_predictions, test_targets), columns=columns).to_csv(
            test_output_dir / "predictions.csv", index=False
        )
        summary["test_metrics"] = test_metrics
        print("Test metrics (best validation checkpoint):")
        print(json.dumps(test_metrics, indent=2))
    else:
        print("No test records found; skipping test evaluation.")

    save_json(summary, output_dir / "training_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
