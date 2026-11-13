from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model
from src.utils import count_parameters, load_config, resolve_device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure model-only training step and inference latency")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(args.device)
    model = build_model(config["model"]).to(device)
    size = int(config["image"]["size"])
    channels = int(config["model"]["input_channels"])
    inputs = torch.randn(args.batch_size, channels, size, size, device=device)

    model.eval()
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(inputs)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(args.iterations):
            model(inputs)
        synchronize(device)
    inference_seconds = time.perf_counter() - start

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(args.warmup):
        output = model(inputs)
        loss = sum(value.float().mean() for value in output.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    synchronize(device)
    start = time.perf_counter()
    for _ in range(args.iterations):
        output = model(inputs)
        loss = sum(value.float().mean() for value in output.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    synchronize(device)
    training_seconds = time.perf_counter() - start
    result = {
        "device": str(device),
        "batch_size": args.batch_size,
        "image_size": size,
        "parameters": count_parameters(model),
        "inference_ms_per_image": inference_seconds * 1000 / (args.iterations * args.batch_size),
        "training_step_ms": training_seconds * 1000 / args.iterations,
        "throughput_images_per_second": args.iterations * args.batch_size / inference_seconds,
    }
    if device.type == "cuda":
        result["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / (1024**2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

