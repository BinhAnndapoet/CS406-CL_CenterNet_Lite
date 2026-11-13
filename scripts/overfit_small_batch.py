from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch a small overfit sanity run")
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device")
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        experiment = yaml.safe_load(file).get("experiment", "experiment")
    command = [
        sys.executable,
        "-m",
        "src.train",
        "--config",
        args.config,
        "--limit-train",
        str(args.num_images),
        "--epochs",
        str(args.epochs),
        "--disable-early-stopping",
        "--output-dir",
        f"results/sanity_{experiment}",
    ]
    if args.device:
        command.extend(["--device", args.device])
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()

