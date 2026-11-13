from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.decode import decode_predictions
from src.models import build_model
from src.preprocessing import build_channels, normalize_channels, read_grayscale, resize_image_and_boxes
from src.utils import load_config, resolve_device


def arguments():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default="configs/e3_full.yaml")
    parser.add_argument("--checkpoint", default="results/e3_full/best.pt")
    parser.add_argument("--device")
    return parser.parse_known_args()[0]


@st.cache_resource
def load_runtime(config_path: str, checkpoint_path: str, requested_device: str | None):
    config = load_config(config_path)
    device = resolve_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return config, checkpoint["normalization"], model, device


def read_upload(upload) -> np.ndarray:
    suffix = Path(upload.name).suffix or ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        temporary.write(upload.getbuffer())
        temporary_path = temporary.name
    try:
        return read_grayscale(temporary_path)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def draw_predictions(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = np.round(box).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 60, 30), 2)
        cv2.putText(canvas, f"{score:.2f}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 60, 30), 2)
    return canvas


def main() -> None:
    args = arguments()
    st.set_page_config(page_title="CL-CenterNet-Lite", layout="wide")
    st.title("CL-CenterNet-Lite")
    st.caption("Lung opacity localization — research use only, not a clinical diagnosis")
    try:
        config, normalization, model, device = load_runtime(args.config, args.checkpoint, args.device)
    except Exception as error:
        st.error(f"Cannot load model: {error}")
        st.stop()
    threshold = st.sidebar.slider("Confidence threshold", 0.01, 0.99, float(config["evaluation"].get("score_threshold", 0.2)), 0.01)
    upload = st.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "dcm"])
    if upload is None:
        st.info("Choose an image to run the detector.")
        return
    try:
        original = read_upload(upload)
        original_height, original_width = original.shape
        size = int(config["image"]["size"])
        resized, _, _ = resize_image_and_boxes(original, np.empty((0, 4), dtype=np.float32), size)
        channels = build_channels(
            resized,
            bool(config["image"].get("use_clahe", False)),
            float(config["image"].get("clahe_clip_limit", 2.0)),
            tuple(config["image"].get("clahe_tile_grid", [8, 8])),
        )
        channels = normalize_channels(channels, normalization["mean"], normalization["std"])
        tensor = torch.from_numpy(np.ascontiguousarray(channels.transpose(2, 0, 1))).float().unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            output = model(tensor)
            prediction = decode_predictions(
                output,
                stride=int(config["model"].get("detection_stride", 4)),
                topk=int(config["evaluation"].get("topk", 100)),
                score_threshold=threshold,
                nms_iou_threshold=config["evaluation"].get("nms_iou_threshold", 0.5),
                image_size=size,
            )[0]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter() - start) * 1000
        boxes = prediction["boxes"].cpu().numpy()
        boxes[:, [0, 2]] *= original_width / size
        boxes[:, [1, 3]] *= original_height / size
        scores = prediction["scores"].cpu().numpy()
        rendered = draw_predictions(original, boxes, scores)
        left, right = st.columns(2)
        left.image(original, caption="Original", use_container_width=True, clamp=True)
        right.image(rendered, caption="Prediction", use_container_width=True)
        st.write(f"Model: {config['experiment']} · device: {device} · inference: {latency_ms:.1f} ms · detections: {len(boxes)}")
        if len(boxes):
            st.dataframe(
                [{"x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]), "score": float(score)} for box, score in zip(boxes, scores)],
                use_container_width=True,
            )
    except Exception as error:
        st.error(f"Inference failed: {error}")


if __name__ == "__main__":
    main()
