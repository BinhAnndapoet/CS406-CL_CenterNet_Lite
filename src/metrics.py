from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def _numpy(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    boxes1 = np.asarray(boxes1, dtype=np.float32).reshape(-1, 4)
    boxes2 = np.asarray(boxes2, dtype=np.float32).reshape(-1, 4)
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    top_left = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area1 = np.clip(boxes1[:, 2:] - boxes1[:, :2], 0, None).prod(axis=1)
    area2 = np.clip(boxes2[:, 2:] - boxes2[:, :2], 0, None).prod(axis=1)
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / np.maximum(union, 1e-8)


def greedy_match(predicted: np.ndarray, target: np.ndarray, threshold: float) -> tuple[int, int, int]:
    if len(predicted) == 0:
        return 0, 0, len(target)
    if len(target) == 0:
        return 0, len(predicted), 0
    overlaps = box_iou(predicted, target)
    matched_targets: set[int] = set()
    true_positives = 0
    for prediction_index in range(len(predicted)):
        for target_index in np.argsort(overlaps[prediction_index])[::-1]:
            target_index = int(target_index)
            if overlaps[prediction_index, target_index] < threshold:
                break
            if target_index not in matched_targets:
                matched_targets.add(target_index)
                true_positives += 1
                break
    return true_positives, len(predicted) - true_positives, len(target) - true_positives


def rsna_style_score(
    predictions: list[dict], targets: list[dict], iou_thresholds: Iterable[float], score_threshold: float
) -> float:
    image_scores: list[float] = []
    for prediction, target in zip(predictions, targets):
        scores = _numpy(prediction["scores"])
        boxes = _numpy(prediction["boxes"])[scores >= score_threshold]
        gt_boxes = _numpy(target["boxes"])
        threshold_scores: list[float] = []
        for threshold in iou_thresholds:
            if len(boxes) == 0 and len(gt_boxes) == 0:
                threshold_scores.append(1.0)
                continue
            true_positive, false_positive, false_negative = greedy_match(boxes, gt_boxes, float(threshold))
            denominator = true_positive + false_positive + false_negative
            threshold_scores.append(true_positive / denominator if denominator else 1.0)
        image_scores.append(float(np.mean(threshold_scores)))
    return float(np.mean(image_scores)) if image_scores else 0.0


def average_precision(predictions: list[dict], targets: list[dict], iou_threshold: float) -> float:
    total_ground_truth = sum(len(_numpy(target["boxes"])) for target in targets)
    if total_ground_truth == 0:
        return 0.0
    candidates: list[tuple[float, int, np.ndarray]] = []
    for image_index, prediction in enumerate(predictions):
        for score, box in zip(_numpy(prediction["scores"]), _numpy(prediction["boxes"])):
            candidates.append((float(score), image_index, box))
    candidates.sort(key=lambda item: item[0], reverse=True)
    matched = [set() for _ in targets]
    true_positives = np.zeros(len(candidates), dtype=np.float64)
    false_positives = np.zeros(len(candidates), dtype=np.float64)
    for index, (_, image_index, box) in enumerate(candidates):
        gt_boxes = _numpy(targets[image_index]["boxes"])
        if len(gt_boxes) == 0:
            false_positives[index] = 1.0
            continue
        overlaps = box_iou(box[None], gt_boxes)[0]
        found = False
        for match in np.argsort(overlaps)[::-1]:
            match = int(match)
            if overlaps[match] < iou_threshold:
                break
            if match not in matched[image_index]:
                matched[image_index].add(match)
                true_positives[index] = 1.0
                found = True
                break
        if not found:
            false_positives[index] = 1.0
    cumulative_tp = np.cumsum(true_positives)
    cumulative_fp = np.cumsum(false_positives)
    recall = cumulative_tp / max(total_ground_truth, 1)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    recall_points = np.linspace(0.0, 1.0, 101)
    interpolated = [precision[recall >= point].max() if np.any(recall >= point) else 0.0 for point in recall_points]
    return float(np.mean(interpolated))


def detection_counts(
    predictions: list[dict], targets: list[dict], score_threshold: float, iou_threshold: float = 0.5
) -> tuple[int, int, int]:
    total_tp = total_fp = total_fn = 0
    for prediction, target in zip(predictions, targets):
        scores = _numpy(prediction["scores"])
        boxes = _numpy(prediction["boxes"])[scores >= score_threshold]
        tp, fp, fn = greedy_match(boxes, _numpy(target["boxes"]), iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
    return total_tp, total_fp, total_fn


def image_level_metrics(predictions: list[dict], targets: list[dict], threshold: float) -> dict[str, float]:
    labels = np.asarray([int(len(_numpy(target["boxes"])) > 0) for target in targets], dtype=np.int32)
    scores = np.asarray(
        [float(_numpy(prediction["scores"]).max()) if len(_numpy(prediction["scores"])) else 0.0 for prediction in predictions]
    )
    predicted_labels = scores >= threshold
    true_positive = int(((predicted_labels == 1) & (labels == 1)).sum())
    false_positive = int(((predicted_labels == 1) & (labels == 0)).sum())
    false_negative = int(((predicted_labels == 0) & (labels == 1)).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan")
    return {"image_auc": auc, "image_f1": f1, "image_precision": precision, "image_recall": recall}


def find_best_image_threshold(predictions: list[dict], targets: list[dict]) -> tuple[float, float]:
    candidate_thresholds = np.linspace(0.01, 0.99, 99)
    scored = [(float(threshold), image_level_metrics(predictions, targets, float(threshold))["image_f1"]) for threshold in candidate_thresholds]
    return max(scored, key=lambda item: (item[1], -item[0]))


def compute_metrics(
    predictions: list[dict],
    targets: list[dict],
    rsna_iou_thresholds: Iterable[float],
    ap_iou_thresholds: Iterable[float],
    score_threshold: float,
) -> dict[str, float]:
    ap_values = {float(threshold): average_precision(predictions, targets, float(threshold)) for threshold in ap_iou_thresholds}
    ap50 = ap_values.get(0.5, average_precision(predictions, targets, 0.5))
    tp, fp, fn = detection_counts(predictions, targets, score_threshold, 0.5)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    detection_f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    map40_75 = float(np.mean(list(ap_values.values()))) if ap_values else ap50
    result = {
        "rsna_score": rsna_style_score(predictions, targets, rsna_iou_thresholds, score_threshold),
        "ap50": ap50,
        "map40_75": map40_75,
        "detection_precision_50": precision,
        "detection_recall_50": recall,
        "detection_f1_50": detection_f1,
        "score_threshold": float(score_threshold),
    }
    result.update(image_level_metrics(predictions, targets, score_threshold))
    return result

