"""Metric name constants and IoU-based auxiliary evaluation helpers.

``mNoCoAP`` / ``NoCoAP10``-``NoCoAP90`` are the model's real evaluation
metrics, computed by Open-DeepInfrared's own ``tools/test_det.py``. This
module does NOT reimplement that metric — it never fabricates a validation
or test loss (see spec section 7). What it does provide:

* the canonical MLflow metric-name maps, ported verbatim from the notebook's
  DagsHub backfill cell (train/validation namespacing) and final-test upload
  cell (test namespacing), so every script in this project logs under the
  exact same keys the original pipeline used;
* the IoU-based confusion-matrix / precision / recall / F1 auxiliary
  analysis used by ``scripts/posthoc_analysis.py`` (ported from the
  notebook's post-hoc cells) — explicitly a secondary diagnostic, never a
  substitute for mNoCoAP.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

# --- MLflow metric-name maps (ported from the notebook's DagsHub backfill) ---

NOCOAP_THRESHOLDS: tuple[int, ...] = (10, 20, 30, 40, 50, 60, 70, 80, 90)

TRAIN_METRIC_MAP: dict[str, str] = {
    "lr": "train/learning_rate",
    "loss": "train/loss_total",
    "loss_coarse_cls": "train/loss_coarse_cls",
    "loss_coarse_bbox": "train/loss_coarse_bbox",
    "loss_refine_cls": "train/loss_refine_cls",
    "loss_refine_bbox": "train/loss_refine_bbox",
    "loss_refine_noco": "train/loss_refine_noco",
    "time": "system/iteration_time",
    "data_time": "system/data_loading_time",
    "memory": "system/gpu_memory_mb",
}

VALIDATION_METRIC_MAP: dict[str, str] = {
    "mNoCoAP": "validation/mNoCoAP",
    **{f"NoCoAP{t}": f"validation/NoCoAP{t}" for t in NOCOAP_THRESHOLDS},
}

TEST_METRIC_MAP: dict[str, str] = {
    "mNoCoAP": "test/mNoCoAP",
    **{f"NoCoAP{t}": f"test/NoCoAP{t}" for t in NOCOAP_THRESHOLDS},
    "precision": "test/precision",
    "recall": "test/recall",
    "f1": "test/f1",
    "best_threshold": "test/best_score_threshold",
}

EARLY_STOPPING_METRIC = "validation/mNoCoAP"

# --- IoU auxiliary analysis (ported from the post-hoc notebook cells) ---

IOU_THRESHOLD = 0.50
DEFAULT_SCORE_THRESHOLD = 0.25


def box_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    """Axis-aligned IoU between two ``[x1, y1, x2, y2]`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


class ThresholdResult:
    def __init__(
        self,
        threshold: float,
        tp: int,
        fp: int,
        fn: int,
        tn: int,
    ) -> None:
        self.threshold = threshold
        self.tp = tp
        self.fp = fp
        self.fn = fn
        self.tn = tn
        self.precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        self.recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        self.f1 = (
            2 * self.precision * self.recall / (self.precision + self.recall)
            if (self.precision + self.recall) > 0
            else 0.0
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "threshold": self.threshold,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def evaluate_threshold(
    detections_by_image: dict[str, list[dict[str, float]]],
    gt_counts_by_image: dict[str, int],
    score_threshold: float,
    iou_threshold: float = IOU_THRESHOLD,
) -> ThresholdResult:
    """One-to-one greedy TP/FP/FN/TN count at a fixed score threshold.

    ``detections_by_image[image_id]`` is a list of
    ``{"score": float, "gt_index": int | None, "iou": float}`` dicts.
    Mirrors the notebook's ``evaluate_threshold`` (image-level TN, greedy
    highest-score-first one-to-one GT matching).
    """
    tp = fp = fn = tn = 0
    for image_id, detections in detections_by_image.items():
        gt_count = gt_counts_by_image.get(image_id, 0)
        candidates = [d for d in detections if d["score"] >= score_threshold]
        candidates.sort(key=lambda d: d["score"], reverse=True)
        matched_gt_indices: set = set()
        for detection in candidates:
            gt_index = detection.get("gt_index")
            iou = detection.get("iou", 0.0)
            if (
                gt_index is not None
                and iou >= iou_threshold
                and gt_index not in matched_gt_indices
            ):
                tp += 1
                matched_gt_indices.add(gt_index)
            else:
                fp += 1
        fn += max(0, gt_count - len(matched_gt_indices))
        if gt_count == 0 and len(candidates) == 0:
            tn += 1
    return ThresholdResult(score_threshold, tp, fp, fn, tn)


def sweep_thresholds(
    detections_by_image: dict[str, list[dict[str, float]]],
    gt_counts_by_image: dict[str, int],
    thresholds: Iterable[float] = tuple(np.linspace(0.01, 0.99, 99)),
    iou_threshold: float = IOU_THRESHOLD,
) -> list[ThresholdResult]:
    return [
        evaluate_threshold(detections_by_image, gt_counts_by_image, t, iou_threshold)
        for t in thresholds
    ]


def best_f1_result(results: list[ThresholdResult]) -> ThresholdResult:
    return max(results, key=lambda r: r.f1)
