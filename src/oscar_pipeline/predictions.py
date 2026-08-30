"""Load mmdetection ``predictions.pkl`` + Pascal-VOC XML ground truth.

Ported from the notebook's post-hoc analysis cell (prediction-format
normalization + IoU-based greedy matching). Shared by ``scripts/test.py``
(for the one-time protected-test precision/recall/F1) and
``scripts/posthoc_analysis.py`` (for the full diagnostic report).
"""

from __future__ import annotations

import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .metrics import box_iou

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def normalize_prediction(prediction) -> np.ndarray:
    """Normalize one image's raw mmdet output to an ``(N, 6)`` array.

    Columns: ``x1, y1, x2, y2, score, class_id``. Handles the
    ``(bbox_results, mask_results)`` tuple case, the standard per-class
    list-of-arrays case, and the single raw-array case.
    """
    if isinstance(prediction, tuple):
        prediction = prediction[0]

    if isinstance(prediction, list):
        rows = []
        for class_id, class_array in enumerate(prediction):
            arr = np.asarray(class_array)
            if arr.ndim == 2 and arr.shape[1] >= 5:
                class_column = np.full((arr.shape[0], 1), class_id, dtype=arr.dtype)
                rows.append(np.hstack([arr[:, :5], class_column]))
        if rows:
            return np.concatenate(rows, axis=0)
        return np.zeros((0, 6))

    arr = np.asarray(prediction)
    if arr.ndim == 2 and arr.shape[1] >= 5:
        class_column = np.zeros((arr.shape[0], 1), dtype=arr.dtype)
        return np.hstack([arr[:, :5], class_column])
    return np.zeros((0, 6))


def load_predictions(pickle_path: Path | str) -> list[np.ndarray]:
    with open(pickle_path, "rb") as f:
        raw = pickle.load(f)
    if isinstance(raw, dict):
        for key in ("bbox_results", "results", "predictions"):
            if key in raw:
                raw = raw[key]
                break
    return [normalize_prediction(p) for p in raw]


def load_ground_truth_boxes(xml_path: Path | str) -> list[tuple[float, float, float, float]]:
    tree = ET.parse(str(xml_path))
    boxes = []
    for obj in tree.getroot().findall(".//object"):
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        boxes.append(
            (
                float(bndbox.findtext("xmin")),
                float(bndbox.findtext("ymin")),
                float(bndbox.findtext("xmax")),
                float(bndbox.findtext("ymax")),
            )
        )
    return boxes


def find_image_file(image_dir: Path, image_id: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = image_dir / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    matches = list(image_dir.rglob(f"{image_id}.*"))
    return matches[0] if matches else None


def match_detections_to_gt(
    detections: np.ndarray, gt_boxes: list[tuple[float, float, float, float]]
) -> list[dict]:
    """Greedy nearest-by-IoU match, one row per detection (ported as-is)."""
    rows = []
    for det in detections:
        x1, y1, x2, y2, score, class_id = det[:6]
        best_iou, best_gt_index = 0.0, None
        for gt_index, gt_box in enumerate(gt_boxes):
            iou = box_iou((x1, y1, x2, y2), gt_box)
            if iou > best_iou:
                best_iou, best_gt_index = iou, gt_index
        rows.append(
            {
                "score": float(score),
                "class_id": int(class_id),
                "box": (float(x1), float(y1), float(x2), float(y2)),
                "gt_index": best_gt_index,
                "iou": best_iou,
            }
        )
    return rows
