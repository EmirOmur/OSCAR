#!/usr/bin/env python
"""One-time evaluation of the final model on the protected test split.

Ported from the notebook's cell 83 (``tools/test_det.py --eval mNoCoAP`` on
``test_full``) and extended with the precision/recall/F1 auxiliary IoU
analysis (ported from the post-hoc cells) so a single command produces the
complete test-metric set the spec asks for: mNoCoAP, NoCoAP10-90,
precision, recall, F1.

Per spec section 7: NO test loss is computed or reported here — only
evaluation metrics, matching the original pipeline exactly. This script is
meant to run exactly once per final model; nothing here participates in HPO
or early stopping (the protected split is never touched anywhere else in
this project except here).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oscar_pipeline.checkpointing import validate_checkpoint  # noqa: E402
from oscar_pipeline.logging_utils import parse_final_evaluation, setup_logger  # noqa: E402
from oscar_pipeline.metrics import (  # noqa: E402
    IOU_THRESHOLD,
    TEST_METRIC_MAP,
    best_f1_result,
    sweep_thresholds,
)
from oscar_pipeline.paths import ProjectPaths  # noqa: E402
from oscar_pipeline.predictions import (  # noqa: E402
    load_ground_truth_boxes,
    load_predictions,
    match_detections_to_gt,
)

logger = setup_logger("test")


def run_test_inference(repo_dir: Path, config_path: Path, checkpoint_path: Path, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = work_dir / "predictions.pkl"
    log_path = work_dir / "test_eval.log"
    command = [
        sys.executable, str(repo_dir / "tools" / "test_det.py"),
        str(config_path), str(checkpoint_path),
        "--eval", "mNoCoAP",
        "--work-dir", str(work_dir),
        "--out", str(predictions_path),
    ]
    logger.info("Running: %s", " ".join(command))
    with open(log_path, "w", encoding="utf-8") as log_file:
        result = subprocess.run(command, cwd=str(repo_dir), stdout=log_file, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"Test evaluation failed (exit={result.returncode}); see {log_path}")
    return predictions_path, log_path


def compute_precision_recall_f1(
    predictions_path: Path, image_dir: Path, annotation_dir: Path, test_split_ids: list[str]
) -> dict:
    all_predictions = load_predictions(predictions_path)
    detections_by_image: dict[str, list[dict]] = {}
    gt_counts_by_image: dict[str, int] = {}

    for image_id, detections in zip(test_split_ids, all_predictions):
        xml_path = annotation_dir / f"{image_id}.xml"
        gt_boxes = load_ground_truth_boxes(xml_path) if xml_path.exists() else []
        gt_counts_by_image[image_id] = len(gt_boxes)
        detections_by_image[image_id] = match_detections_to_gt(detections, gt_boxes)

    sweep = sweep_thresholds(detections_by_image, gt_counts_by_image, iou_threshold=IOU_THRESHOLD)
    best = best_f1_result(sweep)
    return {
        "precision": best.precision,
        "recall": best.recall,
        "f1": best.f1,
        "best_threshold": best.threshold,
        "iou_threshold": IOU_THRESHOLD,
        "note": "IoU-based auxiliary analysis; primary metric remains mNoCoAP.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Generated mmdet config path")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-split", required=True, help="Path to test_full.txt")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--annotation-dir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    validate_checkpoint(args.checkpoint)

    work_dir = paths.experiment_dir / "final_test_once"
    predictions_path, log_path = run_test_inference(
        paths.repo_dir, Path(args.config), Path(args.checkpoint), work_dir
    )

    raw_metrics = parse_final_evaluation(log_path.read_text(encoding="utf-8", errors="replace"))
    test_split_ids = Path(args.test_split).read_text(encoding="utf-8").split()

    aux = compute_precision_recall_f1(
        predictions_path, Path(args.image_dir), Path(args.annotation_dir), test_split_ids
    )
    raw_metrics.update({"precision": aux["precision"], "recall": aux["recall"], "f1": aux["f1"], "best_threshold": aux["best_threshold"]})

    result = {"raw": raw_metrics, "auxiliary_iou_analysis": aux}
    for source_key, metric_name in TEST_METRIC_MAP.items():
        if source_key in raw_metrics:
            result[metric_name] = raw_metrics[source_key]

    out_path = Path(args.out) if args.out else work_dir / "test_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Wrote %s", out_path)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
