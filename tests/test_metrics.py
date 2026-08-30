from oscar_pipeline.metrics import (
    TEST_METRIC_MAP,
    TRAIN_METRIC_MAP,
    VALIDATION_METRIC_MAP,
    ThresholdResult,
    box_iou,
    evaluate_threshold,
    sweep_thresholds,
)


def test_box_iou_identical_boxes_is_one():
    box = (0, 0, 10, 10)
    assert box_iou(box, box) == 1.0


def test_box_iou_disjoint_boxes_is_zero():
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_box_iou_partial_overlap():
    iou = box_iou((0, 0, 10, 10), (5, 5, 15, 15))
    # intersection = 5x5=25, union = 100+100-25=175
    assert abs(iou - 25 / 175) < 1e-9


def test_threshold_result_precision_recall_f1():
    result = ThresholdResult(threshold=0.5, tp=8, fp=2, fn=2, tn=0)
    assert abs(result.precision - 0.8) < 1e-9
    assert abs(result.recall - 0.8) < 1e-9
    assert abs(result.f1 - 0.8) < 1e-9


def test_threshold_result_handles_zero_denominators():
    result = ThresholdResult(threshold=0.9, tp=0, fp=0, fn=0, tn=5)
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_evaluate_threshold_basic_matching():
    detections_by_image = {
        "img1": [
            {"score": 0.9, "gt_index": 0, "iou": 0.7},
            {"score": 0.4, "gt_index": 0, "iou": 0.6},  # would double-match gt 0 -> counted FP
        ],
        "img2": [],
    }
    gt_counts_by_image = {"img1": 1, "img2": 0}
    result = evaluate_threshold(detections_by_image, gt_counts_by_image, score_threshold=0.3, iou_threshold=0.5)
    assert result.tp == 1
    assert result.fp == 1
    assert result.fn == 0
    assert result.tn == 1  # img2 has no GT and no detections


def test_sweep_thresholds_returns_one_result_per_threshold():
    detections_by_image = {"img1": [{"score": 0.9, "gt_index": 0, "iou": 0.9}]}
    gt_counts_by_image = {"img1": 1}
    results = sweep_thresholds(detections_by_image, gt_counts_by_image, thresholds=[0.1, 0.5, 0.9])
    assert len(results) == 3


def test_metric_maps_match_spec_names():
    assert TRAIN_METRIC_MAP["loss"] == "train/loss_total"
    assert TRAIN_METRIC_MAP["loss_coarse_cls"] == "train/loss_coarse_cls"
    assert VALIDATION_METRIC_MAP["mNoCoAP"] == "validation/mNoCoAP"
    assert VALIDATION_METRIC_MAP["NoCoAP10"] == "validation/NoCoAP10"
    assert VALIDATION_METRIC_MAP["NoCoAP90"] == "validation/NoCoAP90"
    assert TEST_METRIC_MAP["mNoCoAP"] == "test/mNoCoAP"
    assert TEST_METRIC_MAP["precision"] == "test/precision"
    assert TEST_METRIC_MAP["f1"] == "test/f1"
