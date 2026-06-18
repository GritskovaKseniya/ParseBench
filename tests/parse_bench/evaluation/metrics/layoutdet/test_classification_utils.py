"""Tests for parse_bench.evaluation.metrics.layoutdet.classification_utils."""

import numpy as np

from parse_bench.evaluation.metrics.layoutdet.classification_utils import (
    compute_map_at_thresholds,
    compute_per_class_metrics,
    match_predictions_to_gt,
)


class TestMatchPredictionsToGt:
    def test_empty_predictions(self) -> None:
        pred_boxes = np.array([]).reshape(0, 4)
        pred_scores = np.array([])
        pred_classes = np.array([])
        gt_boxes = np.array([[0, 0, 10, 10]])
        gt_classes = np.array([0])
        y_true, y_score = match_predictions_to_gt(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes)
        assert len(y_true) == 0
        assert len(y_score) == 0

    def test_empty_gt(self) -> None:
        pred_boxes = np.array([[0, 0, 10, 10]])
        pred_scores = np.array([0.9])
        pred_classes = np.array([0])
        gt_boxes = np.array([]).reshape(0, 4)
        gt_classes = np.array([])
        y_true, y_score = match_predictions_to_gt(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes)
        assert len(y_true) == 1
        assert y_true[0] == 0
        assert y_score[0] == 0.9

    def test_perfect_match(self) -> None:
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
        scores = np.array([0.9, 0.8])
        classes = np.array([0, 0])
        y_true, y_score = match_predictions_to_gt(boxes, scores, classes, boxes, classes)
        assert np.sum(y_true) == 2

    def test_class_mismatch(self) -> None:
        pred_boxes = np.array([[0, 0, 10, 10]])
        pred_scores = np.array([0.9])
        pred_classes = np.array([0])
        gt_boxes = np.array([[0, 0, 10, 10]])
        gt_classes = np.array([1])
        y_true, _ = match_predictions_to_gt(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes)
        assert y_true[0] == 0

    def test_below_iou_threshold(self) -> None:
        pred_boxes = np.array([[0, 0, 10, 10]])
        pred_scores = np.array([0.9])
        pred_classes = np.array([0])
        gt_boxes = np.array([[100, 100, 110, 110]])
        gt_classes = np.array([0])
        y_true, _ = match_predictions_to_gt(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes)
        assert y_true[0] == 0

    def test_greedy_matching_order(self) -> None:
        pred_boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
        pred_scores = np.array([0.9, 0.5])
        pred_classes = np.array([0, 0])
        gt_boxes = np.array([[0, 0, 10, 10]])
        gt_classes = np.array([0])
        y_true, _ = match_predictions_to_gt(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes)
        # Higher score pred should match, lower should not
        assert np.sum(y_true) == 1


class TestComputePerClassMetrics:
    def test_no_predictions_no_gt(self) -> None:
        result = compute_per_class_metrics([], [], ["cat"])
        assert result["cat"]["precision"] == 0.0
        assert result["cat"]["recall"] == 0.0
        assert result["cat"]["support"] == 0

    def test_no_predictions_with_gt(self) -> None:
        gt = [{"bbox": [0, 0, 10, 10], "class_name": "cat"}]
        result = compute_per_class_metrics([], gt, ["cat"])
        assert result["cat"]["precision"] == 0.0
        assert result["cat"]["recall"] == 0.0
        assert result["cat"]["support"] == 1

    def test_perfect_detection(self) -> None:
        preds = [{"bbox": [0, 0, 10, 10], "class_name": "cat", "score": 0.9}]
        gt = [{"bbox": [0, 0, 10, 10], "class_name": "cat"}]
        result = compute_per_class_metrics(preds, gt, ["cat"])
        assert result["cat"]["precision"] == 1.0
        assert result["cat"]["recall"] == 1.0
        assert result["cat"]["f1"] == 1.0

    def test_false_positive(self) -> None:
        preds = [
            {"bbox": [0, 0, 10, 10], "class_name": "cat", "score": 0.9},
            {"bbox": [50, 50, 60, 60], "class_name": "cat", "score": 0.5},
        ]
        gt = [{"bbox": [0, 0, 10, 10], "class_name": "cat"}]
        result = compute_per_class_metrics(preds, gt, ["cat"])
        assert result["cat"]["precision"] == 0.5
        assert result["cat"]["recall"] == 1.0

    def test_with_example_id_pages(self) -> None:
        preds = [
            {"bbox": [0, 0, 10, 10], "class_name": "cat", "score": 0.9, "example_id": "p1"},
        ]
        gt = [
            {"bbox": [0, 0, 10, 10], "class_name": "cat", "example_id": "p1"},
        ]
        result = compute_per_class_metrics(preds, gt, ["cat"])
        assert result["cat"]["precision"] == 1.0
        assert result["cat"]["recall"] == 1.0

    def test_multiple_classes(self) -> None:
        preds = [
            {"bbox": [0, 0, 10, 10], "class_name": "cat", "score": 0.9},
            {"bbox": [20, 20, 30, 30], "class_name": "dog", "score": 0.8},
        ]
        gt = [
            {"bbox": [0, 0, 10, 10], "class_name": "cat"},
            {"bbox": [20, 20, 30, 30], "class_name": "dog"},
        ]
        result = compute_per_class_metrics(preds, gt, ["cat", "dog"])
        assert result["cat"]["recall"] == 1.0
        assert result["dog"]["recall"] == 1.0


class TestComputeMapAtThresholds:
    def test_perfect_detection(self) -> None:
        preds = [{"bbox": [0, 0, 10, 10], "class_name": "cat", "score": 0.9}]
        gt = [{"bbox": [0, 0, 10, 10], "class_name": "cat"}]
        result = compute_map_at_thresholds(preds, gt, ["cat"])
        assert "mAP@[.50:.95]" in result
        assert "AP50" in result
        assert "AP75" in result
        assert result["AP50"] == 1.0

    def test_no_detections(self) -> None:
        gt = [{"bbox": [0, 0, 10, 10], "class_name": "cat"}]
        result = compute_map_at_thresholds([], gt, ["cat"])
        assert result["mAP@[.50:.95]"] == 0.0
        assert result["AP50"] == 0.0

    def test_custom_thresholds(self) -> None:
        preds = [{"bbox": [0, 0, 10, 10], "class_name": "cat", "score": 0.9}]
        gt = [{"bbox": [0, 0, 10, 10], "class_name": "cat"}]
        result = compute_map_at_thresholds(preds, gt, ["cat"], iou_thresholds=[0.5])
        assert result["AP50"] == 1.0
