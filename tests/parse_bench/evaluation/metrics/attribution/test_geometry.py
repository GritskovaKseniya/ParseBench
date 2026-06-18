"""Tests for parse_bench.evaluation.metrics.attribution.geometry."""

import numpy as np
import pytest

from parse_bench.evaluation.metrics.attribution.geometry import (
    coco_to_xyxy,
    compute_ioa,
    compute_ioa_matrix,
    compute_overlap_matrix,
    normalize_bbox_to_unit,
)


class TestCocoToXyxy:
    def test_basic(self) -> None:
        assert coco_to_xyxy([10.0, 20.0, 30.0, 40.0]) == [10.0, 20.0, 40.0, 60.0]

    def test_zero_origin(self) -> None:
        assert coco_to_xyxy([0.0, 0.0, 5.0, 5.0]) == [0.0, 0.0, 5.0, 5.0]


class TestNormalizeBboxToUnit:
    def test_list_input(self) -> None:
        result = normalize_bbox_to_unit([100.0, 200.0, 50.0, 80.0], 1000.0, 1000.0)
        assert result == pytest.approx([0.1, 0.2, 0.05, 0.08])

    def test_dict_input(self) -> None:
        bbox = {"x": 100.0, "y": 200.0, "w": 50.0, "h": 80.0}
        result = normalize_bbox_to_unit(bbox, 1000.0, 1000.0)
        assert result == pytest.approx([0.1, 0.2, 0.05, 0.08])

    def test_full_page(self) -> None:
        result = normalize_bbox_to_unit([0, 0, 800, 600], 800, 600)
        assert result == pytest.approx([0.0, 0.0, 1.0, 1.0])


class TestComputeIoa:
    def test_identical(self) -> None:
        box = [0.0, 0.0, 10.0, 10.0]
        assert compute_ioa(box, box) == pytest.approx(1.0)

    def test_pred_fully_contains_gt(self) -> None:
        gt = [2.0, 2.0, 8.0, 8.0]
        pred = [0.0, 0.0, 10.0, 10.0]
        assert compute_ioa(gt, pred) == pytest.approx(1.0)

    def test_no_overlap(self) -> None:
        gt = [0.0, 0.0, 5.0, 5.0]
        pred = [10.0, 10.0, 20.0, 20.0]
        assert compute_ioa(gt, pred) == 0.0

    def test_partial_overlap(self) -> None:
        gt = [0.0, 0.0, 10.0, 10.0]
        pred = [5.0, 5.0, 15.0, 15.0]
        # Intersection: 5x5 = 25
        # GT area: 100
        assert compute_ioa(gt, pred) == pytest.approx(0.25)

    def test_zero_area_gt(self) -> None:
        gt = [5.0, 5.0, 5.0, 5.0]
        pred = [0.0, 0.0, 10.0, 10.0]
        assert compute_ioa(gt, pred) == 0.0


class TestComputeIoaMatrix:
    def test_empty_gt(self) -> None:
        gt = np.array([]).reshape(0, 4)
        pred = np.array([[0, 0, 10, 10]])
        result = compute_ioa_matrix(gt, pred)
        assert result.shape == (0, 1)

    def test_empty_pred(self) -> None:
        gt = np.array([[0, 0, 10, 10]])
        pred = np.array([]).reshape(0, 4)
        result = compute_ioa_matrix(gt, pred)
        assert result.shape == (1, 0)

    def test_full_containment(self) -> None:
        gt = np.array([[2.0, 2.0, 8.0, 8.0]])
        pred = np.array([[0.0, 0.0, 10.0, 10.0]])
        result = compute_ioa_matrix(gt, pred)
        assert result[0, 0] == pytest.approx(1.0)

    def test_multiple_boxes(self) -> None:
        gt = np.array([[0.0, 0.0, 5.0, 5.0], [10.0, 10.0, 15.0, 15.0]])
        pred = np.array([[0.0, 0.0, 10.0, 10.0]])
        result = compute_ioa_matrix(gt, pred)
        assert result.shape == (2, 1)
        assert result[0, 0] == pytest.approx(1.0)
        assert result[1, 0] == pytest.approx(0.0)


class TestComputeOverlapMatrix:
    def test_empty_gt(self) -> None:
        gt = np.array([]).reshape(0, 4)
        pred = np.array([[0, 0, 10, 10]])
        result = compute_overlap_matrix(gt, pred)
        assert result.shape == (0, 1)

    def test_empty_pred(self) -> None:
        gt = np.array([[0, 0, 10, 10]])
        pred = np.array([]).reshape(0, 4)
        result = compute_overlap_matrix(gt, pred)
        assert result.shape == (1, 0)

    def test_merge_case(self) -> None:
        gt = np.array([[2.0, 2.0, 8.0, 8.0]])
        pred = np.array([[0.0, 0.0, 10.0, 10.0]])
        result = compute_overlap_matrix(gt, pred)
        assert result[0, 0] == pytest.approx(1.0)

    def test_split_case(self) -> None:
        gt = np.array([[0.0, 0.0, 10.0, 10.0]])
        pred = np.array([[2.0, 2.0, 8.0, 8.0]])
        result = compute_overlap_matrix(gt, pred)
        assert result[0, 0] == pytest.approx(1.0)

    def test_no_overlap(self) -> None:
        gt = np.array([[0.0, 0.0, 5.0, 5.0]])
        pred = np.array([[10.0, 10.0, 20.0, 20.0]])
        result = compute_overlap_matrix(gt, pred)
        assert result[0, 0] == pytest.approx(0.0)
