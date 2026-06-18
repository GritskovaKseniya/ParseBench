"""Tests for parse_bench.evaluation.metrics.layoutdet.iou."""

import numpy as np
import pytest

from parse_bench.evaluation.metrics.layoutdet.iou import (
    coco_to_xyxy,
    compute_iou,
    compute_iou_matrix,
)


class TestComputeIou:
    def test_identical_boxes(self) -> None:
        box = [0.0, 0.0, 10.0, 10.0]
        assert compute_iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self) -> None:
        box1 = [0.0, 0.0, 5.0, 5.0]
        box2 = [10.0, 10.0, 20.0, 20.0]
        assert compute_iou(box1, box2) == 0.0

    def test_partial_overlap(self) -> None:
        box1 = [0.0, 0.0, 10.0, 10.0]
        box2 = [5.0, 5.0, 15.0, 15.0]
        # Intersection: 5x5 = 25
        # Union: 100 + 100 - 25 = 175
        assert compute_iou(box1, box2) == pytest.approx(25.0 / 175.0)

    def test_one_inside_other(self) -> None:
        outer = [0.0, 0.0, 10.0, 10.0]
        inner = [2.0, 2.0, 8.0, 8.0]
        inner_area = 6 * 6
        outer_area = 10 * 10
        expected = inner_area / outer_area
        assert compute_iou(outer, inner) == pytest.approx(expected)

    def test_touching_edges(self) -> None:
        box1 = [0.0, 0.0, 5.0, 5.0]
        box2 = [5.0, 0.0, 10.0, 5.0]
        assert compute_iou(box1, box2) == 0.0

    def test_zero_area_box(self) -> None:
        box1 = [5.0, 5.0, 5.0, 5.0]  # zero area (point)
        box2 = [0.0, 0.0, 10.0, 10.0]
        assert compute_iou(box1, box2) == 0.0

    def test_symmetry(self) -> None:
        box1 = [0.0, 0.0, 8.0, 8.0]
        box2 = [3.0, 3.0, 12.0, 12.0]
        assert compute_iou(box1, box2) == pytest.approx(compute_iou(box2, box1))


class TestComputeIouMatrix:
    def test_empty_boxes1(self) -> None:
        boxes1 = np.array([]).reshape(0, 4)
        boxes2 = np.array([[0, 0, 10, 10]])
        result = compute_iou_matrix(boxes1, boxes2)
        assert result.shape == (0, 1)

    def test_empty_boxes2(self) -> None:
        boxes1 = np.array([[0, 0, 10, 10]])
        boxes2 = np.array([]).reshape(0, 4)
        result = compute_iou_matrix(boxes1, boxes2)
        assert result.shape == (1, 0)

    def test_identical(self) -> None:
        boxes = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
        result = compute_iou_matrix(boxes, boxes)
        assert result.shape == (2, 2)
        assert result[0, 0] == pytest.approx(1.0)
        assert result[1, 1] == pytest.approx(1.0)
        assert result[0, 1] == pytest.approx(0.0)
        assert result[1, 0] == pytest.approx(0.0)

    def test_partial_overlap_matrix(self) -> None:
        boxes1 = np.array([[0.0, 0.0, 10.0, 10.0]])
        boxes2 = np.array([[5.0, 5.0, 15.0, 15.0]])
        result = compute_iou_matrix(boxes1, boxes2)
        assert result.shape == (1, 1)
        assert result[0, 0] == pytest.approx(25.0 / 175.0)

    def test_multiple_boxes(self) -> None:
        boxes1 = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
        boxes2 = np.array([[0.0, 0.0, 10.0, 10.0]])
        result = compute_iou_matrix(boxes1, boxes2)
        assert result.shape == (2, 1)
        assert result[0, 0] == pytest.approx(1.0)
        assert result[1, 0] == pytest.approx(25.0 / 175.0)


class TestCocoToXyxy:
    def test_basic(self) -> None:
        assert coco_to_xyxy([10.0, 20.0, 30.0, 40.0]) == [10.0, 20.0, 40.0, 60.0]

    def test_zero_origin(self) -> None:
        assert coco_to_xyxy([0.0, 0.0, 5.0, 5.0]) == [0.0, 0.0, 5.0, 5.0]

    def test_zero_size(self) -> None:
        assert coco_to_xyxy([3.0, 4.0, 0.0, 0.0]) == [3.0, 4.0, 3.0, 4.0]
