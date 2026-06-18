"""Tests for parse_bench.utils.text_aggregation."""

from parse_bench.utils.text_aggregation import (
    aggregate_text_by_bbox,
    group_cells_into_lines,
    match_cell_to_bbox,
    point_in_bbox,
)


class TestPointInBbox:
    def test_inside(self) -> None:
        assert point_in_bbox(5.0, 5.0, [0.0, 0.0, 10.0, 10.0]) is True

    def test_on_left_edge(self) -> None:
        assert point_in_bbox(0.0, 5.0, [0.0, 0.0, 10.0, 10.0]) is True

    def test_on_right_edge(self) -> None:
        assert point_in_bbox(10.0, 5.0, [0.0, 0.0, 10.0, 10.0]) is True

    def test_on_top_edge(self) -> None:
        assert point_in_bbox(5.0, 0.0, [0.0, 0.0, 10.0, 10.0]) is True

    def test_on_bottom_edge(self) -> None:
        assert point_in_bbox(5.0, 10.0, [0.0, 0.0, 10.0, 10.0]) is True

    def test_outside_left(self) -> None:
        assert point_in_bbox(-1.0, 5.0, [0.0, 0.0, 10.0, 10.0]) is False

    def test_outside_right(self) -> None:
        assert point_in_bbox(11.0, 5.0, [0.0, 0.0, 10.0, 10.0]) is False

    def test_outside_top(self) -> None:
        assert point_in_bbox(5.0, -1.0, [0.0, 0.0, 10.0, 10.0]) is False

    def test_outside_bottom(self) -> None:
        assert point_in_bbox(5.0, 11.0, [0.0, 0.0, 10.0, 10.0]) is False

    def test_offset_bbox(self) -> None:
        assert point_in_bbox(15.0, 25.0, [10.0, 20.0, 10.0, 10.0]) is True
        assert point_in_bbox(9.0, 25.0, [10.0, 20.0, 10.0, 10.0]) is False


class TestMatchCellToBbox:
    def test_match_first_bbox(self) -> None:
        cell = [0.0, 0.0, 10.0, 10.0]  # center at (5, 5)
        bboxes = [[0.0, 0.0, 20.0, 20.0], [30.0, 30.0, 20.0, 20.0]]
        assert match_cell_to_bbox(cell, bboxes) == 0

    def test_match_second_bbox(self) -> None:
        cell = [35.0, 35.0, 10.0, 10.0]  # center at (40, 40)
        bboxes = [[0.0, 0.0, 20.0, 20.0], [30.0, 30.0, 20.0, 20.0]]
        assert match_cell_to_bbox(cell, bboxes) == 1

    def test_no_match(self) -> None:
        cell = [100.0, 100.0, 10.0, 10.0]  # center at (105, 105)
        bboxes = [[0.0, 0.0, 20.0, 20.0], [30.0, 30.0, 20.0, 20.0]]
        assert match_cell_to_bbox(cell, bboxes) is None

    def test_empty_bboxes(self) -> None:
        cell = [5.0, 5.0, 10.0, 10.0]
        assert match_cell_to_bbox(cell, []) is None


class TestGroupCellsIntoLines:
    def test_empty_cells(self) -> None:
        assert group_cells_into_lines([]) == []

    def test_single_cell(self) -> None:
        cells = [{"bbox": [0, 0, 10, 10], "text": "a"}]
        result = group_cells_into_lines(cells)
        assert len(result) == 1
        assert result[0][0]["text"] == "a"

    def test_two_cells_same_line(self) -> None:
        cells = [
            {"bbox": [20, 0, 10, 10], "text": "b"},
            {"bbox": [0, 0, 10, 10], "text": "a"},
        ]
        result = group_cells_into_lines(cells)
        assert len(result) == 1
        assert [c["text"] for c in result[0]] == ["a", "b"]

    def test_two_lines(self) -> None:
        cells = [
            {"bbox": [0, 0, 10, 10], "text": "top-left"},
            {"bbox": [20, 0, 10, 10], "text": "top-right"},
            {"bbox": [0, 50, 10, 10], "text": "bottom-left"},
            {"bbox": [20, 50, 10, 10], "text": "bottom-right"},
        ]
        result = group_cells_into_lines(cells)
        assert len(result) == 2
        assert [c["text"] for c in result[0]] == ["top-left", "top-right"]
        assert [c["text"] for c in result[1]] == ["bottom-left", "bottom-right"]

    def test_custom_threshold(self) -> None:
        cells = [
            {"bbox": [0, 0, 10, 10], "text": "a"},
            {"bbox": [0, 3, 10, 10], "text": "b"},
        ]
        result_loose = group_cells_into_lines(cells, y_threshold_ratio=0.5)
        assert len(result_loose) == 1

        result_tight = group_cells_into_lines(cells, y_threshold_ratio=0.1)
        assert len(result_tight) == 2


class TestAggregateTextByBbox:
    def test_basic_aggregation(self) -> None:
        pdf_cells = [
            [
                {"bbox": [5, 5, 2, 2], "text": "hello"},
                {"bbox": [10, 5, 2, 2], "text": "world"},
            ]
        ]
        layout_bboxes = [[0, 0, 20, 20]]
        result, unmatched = aggregate_text_by_bbox(pdf_cells, layout_bboxes)
        assert 0 in result
        assert "hello" in result[0]
        assert "world" in result[0]
        assert len(unmatched) == 0

    def test_unmatched_cells(self) -> None:
        pdf_cells = [
            [
                {"bbox": [5, 5, 2, 2], "text": "inside"},
                {"bbox": [100, 100, 2, 2], "text": "outside"},
            ]
        ]
        layout_bboxes = [[0, 0, 20, 20]]
        result, unmatched = aggregate_text_by_bbox(pdf_cells, layout_bboxes)
        assert 0 in result
        assert result[0] == "inside"
        assert len(unmatched) == 1
        assert unmatched[0]["text"] == "outside"

    def test_transform_fn(self) -> None:
        pdf_cells = [[{"bbox": [50, 50, 20, 20], "text": "scaled"}]]
        layout_bboxes = [[0, 0, 10, 10]]

        def scale_down(bbox: list[float]) -> list[float]:
            return [b / 10 for b in bbox]

        result, unmatched = aggregate_text_by_bbox(pdf_cells, layout_bboxes, transform_fn=scale_down)
        assert 0 in result
        assert result[0] == "scaled"

    def test_empty_cells(self) -> None:
        result, unmatched = aggregate_text_by_bbox([], [[0, 0, 10, 10]])
        assert result == {}
        assert unmatched == []

    def test_multiple_bboxes(self) -> None:
        pdf_cells = [
            [
                {"bbox": [5, 5, 2, 2], "text": "box1"},
                {"bbox": [35, 35, 2, 2], "text": "box2"},
            ]
        ]
        layout_bboxes = [[0, 0, 20, 20], [30, 30, 20, 20]]
        result, unmatched = aggregate_text_by_bbox(pdf_cells, layout_bboxes)
        assert result[0] == "box1"
        assert result[1] == "box2"
        assert len(unmatched) == 0

    def test_multiline_aggregation(self) -> None:
        pdf_cells = [
            [
                {"bbox": [1, 1, 2, 2], "text": "line1-a"},
                {"bbox": [5, 1, 2, 2], "text": "line1-b"},
                {"bbox": [1, 50, 2, 2], "text": "line2-a"},
            ]
        ]
        layout_bboxes = [[0, 0, 100, 100]]
        result, _ = aggregate_text_by_bbox(pdf_cells, layout_bboxes)
        assert result[0] == "line1-a line1-b\nline2-a"
