"""Tests for parse_bench.evaluation.metrics.parse.structural_consistency_metric."""

import pytest

from parse_bench.evaluation.metrics.parse.structural_consistency_metric import (
    StructuralConsistencyMetric,
    _check_table_consistency,
    _mode_value,
)


class TestModeValue:
    def test_single_element(self) -> None:
        assert _mode_value([5]) == 5

    def test_clear_mode(self) -> None:
        assert _mode_value([1, 2, 2, 3]) == 2

    def test_tie_first_occurrence(self) -> None:
        assert _mode_value([1, 2, 1, 2]) == 1

    def test_empty(self) -> None:
        assert _mode_value([]) == 0

    def test_all_same(self) -> None:
        assert _mode_value([3, 3, 3]) == 3


class TestCheckTableConsistency:
    def test_consistent_table(self) -> None:
        html = "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>"
        result = _check_table_consistency(html)
        assert result["consistent"] is True
        assert result["num_rows"] == 2
        assert result["num_cols"] == 2

    def test_inconsistent_table(self) -> None:
        html = "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td></tr></table>"
        result = _check_table_consistency(html)
        assert result["consistent"] is False
        assert result["row_inconsistency"] is True

    def test_empty_table(self) -> None:
        html = "<table></table>"
        result = _check_table_consistency(html)
        assert result["consistent"] is True
        assert result["num_rows"] == 0

    def test_no_table_tag(self) -> None:
        html = "<div>not a table</div>"
        result = _check_table_consistency(html)
        assert result["consistent"] is True

    def test_colspan(self) -> None:
        html = '<table><tr><td colspan="2">Header</td></tr><tr><td>A</td><td>B</td></tr></table>'
        result = _check_table_consistency(html)
        assert result["consistent"] is True
        assert result["num_cols"] == 2

    def test_rowspan(self) -> None:
        html = '<table><tr><td rowspan="2">Left</td><td>Right1</td></tr><tr><td>Right2</td></tr></table>'
        result = _check_table_consistency(html)
        assert result["consistent"] is True
        assert result["num_rows"] == 2
        assert result["num_cols"] == 2

    def test_mixed_th_td(self) -> None:
        html = "<table><tr><th>H1</th><th>H2</th></tr><tr><td>D1</td><td>D2</td></tr></table>"
        result = _check_table_consistency(html)
        assert result["consistent"] is True

    def test_no_rows(self) -> None:
        html = "<table><caption>Caption only</caption></table>"
        result = _check_table_consistency(html)
        assert result["consistent"] is True
        assert result["num_rows"] == 0

    def test_consistency_details(self) -> None:
        html = "<table><tr><td>A</td><td>B</td><td>C</td></tr><tr><td>D</td></tr></table>"
        result = _check_table_consistency(html)
        assert result["consistent"] is False
        assert len(result["row_inconsistency_details"]) > 0


class TestStructuralConsistencyMetric:
    @pytest.fixture
    def metric(self) -> StructuralConsistencyMetric:
        return StructuralConsistencyMetric()

    def test_name(self, metric: StructuralConsistencyMetric) -> None:
        assert metric.name == "structural_consistency"

    def test_no_tables(self, metric: StructuralConsistencyMetric) -> None:
        result = metric.compute(expected="no tables", actual="no tables either")
        assert len(result) == 1
        assert result[0].value == 1.0

    def test_consistent_table(self, metric: StructuralConsistencyMetric) -> None:
        table = "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>"
        result = metric.compute(expected="", actual=table)
        assert result[0].value == 1.0

    def test_inconsistent_table(self, metric: StructuralConsistencyMetric) -> None:
        table = "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td></tr></table>"
        result = metric.compute(expected="", actual=table)
        assert result[0].value == 0.0

    def test_mixed_tables(self, metric: StructuralConsistencyMetric) -> None:
        actual = (
            "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>"
            "<table><tr><td>X</td><td>Y</td></tr><tr><td>Z</td></tr></table>"
        )
        result = metric.compute(expected="", actual=actual)
        assert result[0].value == pytest.approx(0.5)

    def test_metadata_present(self, metric: StructuralConsistencyMetric) -> None:
        table = "<table><tr><td>A</td><td>B</td></tr></table>"
        result = metric.compute(expected="", actual=table)
        assert result[0].metadata is not None
        assert "tables_found_actual" in result[0].metadata
        assert "tables_consistent" in result[0].metadata

    def test_details_present(self, metric: StructuralConsistencyMetric) -> None:
        table = "<table><tr><td>A</td><td>B</td></tr></table>"
        result = metric.compute(expected="", actual=table)
        assert result[0].details is not None
        assert len(result[0].details) > 0
