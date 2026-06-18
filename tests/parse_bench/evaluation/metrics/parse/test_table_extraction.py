"""Tests for parse_bench.evaluation.metrics.parse.table_extraction."""

from parse_bench.evaluation.metrics.parse.table_extraction import (
    extract_html_tables,
    extract_normalized_tables,
    extract_table_pairs,
)


class TestExtractHtmlTables:
    def test_empty_string(self) -> None:
        assert extract_html_tables("") == []

    def test_no_tables(self) -> None:
        assert extract_html_tables("Just some text without tables.") == []

    def test_single_table(self) -> None:
        content = "<table><tr><td>A</td></tr></table>"
        result = extract_html_tables(content)
        assert len(result) == 1
        assert "<table>" in result[0]
        assert "</table>" in result[0]

    def test_multiple_tables(self) -> None:
        content = "<table><tr><td>1</td></tr></table> text <table><tr><td>2</td></tr></table>"
        result = extract_html_tables(content)
        assert len(result) == 2

    def test_nested_tables(self) -> None:
        content = "<table><tr><td><table><tr><td>inner</td></tr></table></td></tr></table>"
        result = extract_html_tables(content)
        assert len(result) == 1
        assert "inner" in result[0]

    def test_table_with_attributes(self) -> None:
        content = '<table class="data"><tr><td>A</td></tr></table>'
        result = extract_html_tables(content)
        assert len(result) == 1

    def test_case_insensitive(self) -> None:
        content = "<TABLE><TR><TD>A</TD></TR></TABLE>"
        result = extract_html_tables(content)
        assert len(result) == 1

    def test_tabledata_not_matched(self) -> None:
        content = "<tabledata>not a table</tabledata>"
        result = extract_html_tables(content)
        assert len(result) == 0

    def test_unclosed_table(self) -> None:
        content = "<table><tr><td>no closing tag"
        result = extract_html_tables(content)
        assert len(result) == 1
        assert result[0] == content

    def test_table_with_surrounding_markdown(self) -> None:
        content = "# Title\n\nSome paragraph.\n\n<table><tr><td>data</td></tr></table>\n\nMore text."
        result = extract_html_tables(content)
        assert len(result) == 1
        assert "data" in result[0]


class TestExtractNormalizedTables:
    def test_no_tables(self) -> None:
        tables, n = extract_normalized_tables("no tables here", side="actual")
        assert tables == []
        assert n == 0

    def test_valid_table(self) -> None:
        md = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>"
        tables, n = extract_normalized_tables(md, side="actual")
        assert len(tables) == 1
        assert n == 0
        assert tables[0].raw_html == md

    def test_gt_with_valid_table(self) -> None:
        md = "<table><tr><td>X</td></tr></table>"
        tables, n = extract_normalized_tables(md, side="expected", doc_id="test_doc")
        assert len(tables) == 1
        assert n == 0

    def test_actual_with_valid_table(self) -> None:
        md = "<table><tr><td>Y</td></tr></table>"
        tables, n = extract_normalized_tables(md, side="actual")
        assert len(tables) == 1
        assert n == 0


class TestExtractTablePairs:
    def test_both_sides(self) -> None:
        table_html = "<table><tr><td>X</td><td>Y</td></tr></table>"
        expected, actual, counts = extract_table_pairs(table_html, table_html)
        assert counts.expected == 1
        assert counts.actual == 1
        assert counts.unparseable_pred == 0

    def test_no_tables_both_sides(self) -> None:
        expected, actual, counts = extract_table_pairs("no tables", "no tables")
        assert counts.expected == 0
        assert counts.actual == 0
