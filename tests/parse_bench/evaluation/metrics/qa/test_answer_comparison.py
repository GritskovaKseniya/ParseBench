"""Tests for parse_bench.evaluation.metrics.qa.answer_comparison."""

import pytest

from parse_bench.evaluation.metrics.qa.answer_comparison import AnswerComparisonMetric


@pytest.fixture
def metric() -> AnswerComparisonMetric:
    return AnswerComparisonMetric()


class TestSingleChoice:
    def test_exact_match(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("A", "A", "single_choice")
        assert result.value == 1.0

    def test_case_insensitive(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("Option A", "option a", "single_choice")
        assert result.value == 1.0

    def test_letter_extraction(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("The answer is B", "B", "single_choice")
        assert result.value == 1.0

    def test_mismatch(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("A", "B", "single_choice")
        assert result.value == 0.0

    def test_special_formatting_stripped(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("**A**", "A", "single_choice")
        assert result.value == 1.0


class TestMultipleChoice:
    def test_same_set(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("A, B, C", "A, B, C", "multiple_choice")
        assert result.value == 1.0

    def test_different_order(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("C, B, A", "A, B, C", "multiple_choice")
        assert result.value == 1.0

    def test_mismatch(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("A, B", "A, C", "multiple_choice")
        assert result.value == 0.0

    def test_subset_fails(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("A", "A, B", "multiple_choice")
        assert result.value == 0.0


class TestNumerical:
    def test_exact(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("42", "42", "numerical")
        assert result.value == 1.0

    def test_with_tolerance(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("42.5", "42", "numerical", metadata={"tolerance": 1.0})
        assert result.value == 1.0

    def test_outside_tolerance(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("50", "42", "numerical", metadata={"tolerance": 1.0})
        assert result.value == 0.0

    def test_no_number(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("not a number", "42", "numerical")
        assert result.value == 0.0

    def test_comma_separated_number(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("1,000", "1000", "numerical")
        assert result.value == 1.0

    def test_negative_number(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("-5", "-5", "numerical")
        assert result.value == 1.0

    def test_answer_prefix_stripped(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("Answer: 42", "42", "numerical")
        assert result.value == 1.0

    def test_scientific_notation(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("1.5e3", "1500", "numerical")
        assert result.value == 1.0


class TestFreeText:
    def test_exact_match(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("hello world", "hello world", "free_text")
        assert result.value == 1.0

    def test_case_insensitive(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("Hello World", "hello world", "free_text")
        assert result.value == 1.0

    def test_whitespace_stripped(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("  hello world  ", "hello world", "free_text")
        assert result.value == 1.0

    def test_comma_separated_order_independent(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("b, a", "a, b", "free_text")
        assert result.value == 1.0

    def test_mismatch(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("hello", "world", "free_text")
        assert result.value == 0.0


class TestUnknownType:
    def test_unknown_type_returns_zero(self, metric: AnswerComparisonMetric) -> None:
        result = metric.compare("a", "a", "unknown_type")
        assert result.value == 0.0
        assert result.metadata is not None
        assert "error" in result.metadata


class TestNormalizeAnswer:
    def test_strips_bold(self, metric: AnswerComparisonMetric) -> None:
        assert metric._normalize_answer("**bold**") == "bold"

    def test_strips_boxed(self, metric: AnswerComparisonMetric) -> None:
        assert metric._normalize_answer("$\\boxed{42}$") == "42"

    def test_strips_dollar(self, metric: AnswerComparisonMetric) -> None:
        assert metric._normalize_answer("$100") == "100"


class TestExtractLetter:
    def test_single_letter(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_letter("A") == "A"

    def test_letter_in_sentence(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_letter("The answer is B") == "B"

    def test_lowercase(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_letter("answer: c") == "C"

    def test_no_letter(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_letter("123") is None


class TestExtractNumber:
    def test_integer(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_number("42") == 42.0

    def test_decimal(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_number("3.14") == pytest.approx(3.14)

    def test_negative(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_number("-10") == -10.0

    def test_with_commas(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_number("1,000,000") == 1000000.0

    def test_no_number(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_number("no number here") is None

    def test_answer_prefix(self, metric: AnswerComparisonMetric) -> None:
        assert metric._extract_number("The answer is 7") == 7.0


class TestParseMultipleChoice:
    def test_basic(self, metric: AnswerComparisonMetric) -> None:
        result = metric._parse_multiple_choice("A, B, C")
        assert result == {"A", "B", "C"}

    def test_single(self, metric: AnswerComparisonMetric) -> None:
        result = metric._parse_multiple_choice("A")
        assert result == {"A"}
