"""Tests for parse_bench.evaluation.metrics.attribution.text_utils."""

from parse_bench.evaluation.metrics.attribution.text_utils import (
    extract_text_from_html,
    normalize_attribution_text,
    strip_leading_markdown_image,
    tokenize,
)


class TestExtractTextFromHtml:
    def test_plain_text(self) -> None:
        assert extract_text_from_html("hello world") == "hello world"

    def test_strip_tags(self) -> None:
        result = extract_text_from_html("<b>bold</b> and <i>italic</i>")
        assert "bold" in result
        assert "italic" in result
        assert "<b>" not in result

    def test_table_html(self) -> None:
        html = "<table><tr><td>A</td><td>B</td></tr></table>"
        result = extract_text_from_html(html)
        assert "A" in result
        assert "B" in result

    def test_ignore_thead(self) -> None:
        html = "<table><thead><tr><th>Header</th></tr></thead><tbody><tr><td>Data</td></tr></tbody></table>"
        result = extract_text_from_html(html, ignore_thead=True)
        assert "Header" not in result
        assert "Data" in result

    def test_ignore_thead_false(self) -> None:
        html = "<table><thead><tr><th>Header</th></tr></thead><tbody><tr><td>Data</td></tr></tbody></table>"
        result = extract_text_from_html(html, ignore_thead=False)
        assert "Header" in result
        assert "Data" in result


class TestStripLeadingMarkdownImage:
    def test_image_with_following_text(self) -> None:
        text = "![icon](img.png) Administrator of Shareholders'"
        result = strip_leading_markdown_image(text)
        assert result == "Administrator of Shareholders'"

    def test_image_only(self) -> None:
        text = "![alt](img.png)"
        result = strip_leading_markdown_image(text)
        assert result == text

    def test_no_image(self) -> None:
        text = "Just some text"
        result = strip_leading_markdown_image(text)
        assert result == text

    def test_leading_whitespace(self) -> None:
        text = "   ![icon](img.png) Some text"
        result = strip_leading_markdown_image(text)
        assert result == "Some text"


class TestNormalizeAttributionText:
    def test_empty_string(self) -> None:
        assert normalize_attribution_text("") == ""

    def test_none(self) -> None:
        assert normalize_attribution_text(None) == ""

    def test_lowercase(self) -> None:
        result = normalize_attribution_text("HELLO World")
        assert result == "hello world"

    def test_whitespace_normalization(self) -> None:
        result = normalize_attribution_text("hello   world\n\tfoo")
        assert result == "hello world foo"

    def test_ligature_expansion(self) -> None:
        result = normalize_attribution_text("\ufb01nance")
        assert "finance" in result

    def test_fancy_quotes(self) -> None:
        result = normalize_attribution_text("\u201chello\u201d")
        assert '"hello"' in result

    def test_dashes(self) -> None:
        result = normalize_attribution_text("en\u2013dash em\u2014dash")
        assert "en-dash" in result
        assert "em-dash" in result

    def test_bold_markdown_stripped(self) -> None:
        result = normalize_attribution_text("**bold text**")
        assert "bold text" in result
        assert "**" not in result

    def test_heading_stripped(self) -> None:
        result = normalize_attribution_text("## Section Title")
        assert "section title" in result
        assert "#" not in result

    def test_display_math_stripped(self) -> None:
        result = normalize_attribution_text("before $$x^2 + y^2$$ after")
        assert "before" in result
        assert "after" in result

    def test_inline_currency_preserved(self) -> None:
        result = normalize_attribution_text("cost is $100")
        assert "100" in result

    def test_strip_image_markup(self) -> None:
        result = normalize_attribution_text("![alt text](image.png)", strip_image_markup=True)
        assert "alt text" in result

    def test_html_link_stripped(self) -> None:
        result = normalize_attribution_text("[click here](http://example.com)")
        assert "click here" in result
        assert "http" not in result

    def test_diacritics_stripped(self) -> None:
        result = normalize_attribution_text("bâtiment évacué")
        assert "batiment" in result
        assert "evacue" in result

    def test_german_sharp_s(self) -> None:
        result = normalize_attribution_text("Straße")
        assert "strasse" in result


class TestTokenize:
    def test_basic(self) -> None:
        assert tokenize("hello world") == ["hello", "world"]

    def test_with_punctuation(self) -> None:
        assert tokenize("hello, world!") == ["hello", "world"]

    def test_numbers(self) -> None:
        assert tokenize("item 42 costs 3") == ["item", "42", "costs", "3"]

    def test_empty(self) -> None:
        assert tokenize("") == []

    def test_only_punctuation(self) -> None:
        assert tokenize("!@#$%") == []
