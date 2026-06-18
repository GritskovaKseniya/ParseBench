"""Shared formatting helpers for evaluation report generators."""

from __future__ import annotations

# Canonical metric display names shared across report formats (HTML, Markdown).
# For the full metric metadata catalogue (tooltips, etc.), see
# ``parse_bench.analysis.metric_definitions``.
METRIC_DISPLAY_NAMES: dict[str, str] = {
    "teds": "TEDS (All)",
    "teds_predicted": "TEDS (Among Predicted Tables)",
    "teds_struct": "TEDS-Struct (All)",
    "teds_struct_predicted": "TEDS-Struct (Among Predicted Tables)",
    "teds_struct_bool": "TEDS-Struct+BoolContent (All)",
    "teds_struct_bool_predicted": "TEDS-Struct+BoolContent (Among Predicted Tables)",
    "grits_con": "GriTS Con (All)",
    "grits_con_predicted": "GriTS Con (Among Predicted Tables)",
    "ref_grits_con": "Ref GriTS Con (All)",
    "ref_grits_con_predicted": "Ref GriTS Con (Among Predicted Tables)",
    "rule_pass_rate": "Rule Pass Rate",
    "text_similarity": "Text Similarity",
    "accuracy": "Accuracy",
    "qa_answer_match": "QA Match",
    "layout_reading_order_pass_rate": "Layout Reading Order Pass Rate",
}


def metric_display_name(base_name: str) -> str:
    """Return a human-readable display name for *base_name*.

    Falls back to a title-cased version with underscores replaced by spaces.
    """
    return METRIC_DISPLAY_NAMES.get(
        base_name,
        base_name.replace("_", " ").replace("field accuracy ", "").title(),
    )


def stat_format_strings(unit: str) -> tuple[str, str]:
    """Return ``(value_fmt, total_fmt)`` based on the stat *unit*.

    Currency stats (unit contains ``$``) use more decimal places.
    """
    is_currency = "$" in unit
    value_fmt = ".6f" if is_currency else ".1f"
    total_fmt = ".4f" if is_currency else ".0f"
    return value_fmt, total_fmt
