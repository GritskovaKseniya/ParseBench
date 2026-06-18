"""Shared helpers for rule-based metric computation across evaluators."""

from __future__ import annotations

from typing import Any

from parse_bench.schemas.evaluation import MetricValue


def compute_per_type_pass_rates(
    rule_results: list[dict[str, Any]],
    *,
    use_graduated_scores: bool = False,
) -> list[MetricValue]:
    """Group *rule_results* by type and emit a ``rule_{type}_pass_rate`` metric for each.

    Args:
        rule_results: List of per-rule result dicts, each containing at least
            ``type`` (str) and ``passed`` (bool). When *use_graduated_scores* is
            True, each dict may also carry a ``score`` float (defaults to 1/0
            from ``passed``).
        use_graduated_scores: When True, use the ``score`` field instead of a
            binary pass/fail to compute the per-type rate.

    Returns:
        A list of ``MetricValue`` items, one per rule type.
    """
    rule_types: dict[str, list[dict[str, Any]]] = {}
    for result in rule_results:
        rule_type = result.get("type", "unknown")
        if rule_type not in rule_types:
            rule_types[rule_type] = []
        rule_types[rule_type].append(result)

    metrics: list[MetricValue] = []
    for rule_type, type_results in rule_types.items():
        total = len(type_results)
        if use_graduated_scores:
            score_sum = sum(
                r.get("score", 1.0 if r.get("passed", False) else 0.0)
                for r in type_results
            )
            pass_rate = score_sum / total if total > 0 else 0.0
            metadata: dict[str, Any] = {
                "score_sum": score_sum,
                "total": total,
                "rule_type": rule_type,
            }
        else:
            passed = sum(1 for r in type_results if r.get("passed", False))
            pass_rate = passed / total if total > 0 else 0.0
            metadata = {
                "passed": passed,
                "total": total,
                "rule_type": rule_type,
            }

        metrics.append(
            MetricValue(
                metric_name=f"rule_{rule_type}_pass_rate",
                value=pass_rate,
                metadata=metadata,
            )
        )

    return metrics


def compute_weighted_composite(
    category_values: dict[str, float],
    weights: dict[str, float],
    metric_name: str,
) -> MetricValue | None:
    """Compute a weighted composite metric from per-category scores.

    Only categories present in both *category_values* and *weights* contribute.
    Returns ``None`` when no categories overlap.
    """
    weighted_sum = 0.0
    weight_sum = 0.0
    present_categories: dict[str, float] = {}

    for cat_name, weight in weights.items():
        if cat_name in category_values:
            weighted_sum += category_values[cat_name] * weight
            weight_sum += weight
            present_categories[cat_name] = category_values[cat_name]

    if weight_sum <= 0:
        return None

    return MetricValue(
        metric_name=metric_name,
        value=weighted_sum / weight_sum,
        metadata={
            "weights": {k: v for k, v in weights.items() if k in present_categories},
            "category_scores": present_categories,
            "weight_sum": weight_sum,
        },
    )
