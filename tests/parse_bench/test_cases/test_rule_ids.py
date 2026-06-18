"""Tests for parse_bench.test_cases.rule_ids."""

from parse_bench.test_cases.rule_ids import canonical_rule_signature, compute_rule_id


class TestCanonicalRuleSignature:
    def test_basic(self) -> None:
        rule = {"type": "check", "value": 42}
        sig = canonical_rule_signature(rule)
        assert '"type":"check"' in sig
        assert '"value":42' in sig

    def test_strips_id(self) -> None:
        rule = {"id": "abc123", "type": "check", "value": 42}
        sig = canonical_rule_signature(rule)
        assert "id" not in sig
        assert '"type":"check"' in sig

    def test_sorted_keys(self) -> None:
        rule1 = {"b": 2, "a": 1}
        rule2 = {"a": 1, "b": 2}
        assert canonical_rule_signature(rule1) == canonical_rule_signature(rule2)

    def test_no_spaces(self) -> None:
        rule = {"key": "value"}
        sig = canonical_rule_signature(rule)
        assert " " not in sig

    def test_original_not_modified(self) -> None:
        rule = {"id": "keep", "data": "test"}
        canonical_rule_signature(rule)
        assert "id" in rule
        assert rule["id"] == "keep"


class TestComputeRuleId:
    def test_deterministic(self) -> None:
        rule = {"type": "check", "value": 42, "page": 1}
        id1 = compute_rule_id(rule, 8)
        id2 = compute_rule_id(rule, 8)
        assert id1 == id2

    def test_hash_length(self) -> None:
        rule = {"type": "check"}
        assert len(compute_rule_id(rule, 8)) == 8
        assert len(compute_rule_id(rule, 16)) == 16

    def test_page_prefix(self) -> None:
        rule_with_page = {"type": "check", "page": 3}
        rule_without_page = {"type": "check"}
        id_with = compute_rule_id(rule_with_page, 16)
        id_without = compute_rule_id(rule_without_page, 16)
        assert id_with != id_without

    def test_different_rules_different_ids(self) -> None:
        rule1 = {"type": "check", "value": 1}
        rule2 = {"type": "check", "value": 2}
        assert compute_rule_id(rule1, 16) != compute_rule_id(rule2, 16)

    def test_id_field_ignored(self) -> None:
        rule1 = {"id": "old_id", "type": "check", "value": 1}
        rule2 = {"type": "check", "value": 1}
        assert compute_rule_id(rule1, 16) == compute_rule_id(rule2, 16)
