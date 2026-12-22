"""ml-rules.json is a copy of another repo's data; these catch a bad or hand-edited copy."""

from __future__ import annotations

import hashlib
import json

from plumb import categories, rubric
from plumb.audits import REGISTRY


def test_the_copy_of_the_rules_was_not_edited_by_hand():
    spec = {k: v for k, v in rubric.SPEC.items() if k != "digest"}
    body = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert rubric.SPEC["digest"] == "sha256:" + hashlib.sha256(body.encode()).hexdigest()


def test_every_reference_to_a_published_rule_exists():
    known = {rubric.mlts_id(s, n) for s in rubric.SECTIONS for n in range(1, 8)}
    known |= {f"rule-{n}" for n in rubric.RULES}
    refs = {r for a in REGISTRY.values() for r in a.refs if r.startswith(("mlts-", "rule-"))}
    assert refs <= known


def _rule_refs():
    rules = next(c for c in categories.CATEGORIES if c["id"] == "rules")
    return {r["id"]: r for r in rules["auditRefs"]}


def test_each_check_tests_a_rule_it_names():
    for check, rule in categories.RULE_CHECKS.items():
        assert rubric.SPEC_RULES[rule]["judged_by"] != "person"
        assert _rule_refs()[check]["rule"], check


def test_checks_of_one_rule_share_its_weight():
    got: dict[str, float] = {}
    for check, ref in _rule_refs().items():
        rule = categories.RULE_CHECKS[check]
        got[rule] = got.get(rule, 0) + ref["weight"]
    want = {rule: rubric.SPEC_RULES[rule]["weight"] for rule in got}
    want["stale-models-caught"] = 0  # shown, not scored
    assert got == want


def test_only_the_google_rules_a_check_covers_are_claimed():
    # goal-agreed also cites 12, 13, 38 and 39, which plumb does not check.
    assert _rule_refs()["rule-2"]["rule"] == [2]
    assert _rule_refs()["beats-baselines"]["rule"] == [1, 14]
    assert categories.RULES_CHECKED == {1, 2, 5, 8, 9, 10, 11, 14, 22, 24, 29, 32, 33, 37}
