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


def test_each_scored_rule_has_a_check_that_names_it():
    for rule, check in categories.RULE_CHECKS.items():
        assert rubric.SPEC_RULES[rule]["judged_by"] != "person"
        for n in rubric.rule_numbers(rule):
            assert f"rule-{n}" in REGISTRY[check].refs


def test_rule_weights_come_from_the_rules():
    rules = next(c for c in categories.CATEGORIES if c["id"] == "rules")
    got = {r["id"]: (r["weight"], r["rule"]) for r in rules["auditRefs"]}
    assert got["temporal-split"] == (rubric.SPEC_RULES["time-ordered-test"]["weight"], [33])
    assert got["beats-baselines"][1] == [1, 14]
