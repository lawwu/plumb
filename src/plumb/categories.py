"""The default config: which audits make up each category, with weights.

Lighthouse's default-config.js, for ML. The four ML Test Score categories hold
one practice audit per test at weight 1, so a category's 0-100 gauge is the
section's points out of 7. "Rules of ML" takes its weights from ml-rules.json and
"Health" sets its own, by how much a failure should hurt; weight 0 means shown but
not scored.
"""

from __future__ import annotations

from typing import Any

from plumb import rubric
from plumb.audits import REGISTRY

# Which of our rules each check tests. The rules, their weights and the published rules
# they come from are in ml-rules.json. Two checks of the same rule share its weight.
RULE_CHECKS = {
    "beats-baselines": "beats-simple-baselines",
    "rule-2": "goal-agreed",
    "rule-5": "pipeline-tested",
    "staleness-curve": "stale-models-caught",
    "rule-9": "quality-gate-before-export",
    "null-rate-shift": "data-checked",
    "rule-11": "features-earn-their-place",
    "feature-minimization": "features-earn-their-place",
    "model-delta": "compared-like-for-like",
    "rule-29": "serving-skew-measured",
    "rule-32": "feature-code-shared",
    "temporal-split": "time-ordered-test",
    "feature-drift": "serving-skew-measured",
}

# Shown at weight 0: how fast a model may age depends on the project.
SHOWN_ONLY = {"staleness-curve"}


def _rule_ref(check: str) -> dict[str, Any]:
    """A check's share of its rule's weight, and the Google rules it really covers.

    One of our rules can cite Google rules that plumb has no check for, so only the
    numbers the check names itself are shown.
    """
    rule = RULE_CHECKS[check]
    sharing = [c for c, r in RULE_CHECKS.items() if r == rule and c not in SHOWN_ONLY]
    weight = 0 if check in SHOWN_ONLY else rubric.SPEC_RULES[rule]["weight"] / len(sharing)
    named = REGISTRY[check].refs
    return {"id": check, "weight": weight,
            "rule": [n for n in rubric.rule_numbers(rule) if f"rule-{n}" in named]}


def _mlts(section: str) -> list[dict]:
    return [{"id": rubric.mlts_id(section, n), "weight": 1} for n in range(1, 8)]


CATEGORIES: list[dict[str, Any]] = [
    {"id": "mlts-data", "title": "Features & Data", "section": "data",
     "description": "ML Test Score, " + rubric.SECTIONS["data"] + ".",
     "auditRefs": _mlts("data")},
    {"id": "mlts-model", "title": "Model Development", "section": "model",
     "description": "ML Test Score, " + rubric.SECTIONS["model"] + ".",
     "auditRefs": _mlts("model")},
    {"id": "mlts-infra", "title": "ML Infrastructure", "section": "infra",
     "description": "ML Test Score, " + rubric.SECTIONS["infra"] + ".",
     "auditRefs": _mlts("infra")},
    {"id": "mlts-monitor", "title": "Monitoring", "section": "monitor",
     "description": "ML Test Score, " + rubric.SECTIONS["monitor"] + ".",
     "auditRefs": _mlts("monitor")},
    {"id": "rules", "title": "Rules of ML",
     "description": "The Rules of Machine Learning (Zinkevich) that can be checked from a "
                    "repo and its data.",
     "auditRefs": [_rule_ref(check) for check in RULE_CHECKS]},
    {"id": "health", "title": "Data & Model Health",
     "description": "What plumb measured on this project's data, model and code.",
     "auditRefs": [
         {"id": "train-test-overlap", "weight": 3, "group": "data"},
         {"id": "single-feature-leakage", "weight": 3, "group": "data"},
         {"id": "temporal-split", "weight": 2, "group": "data"},
         {"id": "schema-conformance", "weight": 1, "group": "data"},
         {"id": "feature-drift", "weight": 1, "group": "data"},
         {"id": "null-rate-shift", "weight": 1, "group": "data"},
         {"id": "pii-columns", "weight": 2, "group": "data"},
         {"id": "degenerate-features", "weight": 1, "group": "data"},
         {"id": "duplicate-rows", "weight": 1, "group": "data"},
         {"id": "model-loads", "weight": 2, "group": "model"},
         {"id": "beats-baselines", "weight": 2, "group": "model"},
         {"id": "alert-budget", "weight": 0, "group": "model"},
         {"id": "slice-quality", "weight": 1, "group": "model"},
         {"id": "fairness-gap", "weight": 1, "group": "model"},
         {"id": "feature-minimization", "weight": 1, "group": "model"},
         {"id": "training-reproducible", "weight": 1, "group": "model"},
         # Weight 0, as in ml-rules: shown, not scored.
         {"id": "related-features", "weight": 0, "group": "model"},
         {"id": "explanation-stability", "weight": 0, "group": "model"},
         {"id": "row-reasons", "weight": 0, "group": "model"},
         {"id": "finite-predictions", "weight": 2, "group": "model"},
         {"id": "model-delta", "weight": 2, "group": "model"},
         {"id": "staleness-curve", "weight": 0, "group": "model"},
         {"id": "bad-dates", "weight": 0, "group": "model"},
         {"id": "time-or-overfitting", "weight": 0, "group": "model"},
         {"id": "prediction-latency", "weight": 0, "group": "model"},
         # Shown, not scored: they are hints, and new ones shouldn't move anyone's score.
         {"id": "overfitting", "weight": 0, "group": "model"},
         {"id": "underfitting", "weight": 0, "group": "model"},
         {"id": "strong-baseline", "weight": 0, "group": "model"},
         {"id": "slower-than-baseline", "weight": 0, "group": "model"},
         {"id": "uneven-folds", "weight": 0, "group": "model"},
         {"id": "dominant-feature", "weight": 0, "group": "model"},
         {"id": "rare-classes", "weight": 0, "group": "model"},
         {"id": "search-edge", "weight": 0, "group": "model"},
         {"id": "search-gaps", "weight": 0, "group": "model"},
         {"id": "default-settings", "weight": 0, "group": "model"},
         {"id": "correlated-features", "weight": 0, "group": "model"},
         {"id": "coefficient-scale", "weight": 0, "group": "model"},
         {"id": "impurity-importance", "weight": 0, "group": "model"},
         {"id": "preprocessing-before-split", "weight": 3, "group": "code"},
         {"id": "data-in-git", "weight": 2, "group": "code"},
         {"id": "ds-lint", "weight": 1, "group": "code"},
         {"id": "pipeline-validates-data", "weight": 2, "group": "pipeline"},
         {"id": "pipeline-gates-deploy", "weight": 3, "group": "pipeline"},
         {"id": "pipeline-pinned-images", "weight": 1, "group": "pipeline"},
         {"id": "pipeline-caching", "weight": 0, "group": "pipeline"},
     ]},
]

GROUPS = {"data": "Data", "model": "Model", "code": "Code", "pipeline": "Pipeline"}

# Google's rule numbers that some check covers.
RULES_CHECKED: set[int] = {n for check in RULE_CHECKS for n in _rule_ref(check)["rule"]}
