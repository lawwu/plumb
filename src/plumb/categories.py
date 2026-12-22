"""The default config: which audits make up each category, with weights.

Lighthouse's default-config.js, for ML. The four ML Test Score categories hold
one practice audit per test at weight 1, so a category's 0-100 gauge is the
section's points out of 7. "Rules of ML" and "Health" weight their audits by
how much a failure should hurt; weight 0 means shown but not scored.
"""

from __future__ import annotations

from plumb import rubric


def _mlts(section: str) -> list[dict]:
    return [{"id": rubric.mlts_id(section, n), "weight": 1} for n in range(1, 8)]


CATEGORIES = [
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
     "auditRefs": [
         {"id": "beats-baselines", "weight": 2, "rule": [1, 14]},
         {"id": "rule-2", "weight": 2, "rule": [2]},
         {"id": "rule-5", "weight": 1, "rule": [5]},
         {"id": "staleness-curve", "weight": 0, "rule": [8]},
         {"id": "rule-9", "weight": 2, "rule": [9]},
         {"id": "null-rate-shift", "weight": 1, "rule": [10]},
         {"id": "rule-11", "weight": 1, "rule": [11]},
         {"id": "feature-minimization", "weight": 2, "rule": [22]},
         {"id": "model-delta", "weight": 2, "rule": [24]},
         {"id": "rule-29", "weight": 1, "rule": [29]},
         {"id": "rule-32", "weight": 2, "rule": [32]},
         {"id": "temporal-split", "weight": 3, "rule": [33]},
         {"id": "feature-drift", "weight": 1, "rule": [37]},
     ]},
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
         {"id": "slice-quality", "weight": 1, "group": "model"},
         {"id": "fairness-gap", "weight": 1, "group": "model"},
         {"id": "feature-minimization", "weight": 1, "group": "model"},
         {"id": "training-reproducible", "weight": 1, "group": "model"},
         {"id": "finite-predictions", "weight": 2, "group": "model"},
         {"id": "model-delta", "weight": 2, "group": "model"},
         {"id": "staleness-curve", "weight": 0, "group": "model"},
         {"id": "prediction-latency", "weight": 0, "group": "model"},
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
