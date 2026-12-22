"""CI assertions, after Lighthouse CI's ``assert`` block.

    [budget.min]
    ml_test_score = 1.0       # the paper's score (min across sections)
    health = 0.8              # any category id, as a 0-1 score
    mlts-monitor = 0.5

    [budget.audits]
    train-test-overlap = "error"   # must pass (score 1); "warn" reports only
    feature-minimization = "warn"
"""

from __future__ import annotations

from typing import Any

from plumb.config import Budget


def evaluate(budget: Budget, lhr: dict[str, Any]) -> dict[str, Any]:
    results = []
    for key, minimum in budget.min.items():
        if key == "ml_test_score":
            actual = lhr["mlTestScore"]["score"]
        elif key in lhr["categories"]:
            actual = lhr["categories"][key]["score"]
        else:
            results.append({"assertion": f"min.{key}", "level": "error", "passed": False,
                            "message": f"unknown category {key!r}"})
            continue
        ok = actual is not None and actual >= minimum
        results.append({"assertion": f"min.{key}", "level": "error", "passed": ok,
                        "expected": f">= {minimum}", "actual": actual})
    for audit_id, level in budget.audits.items():
        if level == "off":
            continue
        a = lhr["audits"].get(audit_id)
        if a is None:
            results.append({"assertion": f"audits.{audit_id}", "level": "error", "passed": False,
                            "message": "unknown audit"})
            continue
        mode, score = a["scoreDisplayMode"], a["score"]
        ok = mode == "notApplicable" or (score is not None and score >= 1.0)
        results.append({"assertion": f"audits.{audit_id}", "level": level, "passed": ok,
                        "expected": "pass", "actual": a["displayValue"] or mode})
    failed = [r for r in results if not r["passed"] and r["level"] == "error"]
    return {"assertions": results, "passed": not failed, "failed": len(failed),
            "warned": sum(1 for r in results if not r["passed"] and r["level"] == "warn")}
