"""`plumb context`: one page to catch up on a project, for a person or a coding agent.

What needs attention comes first: decisions to check again, then problems the last audit found.
Everything here is read from files, so it takes a moment and needs no model or data loaded.
"""

from __future__ import annotations

from typing import Any

from plumb import record, review
from plumb.config import Settings

RUNS = 3  # research runs listed in full
AUDITS = 6  # rows of history


def gather(settings: Settings) -> dict[str, Any]:
    """Everything the page says, as data: `plumb context --json`.

    ``format`` goes up when a field is renamed or removed, so that other tools can rely on it.
    """
    root = settings.root
    now, asked = record.current(settings), review.collect(settings)
    audit = record.latest(root, now)
    here = review.fingerprints(settings)
    return {
        "format": 1, "project": root.name, "recording": record.folder(root).is_dir(),
        "model": now["model"], "data": now["data"],
        "unreadable": [k for k in record.FILES if not here[k]],
        "audit": audit,
        "changed_since_audit": [k for k in record.FILES if audit and audit[k] != now[k]],
        "decisions": record.review_decisions(settings),
        "experiments": [{**run, "data_changed": bool(run["data"] and now["data"]
                                                     and run["data"] != now["data"])}
                        for run in record.experiments(root)],
        "questions": [{"id": q["id"], "ask": q["ask"], "state": q["state"], "reason": q["why"],
                       "answer": settings.answers.get(q["id"], {}).get("answer")}
                      for q in asked["questions"]],
        "unanswered": asked["total"] - asked["answered"] - asked["checkAgain"],
        "audits": record.audits(root),
    }


def render(view: dict[str, Any]) -> str:
    audit, todo = view["audit"], view["decisions"]
    lines = [f"# {view['project']}", "", *_standing(view)]
    sections = [
        ("Check these decisions again",
         [_decision(d) + f"\n  **Check again:** {d['reason']}" for d in todo
          if d["state"] == "recheck"]
         + [_decision(d) + f"\n  **Not checked yet:** {d['reason']}" for d in todo
            if d["state"] == "unaudited"]),
        ("Problems the last audit found",
         [f"- {a['title']}" + (f": {a['found']}" if a["found"] else "")
          for a in (audit["to_do"] if audit else []) if a["group"] != "later"]),
        ("Decisions that still hold",
         [_decision(d) + (f"\n  {d['reason']}" if d["reason"] else "") for d in todo
          if d["state"] == "holds"]),
        ("Experiments tried", _experiments(view["experiments"])),
        ("What people have answered", _answers(view)),
        ("Audit history", _history(view["audits"])),
    ]
    for title, body in sections:
        if body:
            lines += ["", f"## {title}", "", *body]
    if not view["recording"]:
        lines += ["", "Nothing is recorded yet. `plumb decide` saves a decision and "
                      "`plumb audit --record` saves an audit."]
    return "\n".join(lines) + "\n"


def _standing(view: dict[str, Any]) -> list[str]:
    audit = view["audit"]
    if audit is None:
        return ["No audit yet. Run `plumb audit`."]
    parts = [f"**Model:** {audit['model_type'] or 'not audited'}"]
    if audit["features"]:
        parts.append(f"{audit['features']} columns")
    if audit["rows"]:
        parts.append(" · ".join(f"{n:,} {name} rows" for name, n in audit["rows"].items() if n))
    out = [", ".join(parts)]
    if audit["label"]:
        out.append(f"**Predicts:** `{audit['label']}`")
    score = f"ML Test Score {audit['ml_test_score']:g}"
    if audit["value"] is not None:
        score = f"{audit['metric']} {audit['value']:.4g} on test · {score}"
    out.append(f"**Last audit:** {score} ({audit['on'][:10]})")
    if old := view["changed_since_audit"]:
        out.append(f"**Out of date:** the {' and '.join(old)} changed since that audit. "
                   "Run `plumb audit`.")
    if missing := view["unreadable"]:
        out.append(f"*The {' and '.join(missing)} can't be read here, so this can't tell whether "
                   "anything changed since the last saved audit.*")
    return [line for each in out for line in (each, "")][:-1]


def _decision(d: dict[str, Any]) -> str:
    who = ", ".join(x for x in (d.get("by"), d.get("on")) if x)
    text = f"- **{d['decision']}** {d['why']} ({who + '; ' if who else ''}`{d['id']}`)"
    if d.get("checked_on"):
        by = f" by {d['checked_by']}" if d.get("checked_by") else ""
        text += f"\n  Confirmed{by} on {d['checked_on']}." + (f" {d['note']}" if d.get("note")
                                                              else "")
    if d.get("replaces"):
        text += f"\n  Replaces `{d['replaces']}`."
    return text


def _experiments(runs: list[dict[str, Any]]) -> list[str]:
    out = []
    for run in runs[:RUNS]:
        tried = [r for r in run["tries"] if r["n"] != "0"]
        out.append(f"- **{run['tag']}** ({run['on'][:10]}), by {run['metric']}: {len(tried)} tried, "
                   f"{sum(r['status'] == 'keep' for r in tried)} kept. "
                   + (run["verdict"] or "Not finished, so not scored on the test set."))
        if run["data_changed"]:
            out.append("  **The data changed since,** so these results may not hold.")
        out += [f"  - {r['status']}: {r['description']}" + (f" ({r['gain']})" if r["gain"] else "")
                for r in tried]
    if len(runs) > RUNS:
        out.append(f"- {len(runs) - RUNS} older runs are in {record.DIR}/experiments.")
    return out


def _answers(view: dict[str, Any]) -> list[str]:
    out = []
    for q in view["questions"]:
        if q["state"] != "open":
            answer = " ".join(q["answer"].split())
            out.append(f"- {q['ask']} {answer}" + (f" **Check again:** {q['reason']}" if q["reason"]
                                                   else ""))
    left = view["unanswered"]
    return out + ([f"- {left} questions in {review.FILE} have no answer yet."] if out and left
                  else [])


def _history(saved: list[dict[str, Any]]) -> list[str]:
    if not saved:
        return []
    rows: list[str] = []
    was: set[str] = set()
    for a in saved:
        fails = {k for k, c in a["checks"].items() if c["result"] == "fails"}
        change = ""
        if rows:
            change = "; ".join(f"{word}: {', '.join(sorted(ids))}" for word, ids in
                               (("new", fails - was), ("gone", was - fails)) if ids)
        score = "–" if a["value"] is None else f"{a['metric']} {a['value']:.4g}"
        rows.append(f"| {a['on'][:10]} | {a['model'] or '–'} | {a['data'] or '–'} | {score} "
                    f"| {a['ml_test_score']:g} | {len(fails)} | {change or '–'} |")
        was = fails
    return ["| Date | Model | Data | Score | ML Test Score | Failing checks | Change in failures |",
            "| --- | --- | --- | --- | --- | --- | --- |", *reversed(rows[-AUDITS:])]
