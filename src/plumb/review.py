"""The questions only a person can answer, and the answers a project keeps.

ml-rules has rules no tool can judge, each with a question. A project's answers live in
ml-review.toml, beside plumb.toml, so they are versioned with the code:

    [test-set-used-once]
    asked = "How many models were tried, ..."   # the question as it was then
    answer = "Three, compared on validation data. The test data was scored once."
    by = "Sam"
    on = 2026-12-22
    rules = "0.1.0"          # the ml-rules version it was asked from
    model = "bbad143502ce"   # the model file it was about
    data = "7fbb33328c1d"    # the train and test files it was about

Answers are shown, never scored. An answer needs checking again when the question has been
reworded or the files it was about have changed.
"""

from __future__ import annotations

import hashlib
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

from plumb import rubric
from plumb.config import Settings

FILE = "ml-review.toml"
FIELDS = {"asked", "answer", "by", "on", "rules", "model", "data"}

# What an answer is about, and so what makes it out of date. A question not listed here is
# about both the model and the data.
PROJECT: tuple[str, ...] = ()
ABOUT: dict[str, tuple[str, ...]] = {
    "use-planned": PROJECT,
    "risks-assessed": PROJECT,
    "experts-consulted": PROJECT,
    "new-information-at-plateau": PROJECT,
    "popularity-is-not-quality": PROJECT,
    "heuristics-replaced-on-purpose": PROJECT,
    "data-origin-understood": ("data",),
    "test-set-representative": ("data",),
}


def load(root: Path) -> dict[str, dict[str, Any]]:
    """The project's answers by rule id, or a ValueError saying what is wrong with the file."""
    path = root / FILE
    if not path.exists():
        return {}
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{FILE}: {e}") from e
    for rule, entry in raw.items():
        fields = entry if isinstance(entry, dict) else {}
        unknown = sorted(set(fields) - FIELDS)
        not_text = [k for k, v in fields.items()
                    if not isinstance(v, (str, date) if k == "on" else str)]
        if fields is not entry:
            problem = f"must be a table, like [{rule}]"
        elif unknown:
            problem = f"has unknown setting(s) {unknown}"
        elif not_text:
            problem = f"needs quotes around {not_text}"
        else:
            continue
        raise ValueError(f"{FILE}: {rule!r} {problem}")
    return {rule: {k: str(v) for k, v in entry.items()} for rule, entry in raw.items()}


def fingerprints(settings: Settings) -> dict[str, str | None]:
    """What the model and the train and test files hold now; None for one that isn't there."""
    return {"model": _fingerprint(settings.model.path),
            "data": _fingerprint(settings.data.train, settings.data.test)}


def _fingerprint(*paths: Path | None) -> str | None:
    """A short hash of the files' contents, or None unless all of them are there."""
    whole = hashlib.sha256()
    for path in paths:
        if path is None or not path.is_file():
            return None
        with open(path, "rb") as fh:
            whole.update(hashlib.file_digest(fh, "sha256").digest())
    return whole.hexdigest()[:12]


def _check_again(rule: dict[str, Any], saved: dict[str, str],
                 now: dict[str, str | None]) -> str | None:
    """Why a saved answer may no longer hold, or None."""
    if saved.get("asked", rule["ask"]) != rule["ask"]:
        return "The question has been reworded since this was answered."
    about = [k for k in ABOUT.get(rule["id"], ("model", "data")) if now[k]]
    if missing := [k for k in about if not saved.get(k)]:
        return f"The answer doesn't say which {' or '.join(missing)} it was about."
    if changed := [k for k in about if saved[k] != now[k]]:
        return f"The {' and '.join(changed)} changed since this was answered."
    return None


def collect(settings: Settings) -> dict[str, Any]:
    """The report's ``review`` section: every question, its answer and whether that still holds."""
    now = fingerprints(settings)
    questions = []
    for rule in rubric.SPEC_RULES.values():
        if rule["judged_by"] != "person":
            continue
        saved = settings.answers.get(rule["id"], {})
        answered = bool(saved.get("answer", "").strip())
        why = _check_again(rule, saved, now) if answered else None
        questions.append({
            "id": rule["id"], "ask": rule["ask"], "says": rule["says"],
            "onlyFor": rule.get("only_for"),
            "about": "project" if ABOUT.get(rule["id"]) == PROJECT else "model",
            "state": "open" if not answered else "check-again" if why else "answered",
            "why": why,
        })
    # A question for one kind of model counts only once the project has answered it.
    counted = [q["state"] for q in questions if not q["onlyFor"] or q["state"] != "open"]
    return {
        "file": FILE, "fingerprints": now, "questions": questions, "answers": settings.answers,
        "total": len(counted),
        "answered": counted.count("answered"), "checkAgain": counted.count("check-again"),
        "unknown": sorted(set(settings.answers) - {q["id"] for q in questions}),
    }


def summary(review: dict[str, Any]) -> str:
    again = f", {review['checkAgain']} to check again" if review["checkAgain"] else ""
    return f"{review['answered']} of {review['total']} answered{again}"
