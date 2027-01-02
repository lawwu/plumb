"""The project's record: what was decided, tried and found, kept in git beside the code.

    ml-record/
      decisions/2026-12-24-drop-region.toml   one per decision; written by `plumb decide`
      audits/20261224T062145Z.json            one per audit that found something new
      experiments/dec24.json                  one per `plumb research` run, discarded tries included

One file per entry, so two people adding to the record don't conflict in git. The folder's
existence turns the record on: `plumb decide` and `plumb audit --record` create it.

A decision keeps fingerprints of the model and data it was about. When those change it has to be
checked again, unless it names the check it rests on (``--check``) and an audit of the new model
and data gives that check the same result. "The same" means it still passes or still fails.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from plumb import actions, review
from plumb.config import Settings

DIR = "ml-record"
FILES = ("model", "data")
FIELDS = {"decision", "why", "by", "on", "about", "model", "data", "check", "result", "found",
          "replaces", "checked_by", "checked_on", "note"}
Entry = dict[str, Any]


def folder(root: Path) -> Path:
    return root / DIR


# ------------------------------------------------------------------ audits


def _result(audit: Entry) -> str | None:
    """Whether a check passed or failed, or None if it did neither."""
    if audit["score"] is None or audit["scoreDisplayMode"] not in ("binary", "numeric"):
        return None
    return "passes" if audit["score"] >= actions.PASS else "fails"


def summarize(lhr: Entry) -> Entry:
    """The part of a report worth keeping."""
    env, prints = lhr["environment"], lhr["review"]["fingerprints"]
    return {
        "on": lhr["fetchTime"], "plumb": lhr["plumbVersion"], "rules": lhr["rules"]["version"],
        "model": prints["model"], "data": prints["data"],
        "model_type": env.get("model"), "label": env.get("label"), "rows": env.get("rows"),
        "features": env.get("features"),
        "metric": env.get("metric"), "value": env.get("metric_value"),
        "ml_test_score": lhr["mlTestScore"]["score"],
        "checks": {a["id"]: {"title": a["title"], "result": _result(a), "found": a["displayValue"]}
                   for a in lhr["audits"].values() if a["kind"] == "check"},
        "to_do": [{k: a[k] for k in ("group", "title", "found")} for a in lhr["actions"]],
    }


def _news(audit: Entry) -> Entry:
    """What makes an audit worth another file: not timings, which differ every time."""
    return {**{k: v for k, v in audit.items() if k not in ("on", "commit", "checks", "to_do")},
            "checks": {k: c["result"] for k, c in audit["checks"].items()}}


def audits(root: Path) -> list[Entry]:
    """Saved audits, oldest first."""
    return sorted(_read_json(folder(root) / "audits"), key=lambda a: a["on"])


def save_audit(root: Path, lhr: Entry) -> Path | None:
    """Add an audit to the record, or return None if the last one says the same."""
    new, saved = summarize(lhr), audits(root)
    if saved and _news(saved[-1]) == _news(json.loads(json.dumps(new))):
        return None
    new["commit"] = _commit(root)
    when = datetime.fromisoformat(new["on"]).astimezone(UTC)
    path = first = folder(root) / "audits" / f"{when:%Y%m%dT%H%M%SZ}.json"
    n = 1
    while path.exists():  # two audits in one second; "_" sorts after "."
        path = first.with_stem(f"{first.stem}_{(n := n + 1)}")
    _write(path, json.dumps(new, indent=1, ensure_ascii=False) + "\n")
    return path


def latest(root: Path, now: Entry) -> Entry | None:
    """The newest audit of the current files, else the newest one: saved, or in .plumb."""
    found = audits(root)
    try:
        found.append(summarize(json.loads((root / ".plumb" / "report.json").read_text("utf-8"))))
    except (OSError, ValueError, KeyError, TypeError):
        pass  # no report yet, or one from a version of plumb that wrote it differently
    found.sort(key=lambda a: a["on"])
    return next((a for a in reversed(found) if _covers(a, now)), found[-1] if found else None)


def _covers(audit: Entry | None, now: Entry) -> bool:
    return audit is not None and all(audit[k] == now[k] for k in FILES)


# --------------------------------------------------------------- decisions


def decisions(root: Path) -> dict[str, Entry]:
    """Every decision by id (its file name), or a ValueError saying which file is wrong."""
    out = {}
    for path in sorted((folder(root) / "decisions").glob("*.toml")):
        where = f"{DIR}/decisions/{path.name}"
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from e
        if unknown := sorted(set(raw) - FIELDS):
            raise ValueError(f"{where} has unknown setting(s) {unknown}")
        if missing := [k for k in ("decision", "why") if not str(raw.get(k, "")).strip()]:
            raise ValueError(f"{where} needs {' and '.join(missing)}")
        raw.setdefault("about", list(FILES))
        if not isinstance(raw["about"], list) or set(raw["about"]) - set(FILES):
            raise ValueError(f'{where}: about must be a list of "model" and "data"')
        if raw.get("check") and raw.get("result") not in ("passes", "fails"):
            raise ValueError(f'{where}: a decision with a check needs result = "passes" or "fails"')
        out[path.stem] = {k: v if k == "about" else str(v) for k, v in raw.items()}
    return out


def find(root: Path, name: str) -> str:
    """The id that ``name`` is, or is the only one to contain."""
    ids = list(decisions(root))
    found = [i for i in ids if i == name] or [i for i in ids if name in i]
    if len(found) != 1:
        raise ValueError(f"{len(found) or 'no'} decisions match {name!r}"
                         + (f": {', '.join(found)}" if found else ""))
    return found[0]


def decide(settings: Settings, text: str, why: str, *, check: str | None = None,
           about: str | None = None, by: str | None = None, replaces: str | None = None) -> Path:
    """Save a new decision, tied to the model and data there are. Before there are any, it is
    about the project, and nothing makes it out of date."""
    root, now = settings.root, current(settings)
    text, why = _line(text), _line(why)
    if not text or not why:
        raise ValueError("a decision needs a sentence, and --why")
    if about not in (None, "project", *FILES):
        raise ValueError(f"about must be model, data or project, got {about!r}")
    kinds = ([k for k in FILES if now[k]] if about is None else
             [] if about == "project" else [about])
    if about in FILES and not now[about]:
        raise ValueError(f"plumb.toml names no {about} that is here to tie the decision to")
    if check and not kinds:
        raise ValueError("--check compares results for a model or data, and this decision "
                         "isn't tied to either")
    entry: Entry = {"decision": text, "why": why, "by": by or _user(root),
                    "on": date.today().isoformat(), "about": kinds}
    if replaces:
        entry["replaces"] = find(root, replaces)
    entry |= _pins(settings, now, kinds, check)
    slug = "-".join(re.findall(r"\w+", text.lower())[:6])[:60]
    path = folder(root) / "decisions" / f"{entry['on']}-{slug}.toml"
    if path.exists():
        raise ValueError(f"{DIR}/decisions/{path.name} already exists")
    _write(path, _toml(entry))
    return path


def confirm(settings: Settings, name: str, note: str | None = None, by: str | None = None) -> Path:
    """Say that a decision still holds for the current model and data."""
    root = settings.root
    which = find(root, name)
    entry = decisions(root)[which]
    entry |= _pins(settings, current(settings), entry["about"], entry.get("check"))
    entry |= {"checked_by": by or _user(root), "checked_on": date.today().isoformat()}
    entry.pop("note", None)  # it was about the check before this one
    if note and _line(note):
        entry["note"] = _line(note)
    path = folder(root) / "decisions" / f"{which}.toml"
    _write(path, _toml(entry))
    return path


def _pins(settings: Settings, now: Entry, about: list[str], check: str | None) -> Entry:
    """What a decision made now is tied to."""
    pins: Entry = {k: now[k] for k in about if now[k]}
    if check:
        audit = latest(settings.root, now)
        if audit is None or not _covers(audit, now):
            raise ValueError("there is no audit of the current model and data to take that "
                             "check's result from. Run `plumb audit` first")
        if check not in audit["checks"]:
            raise ValueError(f"no check is called {check!r}. The checks are: "
                             + ", ".join(k for k, c in audit["checks"].items() if c["result"]))
        result = audit["checks"][check]
        if not result["result"]:
            raise ValueError(f"{check} didn't pass or fail in the last audit, so nothing can "
                             "be compared with it later")
        pins |= {"check": check, "result": result["result"], "found": result["found"]}
    return pins


def _state(entry: Entry, now: Entry, audit: Entry | None) -> tuple[str, str]:
    """(holds | recheck | unaudited, why) for one decision."""
    if not entry["about"]:
        return "holds", ""
    known = [k for k in entry["about"] if now[k]]
    unpinned = [k for k in known if not entry.get(k)]
    changed = [k for k in known if entry.get(k) and entry[k] != now[k]]
    if not unpinned and not changed:
        return "holds", ""
    why = (f"The {' and '.join(changed)} changed since." if changed else
           f"It doesn't say which {' or '.join(unpinned)} it was about.")
    if not (check := entry.get("check")):
        return "recheck", why
    if audit is None or not _covers(audit, now):
        return "unaudited", f"{why} Run `plumb audit` to check {check} again."
    after = audit["checks"].get(check, {"result": None, "found": ""})
    found = f": {after['found']}" if after["found"] else ""
    if after["result"] == entry["result"]:
        return "holds", f"{why} {check} still {after['result']}{found}"
    was = f"{check} {'passed' if entry['result'] == 'passes' else 'failed'}"
    was += f" ({entry['found']})" if entry.get("found") else ""
    return "recheck", f"{why} {was}. Now it {after['result'] or 'has no result'}{found}"


def review_decisions(settings: Settings) -> list[Entry]:
    """Each decision that hasn't been replaced, newest first, with its state and why."""
    now = current(settings)
    audit, every = latest(settings.root, now), decisions(settings.root)
    replaced = {d.get("replaces") for d in every.values()}
    out = []
    for name, entry in every.items():
        if name not in replaced:
            state, reason = _state(entry, now, audit)
            out.append({**entry, "id": name, "state": state, "reason": reason})
    return sorted(out, key=lambda d: d.get("on", ""), reverse=True)


def current(settings: Settings) -> Entry:
    """Fingerprints of the model and data. For a file that isn't on this machine, the last
    saved audit's, since data and models are often left out of git."""
    now, saved = review.fingerprints(settings), audits(settings.root)
    return {k: now[k] or (saved[-1][k] if saved else None) for k in FILES}


# ------------------------------------------------------------- experiments


def experiment_file(root: Path, tag: str) -> Path:
    return folder(root) / "experiments" / f"{tag}.json"


def save_experiments(root: Path, tag: str, run: Entry) -> None:
    _write(experiment_file(root, tag), json.dumps(run, indent=1, ensure_ascii=False) + "\n")


def experiments(root: Path) -> list[Entry]:
    """Research runs, newest first."""
    return sorted(_read_json(folder(root) / "experiments"), key=lambda r: r["on"], reverse=True)


# ------------------------------------------------------------------- files


def _read_json(where: Path) -> list[Entry]:
    out = []
    for path in sorted(where.rglob("*.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{path.relative_to(where.parents[1])}: {e}") from e
        if not isinstance(entry, dict) or "on" not in entry:
            raise ValueError(f"{path.relative_to(where.parents[1])} isn't a plumb record")
        out.append(entry)
    return out


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _line(text: str) -> str:
    """One line, without control characters, which TOML doesn't allow."""
    return re.sub(r"[\x00-\x1f\x7f\s]+", " ", text).strip()


def _toml(entry: Entry) -> str:
    # A JSON string is also a TOML one, once control characters are gone.
    return "".join(f"{k} = {json.dumps(v if isinstance(v, list) else _line(v), ensure_ascii=False)}\n"
                   for k, v in entry.items() if v is not None)


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              check=False).stdout.strip()
    except FileNotFoundError:  # git isn't installed
        return ""


def _user(root: Path) -> str | None:
    return _git(root, "config", "user.name") or None


def _commit(root: Path) -> str | None:
    """The commit an audit ran on, marked if tracked files had changed."""
    commit = _git(root, "rev-parse", "--short", "HEAD")
    changed = _git(root, "status", "--porcelain", "--untracked-files=no")
    return f"{commit}, with changes" if commit and changed else commit or None
