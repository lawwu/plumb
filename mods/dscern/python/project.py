"""What the Context tab shows, as JSON: plumb's record of the project, and its data files.

    python project.py [PROJECT]

The record is read with `plumb context --json` (plumb 0.3 or later), never from plumb's files.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10 and earlier
    tomllib = None

FORMAT = 1  # of `plumb context --json`
GROUPS = {"first": "Fix first", "unchecked": "Not checked", "next": "Fix before release",
          "later": "Worth improving"}


def find_plumb() -> str | None:
    """The project's own plumb, else one on the PATH, else where `uv tool` and pipx put it.

    An app opened from the Dock has a shorter PATH than a terminal, so the last two differ.
    """
    places = [str(Path(sys.executable).parent), os.environ.get("PATH", os.defpath),
              str(Path.home() / ".local/bin")]
    return shutil.which("plumb", path=os.pathsep.join(places))


def read_record(root: Path) -> tuple[dict | None, str | None]:
    """plumb's record, or None and what to do about it."""
    plumb = find_plumb()
    if plumb is None:
        return None, "plumb isn't installed, so there is no project record to show."
    ran = subprocess.run([plumb, "context", str(root), "--json"], capture_output=True, text=True,
                         encoding="utf-8", check=False)
    if ran.returncode:
        if "invalid choice" in ran.stderr:
            return None, f"{plumb} is too old. The project record needs plumb 0.3 or later."
        return None, (ran.stderr.strip().splitlines() or ["plumb context failed."])[-1]
    record = json.loads(ran.stdout)
    if record["format"] != FORMAT:
        return None, "This plumb is newer than dscern. Update dscern to read its project record."
    return record, None


def read_files(root: Path) -> list[dict]:
    """The data files named in plumb.toml. A broken file is reported by plumb itself."""
    path = root / "plumb.toml"
    if tomllib is None or not path.exists():
        return []
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8")).get("data", {})
    except (OSError, ValueError):
        return []
    return [{"name": k, "path": data[k], "exists": (root / data[k]).is_file()}
            for k in ("train", "test", "serving") if data.get(k)]


def collect(root: Path) -> dict:
    record, problem = read_record(root)
    out = {"name": root.resolve().name, "hasConfig": (root / "plumb.toml").exists(),
           "files": read_files(root), "problem": problem, "record": None}
    if record:
        audit = record["audit"]
        out["record"] = {
            "audit": audit and {
                "on": audit["on"][:10], "label": audit["label"], "metric": audit["metric"],
                "value": audit["value"], "score": audit["ml_test_score"],
                "toDo": [{**a, "group": GROUPS.get(a["group"], a["group"])}
                         for a in audit["to_do"]],
            },
            "changed": record["changed_since_audit"],
            "decisions": [{k: d.get(k) for k in ("id", "decision", "why", "state", "reason")}
                          for d in record["decisions"]],
            "experiments": [{k: run[k] for k in ("tag", "metric", "verdict", "data_changed", "tries")}
                            for run in record["experiments"]],
            "checkAgain": [{"ask": q["ask"], "why": q["reason"]} for q in record["questions"]
                           if q["state"] == "check-again"],
        }
    return out


if __name__ == "__main__":
    print(json.dumps(collect(Path(sys.argv[1] if len(sys.argv) > 1 else "."))))
