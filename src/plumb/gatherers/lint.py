"""Run ruff over the project, adding its data-science rule sets.

Reuses ruff rather than re-implementing lint: pandas-vet (PD) and NumPy (NPY)
catch the data-science-specific smells (inplace=True, legacy np.random calls,
.values over .to_numpy()), on top of whatever the project already selects.
Ruff reads notebooks natively.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from dataclasses import dataclass

from plumb.gatherers.base import Gatherer

EXTRA_RULES = "PD,NPY,F,B"


@dataclass
class Lint:
    findings: list[dict]
    by_code: dict[str, int]
    ds_findings: int  # PD + NPY only
    command: str


def _ruff_bin() -> str:
    try:
        from ruff.__main__ import find_ruff_bin

        return find_ruff_bin()
    except Exception:
        return "ruff"


class LintGatherer(Gatherer):
    name = "lint"

    def gather(self, settings, artifacts) -> Lint:
        cmd = [
            _ruff_bin(), "check", str(settings.root), "--output-format", "json",
            "--exit-zero", "--no-cache", "--extend-select", EXTRA_RULES,
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        findings = json.loads(out or "[]")
        for f in findings:
            f["filename"] = str(f.get("filename", "")).removeprefix(str(settings.root) + "/")
        codes = Counter(f.get("code") or "syntax" for f in findings)
        ds = sum(n for c, n in codes.items() if c.startswith(("PD", "NPY")))
        return Lint(
            findings=findings,
            by_code=dict(codes.most_common()),
            ds_findings=ds,
            command=f"ruff check --extend-select {EXTRA_RULES}",
        )
