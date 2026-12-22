"""Gatherers collect artifacts; audits only ever read artifacts.

This is Lighthouse's split: a gatherer knows how to look at the target (walk a
repo, parse code, run ruff, load data, score a model), and an audit is a small
function of the artifacts it declares. A gatherer that raises produces a
GatherError artifact, and every audit that needs it reports an error rather
than a score; a gatherer with nothing to look at (no data configured) returns
None, and its audits report "not applicable".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from plumb.config import Settings


@dataclass
class GatherError:
    gatherer: str
    message: str


class Gatherer:
    name: str = ""

    def gather(self, settings: Settings, artifacts: dict[str, Any]) -> Any:
        raise NotImplementedError
