"""Repo and Git gatherers: files, CI config, docs, lockfiles, what git tracks."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from plumb import record, review
from plumb.gatherers.base import Gatherer

SKIP_DIRS = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", ".nox", "build", "dist", ".ipynb_checkpoints",
    "site-packages", ".plumb",
    record.DIR,  # like the answers below: a decision about rollback is not a rollback plan
}
TEXT_EXT = {".md", ".rst", ".txt", ".yml", ".yaml", ".toml", ".json", ".cfg", ".ini"}
DATA_EXT = {
    ".csv", ".tsv", ".parquet", ".feather", ".arrow", ".pkl", ".pickle", ".joblib",
    ".h5", ".hdf5", ".npy", ".npz", ".xlsx", ".xls", ".avro", ".orc", ".jsonl", ".pt",
    ".pth", ".onnx", ".safetensors",
}
CI_GLOBS = [
    ".github/workflows/*.yml", ".github/workflows/*.yaml", ".gitlab-ci.yml",
    ".circleci/config.yml", "azure-pipelines.yml", "Jenkinsfile", "bitbucket-pipelines.yml",
    ".buildkite/*.yml",
]
LOCKFILES = [
    "uv.lock", "poetry.lock", "Pipfile.lock", "pdm.lock", "conda-lock.yml",
    "requirements.lock", "pixi.lock",
]
DEP_BOTS = [
    ".github/dependabot.yml", ".github/dependabot.yaml", "renovate.json", "renovate.json5",
    ".renovaterc", ".renovaterc.json", ".github/renovate.json",
]
CODEOWNERS = ["CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS"]
MAX_TEXT = 200_000


@dataclass
class Repo:
    root: Path
    files: list[str]
    py_files: list[str]
    notebooks: list[str]
    test_files: set[str]
    ci: dict[str, str]
    texts: dict[str, str]
    lockfiles: list[str]
    dep_bots: list[str]
    codeowners: list[str]
    ci_runs: dict[str, bool] = field(default_factory=dict)

    def ci_mentions(self, path: str) -> bool:
        """True if any CI config names this file (``python train.py``, ``-m pkg.train``)."""
        stem = Path(path).with_suffix("").as_posix()
        dotted = stem.replace("/", ".")
        for text in self.ci.values():
            if path in text or dotted in text or re.search(
                rf"\b{re.escape(Path(path).name)}\b", text
            ):
                return True
        return False


def is_test_file(path: str) -> bool:
    p = Path(path)
    return (
        p.suffix == ".py"
        and (p.name.startswith("test_") or p.name.endswith("_test.py") or "tests" in p.parts)
    )


def _requirements_pinned(root: Path, files: list[str]) -> list[str]:
    pinned = []
    for f in files:
        if re.fullmatch(r"(.*/)?requirements[^/]*\.txt", f):
            lines = [
                ln.strip() for ln in (root / f).read_text(errors="ignore").splitlines()
                if ln.strip() and not ln.startswith(("#", "-"))
            ]
            if lines and all("==" in ln or "@" in ln for ln in lines):
                pinned.append(f)
    return pinned


class RepoGatherer(Gatherer):
    name = "repo"

    def gather(self, settings, artifacts) -> Repo:
        root = settings.root
        files: list[str] = []
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root)
            if any(part in SKIP_DIRS for part in rel.parts[:-1]) or not p.is_file():
                continue
            if rel.parts[0] in SKIP_DIRS:
                continue
            files.append(rel.as_posix())

        ci = {}
        for pattern in CI_GLOBS:
            for p in root.glob(pattern):
                ci[p.relative_to(root).as_posix()] = p.read_text(errors="ignore")[:MAX_TEXT]

        texts = {}
        for f in files:
            if Path(f).suffix in TEXT_EXT and f not in ci and (root / f).stat().st_size < MAX_TEXT:
                # Answers about the project are never scored, so they can't count as evidence.
                if Path(f).name in LOCKFILES or f == review.FILE:
                    continue
                texts[f] = (root / f).read_text(errors="ignore")

        repo = Repo(
            root=root,
            files=files,
            py_files=[f for f in files if f.endswith(".py")],
            notebooks=[f for f in files if f.endswith(".ipynb")],
            test_files={f for f in files if is_test_file(f)},
            ci=ci,
            texts=texts,
            lockfiles=[f for f in files if Path(f).name in LOCKFILES]
            + _requirements_pinned(root, files),
            dep_bots=[f for f in DEP_BOTS if f in files],
            codeowners=[f for f in CODEOWNERS if f in files],
        )
        ci_text = "\n".join(ci.values())
        repo.ci_runs = {
            "tests": bool(re.search(r"\bpytest\b|unittest|\btox\b|\bnox\b|make test", ci_text)),
            "plumb": bool(re.search(r"\bplumb\s+audit\b", ci_text)),
            "plumb_budget": bool(re.search(r"\bplumb\s+audit\b[^\n]*--budget|\[budget\]", ci_text))
            or bool(settings.budget.has_assertions and re.search(r"\bplumb\s+audit\b", ci_text)),
            "schedule": bool(re.search(r"^\s*schedule\s*:|\bcron\b", ci_text, re.MULTILINE)),
            "pull_request": bool(re.search(r"\bpull_request\b|merge_request", ci_text)),
        }
        return repo


@dataclass
class Git:
    is_repo: bool
    tracked: list[str]
    tracked_data: list[str]
    commits: int


class GitGatherer(Gatherer):
    name = "git"

    def gather(self, settings, artifacts) -> Git:
        root = settings.root

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
            ).stdout

        try:
            git("rev-parse", "--show-toplevel")  # raises if not a git repo
        except (subprocess.CalledProcessError, FileNotFoundError):
            return Git(False, [], [], 0)
        # `git -C root ls-files` returns paths relative to root, as Repo.files are.
        tracked = [ln for ln in git("ls-files").splitlines() if ln]
        try:
            commits = int(git("rev-list", "--count", "HEAD").strip() or 0)
        except subprocess.CalledProcessError:
            commits = 0
        tracked_data = [t for t in tracked if Path(t).suffix.lower() in DATA_EXT]
        return Git(True, tracked, tracked_data, commits)

