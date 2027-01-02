"""An autoresearch loop for tabular models: change the code, score it, keep it only if it's better.

After Karpathy's autoresearch (https://github.com/karpathy/autoresearch). There,
an agent edits ``train.py``, a fixed ``prepare.py`` scores it, git keeps or
reverts the change, and ``program.md`` tells the agent how to behave. Here the
agent edits the files in ``[research] edit``, and plumb is the fixed part:

    plumb research start    score the unchanged code and create branch autoresearch/<tag>
    plumb research try -m   score the current edits, then commit or restore them
    plumb research log      show the rules, the score to beat and what has been tried
    plumb research finish   score the first and the best version once on the test set

plumb does not run an agent itself. Point one at ``.plumb/program.md``.

A long search over one validation set collects lucky changes, so the rule for
keeping one is stricter than "the number went up":

- The gain is measured on several folds inside train, paired with the current
  best, and must be more than ``MIN_T`` standard errors.
- A smaller version (fewer code tokens) is also kept if it stays within
  ``simpler_loss`` of the best score so far, so small losses can't add up.
- A version about to be kept is trained again, and must predict the same.
- The test set is scored once, at the end, for the first and the best version.

Everything for a run lives in ``.plumb/research/<tag>/``, which git ignores. If the project keeps a
record (``ml-record/``), what was tried is saved there too, after every experiment.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import tokenize
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from plumb import record, review
from plumb.config import Settings, load

PREFIX = "autoresearch/"
MIN_T = 2.0  # standard errors a gain must clear
COLUMNS = ["n", "commit", "score", "gain", "t", "size", "seconds", "status", "description"]
SKIP_TOKENS = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
               tokenize.ENCODING, tokenize.ENDMARKER}


class ResearchError(Exception):
    """Something the user or the agent has to fix; shown without a traceback."""


class ExperimentFailed(Exception):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


# ------------------------------------------------------------------ git


def git(root: Path, *args: str, check: bool = True) -> str:
    p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                       check=False)
    if check and p.returncode:
        raise ResearchError(f"git {args[0]} failed: {(p.stderr or p.stdout).strip()}")
    return p.stdout


def changed_files(root: Path) -> list[str]:
    """Everything modified, staged or untracked in the whole repo, relative to ``root``."""
    top = Path(git(root, "rev-parse", "--show-toplevel").strip())
    # --no-renames: every entry is then one status and one path
    raw = git(top, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames")
    return [os.path.relpath(top / entry[3:], root.resolve()) for entry in raw.split("\0") if entry]


def plumbs_own(file: str) -> bool:
    """Files plumb writes, so changing them doesn't change an experiment."""
    return file.startswith((".plumb" + os.sep, record.DIR + os.sep))


# ------------------------------------------------------------ one version


def code_size(root: Path, files: list[str]) -> int:
    """Python tokens, without comments or layout: dropping a feature or a step makes it smaller."""
    total = 0
    for f in files:
        with open(root / f, "rb") as fh:
            total += sum(t.type not in SKIP_TOKENS for t in tokenize.tokenize(fh.readline))
    return total


def fingerprint(settings: Settings) -> dict[str, str]:
    """Hashes of what defines the experiment; they must not change during a run."""
    files = {"plumb.toml": settings.config_path, "train": settings.data.train,
             "test": settings.data.test}
    out = {}
    for name, path in files.items():
        assert path is not None  # Run checks all three are set
        with open(path, "rb") as fh:
            out[name] = hashlib.file_digest(fh, "sha256").hexdigest()
    return out


def score(settings: Settings, mode: str, metric: str | None = None,
          code_root: Path | None = None) -> dict:
    """Run the fixed evaluator on the code in ``code_root`` in a fresh process."""
    code_root = code_root or settings.root
    with tempfile.TemporaryDirectory(prefix="plumb-research-") as tmp:
        request, result, log = (Path(tmp) / n for n in ("request.json", "result.json", "log.txt"))
        request.write_text(json.dumps({"root": str(settings.root), "code_root": str(code_root),
                                       "mode": mode, "metric": metric}))
        # A fresh bytecode cache: two quick edits of the same length can otherwise
        # share a timestamp and size, and Python would run the earlier one.
        env = {**os.environ, "PYTHONPYCACHEPREFIX": str(Path(tmp) / "pycache")}
        with open(log, "wb") as fh:
            proc = subprocess.Popen(
                [sys.executable, "-P", "-m", "plumb.research_worker", str(request), str(result)],
                cwd=code_root, env=env, stdin=subprocess.DEVNULL, stdout=fh,
                stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(settings.research.seconds)
            except subprocess.TimeoutExpired:
                raise ExperimentFailed(
                    "timeout", f"stopped after {settings.research.seconds:g} seconds") from None
            finally:
                if proc.poll() is None:  # also on Ctrl-C: the whole group, workers included
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        if proc.returncode or not result.exists():
            tail = log.read_text(errors="replace").strip().splitlines()[-25:]
            raise ExperimentFailed("crash", "\n".join(tail) or f"exit status {proc.returncode}")
        return json.loads(result.read_text())


def same_model(a: dict, b: dict) -> bool:
    """Whether two runs of the evaluator trained models that predict the same on the last fold."""
    return bool(np.isclose(a["probe"], b["probe"], rtol=1e-6, atol=1e-6))


# ---------------------------------------------------------------- the rule


@dataclass
class Verdict:
    keep: bool
    gain: float
    t: float
    reason: str


def judge(new: list[float], best: list[float], peak: float, new_size: int, best_size: int,
          min_gain: float, simpler_loss: float) -> Verdict:
    """Keep a version that is reliably better, or smaller and about as good.

    Scores are "greater is better". ``peak`` is the best mean score any kept
    version has had; measuring simplifications against it bounds the total loss.
    """
    diff = np.asarray(new) - np.asarray(best)
    gain = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
    t = gain / se if se > 1e-12 else math.copysign(math.inf, gain) if abs(gain) > 1e-12 else 0.0
    if gain > min_gain and t > MIN_T:
        return Verdict(True, gain, t, "better on the validation folds")
    if new_size < best_size and float(np.mean(new)) >= peak - simpler_loss - 1e-12:
        return Verdict(True, gain, t, f"smaller, and within {simpler_loss:g} of the best score")
    if gain > 0:
        return Verdict(False, gain, t, "the gain is too small to tell from noise")
    return Verdict(False, gain, t, "not better")


# ------------------------------------------------------------------- a run


class Run:
    def __init__(self, root: Path):
        self.settings = load(root)
        self.root = self.settings.root
        self.state: dict[str, Any] = {}
        rc, data = self.settings.research, self.settings.data
        if not data.configured:
            raise ResearchError("plumb.toml needs [data] train, test and label")
        if not rc.build or not rc.edit:
            raise ResearchError(
                'plumb.toml needs a [research] section, for example:\n\n  [research]\n'
                '  build = "src/train.py:build_model"   # returns an unfitted model\n'
                '  edit = ["src/train.py"]              # the only files that may change')
        for f in rc.edit:
            path = (self.root / f).resolve()
            if path.suffix != ".py" or not path.is_file() or not path.is_relative_to(self.root):
                raise ResearchError(f"[research] edit: {f} is not a Python file in the project")
        self.edit = [os.path.normpath(f) for f in rc.edit]

    # state

    @property
    def branch(self) -> str:
        return git(self.root, "branch", "--show-current").strip()

    def open(self) -> dict:
        """Load the run that belongs to the current branch."""
        if not self.branch.startswith(PREFIX):
            raise ResearchError(f"not on an {PREFIX}<tag> branch; use `plumb research start`")
        self.dir = self._dir(self.branch.removeprefix(PREFIX))
        if not (self.dir / "state.json").exists():
            raise ResearchError(f"no saved run for branch {self.branch}")
        self.state = json.loads((self.dir / "state.json").read_text())
        return self.state

    def _dir(self, tag: str) -> Path:
        return self.root / ".plumb" / "research" / tag

    def _save(self) -> None:
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.dir / "state.json")

    def _log(self, **row) -> None:
        path = self.dir / "results.tsv"
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, COLUMNS, delimiter="\t", restval="", lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow({k: " ".join(v.split()) if isinstance(v, str) else v
                        for k, v in row.items()})

        self._record()

    def _record(self) -> None:
        """Copy what was tried into the project's record, if it keeps one."""
        s = self.state
        if not record.folder(self.root).is_dir() or "on" not in s:  # or started by an older plumb
            return
        record.save_experiments(self.root, s["tag"], {
            "tag": s["tag"], "on": s["on"], "metric": s["metric"], "data": s["data"],
            "from": s["baseline"]["commit"][:7], "best": s["best"]["commit"][:7],
            "verdict": self._verdict() if s["test"] else None, "test": s["test"],
            "tries": self.rows()})

    def rows(self) -> list[dict]:
        with open(self.dir / "results.tsv", newline="") as fh:
            return list(csv.DictReader(fh, delimiter="\t"))

    def show(self, value: float) -> str:
        return f"{self.state['sign'] * value:.4f}"

    def _outside(self) -> list[str]:
        return [f for f in changed_files(self.root)
                if f not in self.edit and not plumbs_own(f)]

    # commands

    def start(self, tag: str | None) -> str:
        tag = tag or f"{date.today():%b%d}".lower()
        branch = PREFIX + tag
        git(self.root, "check-ref-format", "--branch", branch)
        self.dir = self._dir(tag)
        if git(self.root, "branch", "--list", branch).strip() or self.dir.exists():
            raise ResearchError(f"run {tag!r} already exists; pick another with --tag")
        if record.experiment_file(self.root, tag).exists():
            raise ResearchError(f"{record.DIR} already has a run called {tag!r}; "
                                "pick another with --tag")
        ignore = self.root / ".plumb" / ".gitignore"
        if dirty := [f for f in changed_files(self.root) if not plumbs_own(f)]:
            raise ResearchError("commit or set aside these changes first: " + ", ".join(dirty[:8]))
        untracked = [f for f in self.edit
                     if not git(self.root, "ls-files", "--", f).strip()]
        if untracked:
            raise ResearchError(f"git does not track {', '.join(untracked)}, so plumb could not "
                                "restore it after a failed experiment")

        try:
            first = score(self.settings, "folds")
            again = score(self.settings, "last-fold", first["metric"])
        except ExperimentFailed as e:
            raise ResearchError(f"the unchanged code failed ({e.status}):\n{e.detail}") from None
        if not same_model(first, again):
            raise ResearchError(
                "training the unchanged code twice gave two different models, so a lucky run "
                "would look like progress. Set a random_state in the model first.")

        git(self.root, "switch", "-c", branch)
        self.dir.mkdir(parents=True)
        ignore.write_text("*\n")
        program = self.root / ".plumb" / "program.md"
        if not program.exists():  # the user edits this one, so never overwrite it
            program.write_text((Path(__file__).parent / "program.md").read_text())
        head = git(self.root, "rev-parse", "HEAD").strip()
        size = code_size(self.root, self.edit)
        mean = float(np.mean(first["folds"]))
        self.state = {"tag": tag, "metric": first["metric"], "sign": first["sign"],
                      "baseline": {"commit": head, "folds": first["folds"], "size": size},
                      "best": {"commit": head, "folds": first["folds"], "size": size},
                      "peak": mean, "tried": 0, "fingerprint": fingerprint(self.settings),
                      "test": None, "on": datetime.now(UTC).isoformat(timespec="seconds"),
                      "data": review.fingerprints(self.settings)["data"]}
        self._save()
        self._log(n=0, commit=head[:7], score=self.show(mean), size=size,
                  seconds=first["seconds"], status="keep", description="baseline")
        return (f"started {branch}: baseline {first['metric']} {self.show(mean)} over "
                f"{len(first['folds'])} validation folds, {first['seconds']:g} s each try\n"
                f"next: point your agent at {program.relative_to(self.root)}")

    def attempt(self, description: str) -> tuple[bool, str]:
        """Score the working tree; commit it if it wins, restore the edited files if not."""
        state, rc = self.open(), self.settings.research
        if not description.strip():
            raise ResearchError("describe the experiment with -m")
        if state["test"]:
            raise ResearchError("this run is finished: its test set has been used. "
                                "Start a new run with `plumb research start --tag ...`")
        if state["tried"] >= rc.experiments:
            raise ResearchError(f"all {rc.experiments} experiments are used; "
                                "run `plumb research finish`")
        if git(self.root, "rev-parse", "HEAD").strip() != state["best"]["commit"]:
            raise ResearchError("the branch has moved since the last kept experiment "
                                f"({state['best']['commit'][:7]}); plumb makes the commits")
        now = fingerprint(self.settings)
        if moved := [k for k, v in state["fingerprint"].items() if now[k] != v]:
            raise ResearchError(f"changed since the run started: {', '.join(moved)}. "
                                "Scores would no longer be comparable")
        if outside := self._outside():
            raise ResearchError(f"only {', '.join(self.edit)} may change, but these did: "
                                + ", ".join(outside[:8]))
        patch = git(self.root, "diff", "--relative", "HEAD", "--", *self.edit)
        if not patch:
            raise ResearchError("nothing to try: the editable files are unchanged")

        n = state["tried"] = state["tried"] + 1
        (self.dir / f"{n:03d}.patch").write_text(patch)
        self._save()
        left = f"{rc.experiments - n} experiments left"

        try:
            result = score(self.settings, "folds", state["metric"])
            size = code_size(self.root, self.edit)
            best = state["best"]
            v = judge(result["folds"], best["folds"], state["peak"], size, best["size"],
                      rc.min_gain, rc.simpler_loss)
            if v.keep:
                again = score(self.settings, "last-fold", state["metric"])
                if not same_model(result, again):
                    v = Verdict(False, v.gain, v.t, "training it twice gave different models; "
                                                    "set a random_state")
        except ExperimentFailed as e:
            self._log(n=n, status=e.status, description=description)
            if e.status == "crash":  # often a typo, so leave the edits to be fixed
                return False, (f"#{n} crash\n{e.detail}\n\nYour edits are still in place: fix "
                               f"them and try again, or undo them with\n  git restore "
                               f"{' '.join(self.edit)}\n{left}")
            self._restore()
            return False, f"#{n} {e.status}: {e.detail}; edits undone\n{left}"

        mean = float(np.mean(result["folds"]))
        if self._outside() or git(self.root, "diff", "--relative", "HEAD", "--",
                                  *self.edit) != patch:
            raise ResearchError("files changed while the experiment ran, so its score may not "
                                "match them; nothing was kept or undone")
        if v.keep:
            git(self.root, "commit", "-q", "-m", f"autoresearch #{n}: {description.strip()}",
                "--", *self.edit)
            head = git(self.root, "rev-parse", "HEAD").strip()
            state["best"] = {"commit": head, "folds": result["folds"], "size": size}
            state["peak"] = max(state["peak"], mean)
            self._save()
        else:
            head = ""
            self._restore()
        status = "keep" if v.keep else "discard"
        self._log(n=n, commit=head[:7], score=self.show(mean), gain=f"{v.gain:+.4f}",
                  t=f"{v.t:.1f}", size=size, seconds=result["seconds"], status=status,
                  description=description)
        best_mean = float(np.mean(result["folds"] if v.keep else best["folds"]))
        return v.keep, (f"#{n} {status}: {v.reason}\n"
                        f"{state['metric']} {self.show(mean)}, gain {v.gain:+.4f} "
                        f"({v.t:.1f} standard errors), {size} code tokens\n"
                        f"score to beat: {self.show(best_mean)}; {left}")

    def _restore(self) -> None:
        git(self.root, "restore", "--source=HEAD", "--staged", "--worktree", "--", *self.edit)

    def log(self) -> str:
        s, rc = self.open(), self.settings.research
        direction = "higher" if s["sign"] > 0 else "lower"
        best = float(np.mean(s["best"]["folds"]))
        lines = [f"run            {s['tag']}",
                 f"metric         {s['metric']} ({direction} is better)",
                 f"score to beat  {self.show(best)}, {s['best']['size']} code tokens",
                 f"may edit       {', '.join(self.edit)}",
                 f"model comes from  {rc.build}",
                 f"experiments    {s['tried']} of {rc.experiments}, {rc.seconds:g} s limit each",
                 f"finished       {'yes' if s['test'] else 'no'}", ""]
        rows = [COLUMNS, *([r[c] for c in COLUMNS] for r in self.rows())]
        widths = [max(len(str(r[i])) for r in rows) for i in range(len(COLUMNS) - 1)]
        lines += ["  ".join([*(str(c).ljust(w) for c, w in zip(r, widths, strict=False)),
                             str(r[-1])]) for r in rows]
        return "\n".join(lines)

    def finish(self) -> str:
        s = self.open()
        if s["test"] is None:
            if fingerprint(self.settings) != s["fingerprint"]:
                raise ResearchError("plumb.toml or the data changed since the run started")
            scores = {}
            commits = {k: s[k]["commit"] for k in ("baseline", "best")}
            for name, commit in commits.items():
                if name == "best" and commit == commits["baseline"]:
                    scores["best"] = scores["baseline"]
                    continue
                with tempfile.TemporaryDirectory(prefix="plumb-research-") as tmp:
                    self._export(commit, Path(tmp))
                    try:
                        scores[name] = score(self.settings, "test", s["metric"], Path(tmp))
                    except ExperimentFailed as e:
                        raise ResearchError(f"scoring the {name} version failed "
                                            f"({e.status}):\n{e.detail}") from None
            pairs = [(b, a) for b, a in zip(scores["best"]["draws"], scores["baseline"]["draws"],
                                            strict=True) if a is not None and b is not None]
            diffs = [b - a for b, a in pairs]
            low, high = np.percentile(diffs, [2.5, 97.5]) if diffs else (math.nan, math.nan)
            s["test"] = {"baseline": scores["baseline"]["score"], "best": scores["best"]["score"],
                         "low": float(low), "high": float(high)}
            self._save()
        self._record()
        text = self._report()
        (self.dir / "report.md").write_text(text)
        return text + f"\nwrote {(self.dir / 'report.md').relative_to(self.root)}"

    def _export(self, commit: str, to: Path) -> None:
        p = subprocess.run(["git", "-C", str(self.root), "archive", commit], capture_output=True,
                           check=False)
        if p.returncode:
            raise ResearchError(f"git archive failed: {p.stderr.decode(errors='replace').strip()}")
        with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tar:
            tar.extractall(to, filter="data")

    def _kept(self) -> list[dict]:
        return [r for r in self.rows() if r["status"] == "keep" and r["n"] != "0"]

    def _verdict(self) -> str:
        t = self.state["test"]
        if not self._kept():
            return "No experiment was kept, so the model is unchanged."
        if t["low"] > 0:
            return "The test set confirms the improvement."
        if t["high"] < 0:
            return "The best version is worse on the test set. Don't use it."
        return "The test set can't tell the two versions apart: the range includes no change."

    def _report(self) -> str:
        s, t, kept = self.state, self.state["test"], self._kept()
        base, best = (float(np.mean(s[k]["folds"])) for k in ("baseline", "best"))
        gain = t["best"] - t["baseline"]
        lines = [f"# autoresearch/{s['tag']}", "", self._verdict(), "",
                 f"| {s['metric']} | First version | Best version | Gain |",
                 "| --- | --- | --- | --- |",
                 f"| Validation (used to choose) | {self.show(base)} | {self.show(best)} "
                 f"| {best - base:+.4f} |",
                 f"| Test (scored once, now) | {self.show(t['baseline'])} | "
                 f"{self.show(t['best'])} | {gain:+.4f} |", "",
                 (f"95% range for the test gain: {t['low']:+.4f} to {t['high']:+.4f}. "
                  "A positive gain is always an improvement."),
                 f"Code size: {s['baseline']['size']} to {s['best']['size']} tokens.",
                 f"Experiments: {s['tried']}, kept {len(kept)}.", "", "## Kept", ""]
        lines += [f"- `{r['commit']}` {r['description']} ({r['gain']})" for r in kept] or ["None."]
        return "\n".join(lines) + "\n"
