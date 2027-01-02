from __future__ import annotations

import json
import shutil
import subprocess
import textwrap

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from plumb import config, research
from plumb.cli import main
from plumb.research import judge
from plumb.research_worker import feature_columns, folds, prediction_probe

MODEL = """\
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def build():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e-6))
"""
TOML = """\
[data]
train = "data/train.csv"
test = "data/test.csv"
label = "y"
time_column = "day"
id_columns = ["id"]

[model]
metric = "neg_log_loss_placeholder"

[research]
build = "model.py:build"
edit = ["model.py"]
experiments = 4
seconds = 60
"""


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def make_project(root, model=MODEL):
    """x0 matters, x1 is noise ten times as wide, so an unscaled model struggles."""
    (root / "data").mkdir(parents=True)
    rng = np.random.default_rng(0)
    n = 1500
    X = rng.normal(size=(n, 2))
    df = pd.DataFrame({"id": range(n), "day": pd.date_range("2024-01-01", periods=n),
                       "x0": X[:, 0], "x1": X[:, 1],
                       "y": (rng.random(n) < 1 / (1 + np.exp(-2 * X[:, 0]))).astype(int)})
    df[:1000].to_csv(root / "data/train.csv", index=False)
    df[1000:].to_csv(root / "data/test.csv", index=False)
    (root / "plumb.toml").write_text(TOML.replace("neg_log_loss_placeholder", "accuracy"))
    (root / "model.py").write_text(model)
    (root / ".gitignore").write_text("data/\n")
    return root


def commit_all(repo):
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "test")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")


BAD_MODEL = MODEL.replace("LogisticRegression(C=1e-6)", "DummyClassifier()").replace(
    "sklearn.linear_model import LogisticRegression", "sklearn.dummy import DummyClassifier")


@pytest.fixture(scope="session")
def started(tmp_path_factory):
    """A run started once on a project in a subfolder of a bigger repo; tests copy it."""
    repo = tmp_path_factory.mktemp("research") / "repo"
    make_project(repo / "proj", BAD_MODEL)
    (repo / "other.txt").write_text("someone else's file\n")
    commit_all(repo)
    research.Run(repo / "proj").start("t")
    return repo


@pytest.fixture
def proj(started, tmp_path):
    shutil.copytree(started, tmp_path / "repo")
    return tmp_path / "repo" / "proj"


def state(proj):
    return json.loads((proj / ".plumb/research/t/state.json").read_text())


# ------------------------------------------------------------------ rule


def test_a_reliable_gain_is_kept_and_a_noisy_one_is_not():
    best = [0.70, 0.71, 0.72, 0.70, 0.71]
    steady = [b + g for b, g in zip(best, [0.02, 0.021, 0.019, 0.02, 0.022], strict=True)]
    noisy = [b + g for b, g in zip(best, [0.10, -0.06, 0.05, -0.04, 0.03], strict=True)]
    assert judge(steady, best, 0.708, 10, 10, 0, 0).keep
    v = judge(noisy, best, 0.708, 10, 10, 0, 0)
    assert v.gain > 0 and not v.keep


def test_min_gain_sets_a_floor():
    assert not judge([0.71] * 5, [0.70] * 5, 0.70, 10, 10, 0.02, 0).keep


def test_smaller_code_is_kept_only_near_the_peak():
    same, best = [0.6995] * 5, [0.70] * 5
    assert judge(same, best, 0.70, 9, 10, 0, 0.001).keep
    assert not judge(same, best, 0.70, 10, 10, 0, 0.001).keep  # not smaller
    # Each step loses little against the last, but the total loss is bounded.
    assert not judge([0.6985] * 5, same, 0.70, 8, 9, 0, 0.001).keep


def test_an_identical_score_is_not_a_gain():
    v = judge([0.7] * 5, [0.7] * 5, 0.7, 10, 10, 0, 0)
    assert not v.keep and v.t == 0


# ------------------------------------------------------------- evaluator


def test_time_folds_never_train_on_the_future():
    times = pd.Series(pd.date_range("2024-01-01", periods=100)).sample(frac=1, random_state=1)
    times = times.reset_index(drop=True)
    splits = folds(5, "classification", np.zeros(100), times)
    assert len(splits) == 5
    assert all(times.iloc[a].max() < times.iloc[b].min() for a, b in splits)


def test_the_model_never_sees_the_label_time_or_ids():
    data = config.DataConfig(label="y", time_column="day", id_columns=["id"])
    assert feature_columns(["id", "day", "x0", "y"], data) == ["x0"]


def test_the_probe_tells_apart_models_that_tie_on_accuracy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
    for y in (pd.Series(rng.integers(0, 2, 100)), pd.Series(rng.choice(["no", "yes"], 100))):
        fits = [RandomForestClassifier(5, random_state=s).fit(X, y) for s in range(30)]
        accuracies = {f.score(X, y) for f in fits}
        assert len(accuracies) < 30  # ties, so accuracy can't show whether training repeats
        assert len({round(prediction_probe(f, X, y), 6) for f in fits}) == 30
        again = RandomForestClassifier(5, random_state=0).fit(X, y)
        assert np.isclose(prediction_probe(again, X, y), prediction_probe(fits[0], X, y))
        lin = LinearSVC().fit(X, y)  # no predict_proba: predicts the class names themselves
        assert np.isfinite(prediction_probe(lin, X, y))


def test_code_size_ignores_comments_and_layout(tmp_path):
    (tmp_path / "a.py").write_text("x = [1, 2]\n")
    (tmp_path / "b.py").write_text("# why\nx = [\n    1, 2]  # two\n\n")
    (tmp_path / "c.py").write_text("x = [1]\n")
    a, b, c = (research.code_size(tmp_path, [f]) for f in ("a.py", "b.py", "c.py"))
    assert a == b > c


# ---------------------------------------------------------------- config


@pytest.mark.parametrize("line", ['build = "train"', 'edit = "model.py"', "folds = 1",
                                  "experiments = 0", "seconds = 0", "min_gain = -1", "fold = 5"])
def test_bad_research_settings_are_rejected(tmp_path, line):
    (tmp_path / "plumb.toml").write_text(f"[research]\n{line}\n")
    with pytest.raises(ValueError, match="research"):
        config.load(tmp_path)


# ------------------------------------------------------------------ loop


def test_start_records_a_baseline_and_leaves_the_tree_clean(started):
    proj = started / "proj"
    assert git(proj, "branch", "--show-current") == "autoresearch/t"
    assert git(started, "status", "--porcelain") == ""
    assert (proj / ".plumb/program.md").exists()
    assert state(proj)["best"]["commit"] == git(proj, "rev-parse", "main")


def test_a_full_run_keeps_a_win_undoes_a_loss_and_opens_the_test_set_once(proj, capsys):
    good = MODEL.replace("C=1e-6", "C=1.0")
    (proj / "model.py").write_text(good)
    assert main(["research", "try", str(proj), "-m", "logistic\tregression"]) == 0
    assert "#1 keep" in capsys.readouterr().out
    assert git(proj, "show", "--name-only", "--format=%s").split("\n")[0].startswith(
        "autoresearch #1")

    (proj / "model.py").write_text(BAD_MODEL + "\nUNUSED = 1\n")
    assert main(["research", "try", str(proj), "-m", "back to a dummy"]) == 0
    assert "#2 discard" in capsys.readouterr().out
    assert (proj / "model.py").read_text() == good
    assert "DummyClassifier" in (proj / ".plumb/research/t/002.patch").read_text()

    assert main(["research", "log", str(proj)]) == 0
    assert "back to a dummy" in capsys.readouterr().out
    assert main(["research", "finish", str(proj)]) == 0
    assert "The test set confirms the improvement" in capsys.readouterr().out
    first = state(proj)["test"]
    assert first["best"] > first["baseline"] and first["low"] > 0
    assert main(["research", "finish", str(proj)]) == 0  # shows the stored result again
    assert state(proj)["test"] == first

    (proj / "model.py").write_text(good + "\nMORE = 1\n")
    assert main(["research", "try", str(proj), "-m", "one more"]) == 2
    assert "test set has been used" in capsys.readouterr().err


def test_what_was_tried_is_kept_in_the_projects_record(proj):
    (proj / "ml-record").mkdir()
    (proj / "ml-record/notes.md").write_text("not committed, and no reason to refuse\n")
    saved = proj / "ml-record/experiments/t.json"
    (proj / "model.py").write_text(MODEL.replace("C=1e-6", "C=1.0"))
    assert research.Run(proj).attempt("logistic regression")[0]
    (proj / "model.py").write_text(BAD_MODEL + "\nUNUSED = 1\n")
    assert not research.Run(proj).attempt("back to a dummy")[0]
    run = json.loads(saved.read_text())
    assert [(r["status"], r["description"]) for r in run["tries"]] == [
        ("keep", "baseline"), ("keep", "logistic regression"), ("discard", "back to a dummy")]
    assert run["verdict"] is None
    research.Run(proj).finish()
    assert json.loads(saved.read_text())["verdict"] == "The test set confirms the improvement."

    # Someone who pulled the record doesn't have the branch, and must not write over the run.
    git(proj, "switch", "-q", "main")
    git(proj, "branch", "-q", "-D", "autoresearch/t")
    shutil.rmtree(proj / ".plumb")
    with pytest.raises(research.ResearchError, match="ml-record already has a run"):
        research.Run(proj).start("t")


def test_a_crash_keeps_the_edits_and_a_timeout_undoes_them(proj, monkeypatch):
    (proj / "model.py").write_text("def build(:\n")
    kept, text = research.Run(proj).attempt("typo")
    assert not kept and "SyntaxError" in text
    assert (proj / "model.py").read_text() == "def build(:\n"

    (proj / "model.py").write_text("import time\ntime.sleep(60)\n")
    run = research.Run(proj)
    run.settings.research.seconds = 1
    kept, text = run.attempt("slow")
    assert not kept and "timeout" in text
    assert (proj / "model.py").read_text() == BAD_MODEL
    assert [r["status"] for r in run.rows()] == ["keep", "crash", "timeout"]


def test_an_unrepeatable_win_is_not_kept(proj):
    (proj / "model.py").write_text(textwrap.dedent("""\
        from sklearn.ensemble import RandomForestClassifier

        def build():
            return RandomForestClassifier(5)
        """))
    kept, text = research.Run(proj).attempt("no random_state")
    assert not kept and "random_state" in text
    assert (proj / "model.py").read_text() == BAD_MODEL


def _edit(proj):
    (proj / "model.py").write_text(MODEL)


@pytest.mark.parametrize("tamper,message", [
    (lambda p: None, "nothing to try"),
    (lambda p: (_edit(p), (p.parent / "other.txt").write_text("changed")), "other.txt"),
    (lambda p: (_edit(p), (p / "helper.py").write_text("x = 1")), "helper.py"),
    (lambda p: (_edit(p), (p / "data/test.csv").write_text("y\n1\n")), "changed since the run"),
    (lambda p: (_edit(p), git(p, "commit", "-qam", "mine")), "branch has moved"),
])
def test_tampering_is_refused_without_touching_files(proj, tamper, message):
    tamper(proj)
    before = {f: f.read_text() for f in proj.parent.rglob("*.py")}
    with pytest.raises(research.ResearchError, match=message):
        research.Run(proj).attempt("x")
    assert {f: f.read_text() for f in proj.parent.rglob("*.py")} == before
    assert state(proj)["tried"] == 0


def test_the_experiment_limit_stops_the_loop(proj):
    s = state(proj)
    s["tried"] = 4
    (proj / ".plumb/research/t/state.json").write_text(json.dumps(s))
    _edit(proj)
    with pytest.raises(research.ResearchError, match="all 4 experiments"):
        research.Run(proj).attempt("x")


def test_start_refuses_uncommitted_work(tmp_path):
    root = make_project(tmp_path / "p")
    commit_all(root)
    (root / "model.py").write_text(MODEL + "\n# mine\n")
    with pytest.raises(research.ResearchError, match="commit or set aside"):
        research.Run(root).start("t")
    assert git(root, "branch", "--show-current") == "main"


def test_start_refuses_a_model_that_is_not_repeatable(tmp_path):
    root = make_project(tmp_path / "p", "from sklearn.ensemble import RandomForestClassifier\n"
                                        "def build():\n    return RandomForestClassifier(5)\n")
    commit_all(root)
    with pytest.raises(research.ResearchError, match="random_state"):
        research.Run(root).start("t")
    assert git(root, "branch", "--show-current") == "main"
    assert not (root / ".plumb").exists()
