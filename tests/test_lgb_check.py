"""The structure check that runs before LightGBM opens a text model (CVE-2026-92786)."""

import re

import numpy as np
import pandas as pd
import pytest

from plumb import adapters
from plumb.lgb_check import check_text_model

lgb = pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "c": pd.Categorical(rng.choice(list("uvwxyz"), n))})
    signal = X["a"] + 3 * X["c"].isin(["u", "x"])
    return X, signal


KINDS = {
    "binary": {"objective": "binary"},
    "multiclass": {"objective": "multiclass", "num_class": 3},
    "ova": {"objective": "multiclassova", "num_class": 3},
    "regression": {"objective": "regression"},
    "quantile": {"objective": "quantile", "alpha": 0.9},
    "linear": {"objective": "regression", "linear_tree": True},
    "dart": {"objective": "binary", "boosting": "dart"},
    "forest": {"objective": "binary", "boosting": "rf", "bagging_freq": 1,
               "bagging_fraction": 0.6},
    "monotone": {"objective": "binary", "monotone_constraints": [1, 0, 0]},
    "stumps": {"objective": "binary", "min_data_in_leaf": 10_000},  # trees that never split
}


def _train(data, kind, rounds=6):
    X, signal = data
    params = {"verbose": -1, "seed": 0, "num_leaves": 9, "min_data_per_group": 10,
              "num_threads": 1, **KINDS[kind]}
    y = signal
    if params["objective"] == "binary":
        y = (signal > 0).astype(int)
    elif "num_class" in params:
        y = pd.qcut(signal, 3, labels=False)
    return lgb.train(params, lgb.Dataset(X, label=y), rounds)


@pytest.mark.parametrize("kind", KINDS)
def test_genuine_models_pass(data, tmp_path, kind):
    booster = _train(data, kind)
    booster.save_model(tmp_path / "m.txt")
    check_text_model(tmp_path / "m.txt")
    loaded = adapters.load_model(tmp_path / "m.txt")
    np.testing.assert_allclose(loaded.booster_.predict(data[0]), booster.predict(data[0]))


@pytest.fixture(scope="module")
def text(data):
    out = _train(data, "binary").model_to_string()
    assert _line(out, "num_cat")[1] != "0"  # the categorical cases below need one
    return out


def _line(text, key):
    """The first line for ``key``, with its value as group 1."""
    found = re.search(rf"^{key}=(.*)$", text, re.MULTILINE)
    assert found, key
    return found


def _first(text, key, value, at=0):
    """Replace one number in the first line for ``key``."""
    m = _line(text, key)
    values = m[1].split(" ")
    values[at] = str(value)
    return text[:m.start(1)] + " ".join(values) + text[m.end(1):]


def _no_sizes(text):
    """Without tree_sizes, so a changed line length isn't what gets the file refused."""
    return re.sub(r"^tree_sizes=.*\n", "", text, flags=re.MULTILINE)


def _cat_threshold(text):
    head, tree = text[:text.index("Tree=0")], text[text.index("Tree=0"):]
    kinds = _line(tree, "decision_type")[1].split()
    return head + _first(tree, "threshold", 999999, next(
        i for i, k in enumerate(kinds) if int(k) & 1))


TAMPERED = {
    "leaf far outside": (lambda t: _first(t, "left_child", -1000000000), "form a tree"),
    "node far outside": (lambda t: _first(t, "right_child", 1000000000), "form a tree"),
    "loop to the root": (lambda t: _first(t, "left_child", 0), "form a tree"),
    "feature outside": (lambda t: _first(t, "split_feature", 2000000000), "split_feature"),
    "negative feature": (lambda t: _first(t, "split_feature", -1), "split_feature"),
    "category set outside": (_cat_threshold, "categorical threshold"),
    "category bounds": (lambda t: _first(t, "cat_boundaries", 5000000, -1), "cat_threshold"),
    "short array": (lambda t: re.sub(r"^left_child=\S+ ", "left_child=", t, count=1,
                                     flags=re.MULTILINE), "left_child has"),
    "tab between numbers": (lambda t: re.sub(r"^(left_child=\S+) ", r"\1\t", t, count=1,
                                             flags=re.MULTILINE), "left_child has"),
    "too many outputs": (lambda t: _first(t, "num_tree_per_iteration", 6), "num_class"),
    "objective outputs": (lambda t: t.replace("objective=binary", "objective=multiclass "
                                              "num_class:50"), "num_class"),
    "repeated field": (lambda t: t.replace("num_cat=", "num_cat=0\nnum_cat=", 1), "twice"),
    "hidden header": (lambda t: t.replace("max_feature_idx=", "=max_feature_idx=9\n"
                                          "max_feature_idx=", 1), "unexpected line"),
    "null byte": (lambda t: t.replace("Tree=1", "Tree=1\0", 1), "null byte"),
}


@pytest.mark.parametrize("case", TAMPERED)
def test_tampered_models_are_refused(text, tmp_path, case):
    change, message = TAMPERED[case]
    path = tmp_path / "m.txt"
    path.write_text(_no_sizes(text), newline="\n")
    check_text_model(path)  # it's the change below that gets it refused
    path.write_text(change(_no_sizes(text)), newline="\n")
    with pytest.raises(ValueError, match=message):
        adapters.load_model(path)


def test_tree_sizes_must_point_at_the_trees(text, tmp_path):
    path = tmp_path / "m.txt"
    size = int(_line(text, "tree_sizes")[1].split()[0])
    path.write_text(_first(text, "tree_sizes", size + 7), newline="\n")
    with pytest.raises(ValueError, match="start of tree 1"):
        adapters.load_model(path)


def test_a_loop_between_nodes_is_refused(tmp_path):
    path = tmp_path / "m.txt"
    path.write_text("tree\nnum_class=1\nmax_feature_idx=0\n\nTree=0\nnum_leaves=4\nnum_cat=0\n"
                    "split_feature=0 0 0\nthreshold=1 2 3\nleft_child=-1 2 1\n"
                    "right_child=-2 -3 -4\nleaf_value=1 2 3 4\n\nend of trees\n")
    with pytest.raises(ValueError, match="comes before"):
        check_text_model(path)
