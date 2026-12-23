"""Check a LightGBM text model's structure before LightGBM reads it.

LightGBM through 4.7.0 (CVE-2026-92786, no fixed release as of 2026-12) checks how
long a text model's arrays are but not the values in them. It then uses those values as
array positions, so a tampered or damaged file makes it read or write outside its own
memory. ``check_text_model`` raises ``ValueError`` for such a file instead.

The parts of the file that LightGBM uses as positions or sizes are read strictly:
anything LightGBM might read differently from this module is refused rather than
guessed at. Remove this once plumb requires a LightGBM release that does its own check.
"""

from __future__ import annotations

import re
from pathlib import Path

INT = re.compile(r"-?[0-9]{1,10}")
TREE_LINES = 22  # LightGBM stops reading a tree after this many lines


def check_text_model(path: Path) -> None:
    """Raise ``ValueError`` if a value in the model file points outside the model."""
    try:
        _check(Path(path).read_bytes())
    except _Malformed as e:
        raise ValueError(f"{path} is not a valid LightGBM model file, so plumb did not open "
                         f"it: {e}") from None


class _Malformed(Exception):
    pass


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise _Malformed(message)


def _check(raw: bytes) -> None:
    _need(b"\0" not in raw, "it contains a null byte")
    _need(b"\r" not in raw.replace(b"\r\n", b"\n"), "it has mixed line endings")
    header, blocks, starts = _split(raw)

    n_features = _one(header, "max_feature_idx") + 1
    n_class = _one(header, "num_class")
    per_round = _one(header, "num_tree_per_iteration") \
        if "num_tree_per_iteration" in header else n_class
    _need(n_features >= 1, "max_feature_idx is negative")
    # LightGBM sizes the prediction buffer by num_class and fills it by trees per round.
    _need(n_class >= 1 and per_round == n_class,
          f"num_class is {n_class} but num_tree_per_iteration is {per_round}")
    for n in re.findall(r"num_class:(\S*)", header.get("objective", "")):
        _need(n == str(n_class), f"num_class is {n_class} but the objective says {n}")
    _need(len(blocks) % n_class == 0, f"{len(blocks)} trees don't divide into {n_class} classes")

    if "tree_sizes" in header:  # LightGBM jumps to each tree by these sizes
        sizes = _ints(header, "tree_sizes")
        _need(len(sizes) == len(blocks),
              f"tree_sizes lists {len(sizes)} trees but the file has {len(blocks)}")
        at = starts[0] if starts else 0
        for i, (size, start) in enumerate(zip(sizes, starts, strict=True)):
            _need(at == start, f"tree_sizes doesn't lead to the start of tree {i}")
            at += size
    for i, tree in enumerate(blocks):
        try:
            _check_tree(tree, n_features)
        except _Malformed as e:
            raise _Malformed(f"tree {i}: {e}") from None


def _split(raw: bytes) -> tuple[dict[str, str], list[dict[str, str]], list[int]]:
    """The header, each tree's fields, and the byte where each tree starts."""
    header: dict[str, str] = {}
    blocks: list[dict[str, str]] = []
    starts: list[int] = []
    fields, at = header, 0
    for line_bytes in raw.split(b"\n"):
        start, at = at, at + len(line_bytes) + 1
        line = line_bytes.rstrip(b"\r").decode("utf-8", "surrogateescape")
        if line.startswith("Tree="):
            _need(not blocks or fields is not blocks[-1], "a tree starts inside another")
            fields = {}
            blocks.append(fields)
            starts.append(start)
        elif blocks and not line:
            fields = header  # a blank line ends a tree
        elif blocks and fields is header:
            break  # past the trees: feature importances and training parameters
        elif line:
            key, eq, value = line.partition("=")
            _need(bool(key) and (bool(eq) or fields is header),
                  f"unexpected line {line[:40]!r}")
            _need(key not in fields, f"{key[:40]} appears twice")
            fields[key] = value
            _need(fields is header or len(fields) <= TREE_LINES, "a tree has too many lines")
    return header, blocks, starts


def _check_tree(tree: dict[str, str], n_features: int) -> None:
    leaves, n_cat = _one(tree, "num_leaves"), _one(tree, "num_cat")
    _need(leaves >= 1 and n_cat >= 0, "num_leaves or num_cat is out of range")
    nodes = leaves - 1
    if nodes:
        features = _ints(tree, "split_feature", nodes)
        _in_range(features, 0, n_features, "split_feature")
        left, right = _ints(tree, "left_child", nodes), _ints(tree, "right_child", nodes)
        # Every node but the root, and every leaf, hangs from exactly one parent. Each child
        # node comes after its parent, as LightGBM numbers them, so there are no loops.
        expected = [*range(-leaves, 0), *range(1, nodes)]
        _need(sorted(left + right) == expected,
              "left_child and right_child don't form a tree")
        _need(all(c < 0 or c > i for side in (left, right) for i, c in enumerate(side)),
              "a node's child comes before it")
        kinds = _ints(tree, "decision_type", nodes) if "decision_type" in tree else [0] * nodes
        thresholds = _values(tree, "threshold", nodes)
        # A categorical split's threshold is a position in the list of category sets.
        cats = [t for t, kind in zip(thresholds, kinds, strict=True) if kind & 1]
        _need(all(INT.fullmatch(t) for t in cats), "a categorical threshold isn't whole")
        _in_range([int(t) for t in cats], 0, n_cat, "a categorical threshold")
    if n_cat:
        bounds = _ints(tree, "cat_boundaries", n_cat + 1)
        _need(bounds[0] == 0 and bounds == sorted(bounds), "cat_boundaries don't increase")
        _ints(tree, "cat_threshold", bounds[-1])
    if tree.get("is_linear", "0") != "0":
        counts = _ints(tree, "num_features", leaves)
        _in_range(counts, 0, n_features + 1, "num_features")
        used = _ints(tree, "leaf_features", sum(counts))
        _in_range(used, 0, n_features, "leaf_features")
        _values(tree, "leaf_const", leaves)
        _values(tree, "leaf_coeff", sum(counts))
    _values(tree, "leaf_value", leaves)


def _values(fields: dict[str, str], key: str, n: int | None = None) -> list[str]:
    _need(key in fields, f"{key} is missing")
    parts = [p for p in fields[key].split(" ") if p]  # LightGBM splits on spaces only
    _need(n is None or len(parts) == n, f"{key} has {len(parts)} values, not {n}")
    return parts


def _ints(fields: dict[str, str], key: str, n: int | None = None) -> list[int]:
    parts = _values(fields, key, n)
    _need(all(INT.fullmatch(p) for p in parts), f"{key} holds something other than whole numbers")
    return [int(p) for p in parts]


def _one(fields: dict[str, str], key: str) -> int:
    return _ints(fields, key, 1)[0]


def _in_range(values: list[int], low: int, high: int, name: str) -> None:
    bad = next((v for v in values if not low <= v < high), None)
    _need(bad is None, f"{name} is {bad}, outside {low} to {high - 1}")
