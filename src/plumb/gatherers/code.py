"""Static analysis of the project's Python: scripts, packages and notebook cells.

Builds an index the audits query: which modules each file imports, which
functions it calls (and with which keyword arguments), what it defines, and the
raw source for regex searches. Also runs one dataflow-lite check of its own:
a preprocessor fitted before the train/test split in the same scope.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from plumb.gatherers.base import Gatherer
from plumb.gatherers.repo import Repo

ML_LIBS = {
    "sklearn", "torch", "tensorflow", "keras", "xgboost", "lightgbm", "catboost", "jax",
    "flax", "transformers", "statsmodels", "prophet",
}
SERVING_LIBS = {
    "fastapi", "flask", "bentoml", "litserve", "ray", "starlette", "django", "mlserver",
    "kserve", "seldon_core", "gradio", "streamlit",
}
PREPROCESSORS = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "Normalizer",
    "QuantileTransformer", "PowerTransformer", "SimpleImputer", "KNNImputer",
    "IterativeImputer", "OneHotEncoder", "OrdinalEncoder", "TargetEncoder", "LabelEncoder",
    "PCA", "TruncatedSVD", "SelectKBest", "SelectPercentile", "VarianceThreshold",
    "TfidfVectorizer", "CountVectorizer", "KBinsDiscretizer", "PolynomialFeatures",
}
SPLITTERS = {"train_test_split"}


@dataclass
class Call:
    name: str  # dotted as written, e.g. "np.random.seed" or "model.fit"
    line: int
    kwargs: list[str]


@dataclass
class Module:
    path: str
    source: str
    imports: set[str] = field(default_factory=set)  # full dotted names
    calls: list[Call] = field(default_factory=list)
    functions: list[tuple[str, int]] = field(default_factory=list)
    attrs: set[str] = field(default_factory=set)
    parse_error: str | None = None

    @property
    def top_imports(self) -> set[str]:
        return {i.split(".")[0] for i in self.imports}


@dataclass
class PreSplitFit:
    path: str
    fit_line: int
    split_line: int
    preprocessor: str


@dataclass
class CodeIndex:
    modules: dict[str, Module]
    local_names: dict[str, str]  # module basename or dotted path -> file
    pre_split_fits: list[PreSplitFit]
    loc: int

    def local_imports(self, path: str) -> set[str]:
        """Files in this repo that ``path`` imports."""
        out = set()
        for imp in self.modules[path].imports:
            parts = imp.split(".")
            for i in range(len(parts), 0, -1):
                hit = self.local_names.get(".".join(parts[:i]))
                if hit and hit != path:
                    out.add(hit)
                    break
        return out

    def serving_modules(self) -> list[str]:
        out = []
        for p, m in self.modules.items():
            name = Path(p).stem.lower()
            serving = m.top_imports & SERVING_LIBS or re.search(
                r"serv(e|ing)|^app$|^api$|predict", name)
            if serving and "test" not in name:
                out.append(p)
        return out

    def training_modules(self) -> list[str]:
        out = []
        for p, m in self.modules.items():
            if "test" in Path(p).name:
                continue
            fits = any(c.name.endswith((".fit", ".train")) for c in m.calls)
            if fits or re.search(r"train", Path(p).stem.lower()):
                out.append(p)
        return out


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        inner = _dotted(node.func)
        return f"{inner}()" if inner else None
    return None


def _notebook_source(text: str) -> str:
    nb = json.loads(text)
    cells = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        # Drop IPython magics and shell escapes so the cell parses.
        lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))]
        cells.append("\n".join(lines))
    return "\n\n".join(cells)


class _Visitor(ast.NodeVisitor):
    def __init__(self, module: Module):
        self.m = module

    def visit_Import(self, node):
        for a in node.names:
            self.m.imports.add(a.name)

    def visit_ImportFrom(self, node):
        if node.module and node.level == 0:
            self.m.imports.add(node.module)
            for a in node.names:
                self.m.imports.add(f"{node.module}.{a.name}")
        elif node.level:
            for a in node.names:
                self.m.imports.add((node.module + "." if node.module else "") + a.name)
                if node.module:
                    self.m.imports.add(node.module)
        self.generic_visit(node)

    def visit_Call(self, node):
        name = _dotted(node.func)
        if name:
            self.m.calls.append(Call(name, node.lineno, [k.arg for k in node.keywords if k.arg]))
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.m.functions.append((node.name, node.lineno))
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node):
        self.m.attrs.add(node.attr)
        self.generic_visit(node)


def _scopes(tree: ast.Module):
    yield tree.body
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.body


def _pre_split_fits(path: str, tree: ast.Module) -> list[PreSplitFit]:
    """A preprocessor's fit/fit_transform that runs before train_test_split in one scope.

    The classic leak: scale or impute the full dataset, then split. Only statements
    directly in a scope are ordered; a fit nested in a loop or branch still counts.
    """
    findings = []
    for body in _scopes(tree):
        instances: dict[str, str] = {}
        fits: list[tuple[int, str]] = []
        split_line = None
        for stmt in body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                ctor = _dotted(stmt.value.func) or ""
                if ctor.split(".")[-1] in PREPROCESSORS:
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            instances[t.id] = ctor.split(".")[-1]
            for node in ast.walk(stmt):
                if not isinstance(node, ast.Call):
                    continue
                name = _dotted(node.func) or ""
                last = name.split(".")[-1]
                if last in SPLITTERS and split_line is None:
                    split_line = node.lineno
                if last in {"fit", "fit_transform"} and isinstance(node.func, ast.Attribute):
                    recv = node.func.value
                    if isinstance(recv, ast.Name) and recv.id in instances:
                        fits.append((node.lineno, instances[recv.id]))
                    elif isinstance(recv, ast.Call):
                        ctor = (_dotted(recv.func) or "").split(".")[-1]
                        if ctor in PREPROCESSORS:
                            fits.append((node.lineno, ctor))
        if split_line is not None:
            for line, kind in fits:
                if line < split_line:
                    findings.append(PreSplitFit(path, line, split_line, kind))
    return findings


class CodeGatherer(Gatherer):
    name = "code"

    def gather(self, settings, artifacts) -> CodeIndex:
        repo: Repo = artifacts["repo"]
        modules: dict[str, Module] = {}
        pre_split: list[PreSplitFit] = []
        loc = 0
        for f in repo.py_files + repo.notebooks:
            raw = (repo.root / f).read_text(errors="ignore")
            try:
                source = _notebook_source(raw) if f.endswith(".ipynb") else raw
            except json.JSONDecodeError as e:
                modules[f] = Module(f, "", parse_error=str(e))
                continue
            m = Module(f, source)
            loc += sum(1 for ln in source.splitlines() if ln.strip())
            try:
                tree = ast.parse(source)
            except SyntaxError as e:
                m.parse_error = f"{e.msg} (line {e.lineno})"
                modules[f] = m
                continue
            _Visitor(m).visit(tree)
            pre_split += _pre_split_fits(f, tree)
            modules[f] = m

        local_names: dict[str, str] = {}
        for f in repo.py_files:
            p = Path(f).with_suffix("")
            parts = list(p.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts:
                continue
            # Register every suffix so `from pkg.features import x` and
            # `import features` both resolve (src/ layouts, flat scripts).
            for i in range(len(parts)):
                local_names.setdefault(".".join(parts[i:]), f)
        return CodeIndex(modules, local_names, pre_split, loc)
