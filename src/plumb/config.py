"""Load a target project's plumb.toml (and optional separate budget file).

Everything is optional. With no plumb.toml, plumb audits the repo statically
(code, CI, tests, docs) and marks the data and model checks not applicable.

    [data]
    train = "data/train.csv"        # csv, parquet or feather
    test = "data/test.csv"
    serving = "data/serving.csv"    # optional: a sample of live inputs (Rule #37)
    label = "churned"
    time_column = "signup_date"     # enables the temporal-split and staleness checks
    id_columns = ["customer_id"]    # what a row is about; with the time column, what tells two
                                    # rows with the same values apart from a copy
    weight = "sample_weight"        # how many rows each row stands for: used in training and scores
    features = []                   # default: every column but label, time and ids
    slices = ["region", "plan"]     # MLTS Model 6
    sensitive = ["age_band"]        # MLTS Model 7

    [model]
    path = "models/model.joblib"    # scikit-learn estimator or Pipeline (joblib/pickle),
                                    # XGBoost (.json/.ubj or pickle), LightGBM (.txt or pickle)
    framework = "xgboost"           # optional: read the file as this (sklearn/xgboost/lightgbm)
    params = { eta = 0.05 }         # optional: training parameters for refitting a native booster
    previous = "models/prev.joblib" # optional: Rule #24, MLTS Monitor 7
    metric = "roc_auc"              # roc_auc, accuracy, f1, r2, rmse, mae
    refit = true                    # allow refits (determinism, feature minimization)
    explain = true                  # check the model's SHAP importance (default: when the project
                                    # imports shap, lime, eli5, captum or interpret)
    alert_budget = 0.01             # optional: the share of rows someone can follow up. Recall and
                                    # lift are shown there, and SHAP explains the rows it flags
    refit_jobs = 4                  # optional: refits at a time (default: up to 4; 1 = in turn)

    [checks]
    ignore = ["MLR301"]             # checks not to run, by ID or name (`plumb checks` lists them)

    [pipeline]                      # Vertex AI / Kubeflow pipelines (optional)
    spec = ["pipelines/train.yaml"] # compiled KFP specs; any in the repo are found anyway
    compile = ["src/pipe.py:train"] # or compile pipeline functions (runs the project's code)
    python = ".venv/bin/python"     # interpreter with kfp for compiling (default: .venv)

    [research]                      # the `plumb research` experiment loop (optional)
    build = "src/train.py:build_model"  # function returning an unfitted model
    edit = ["src/train.py"]         # the only files an experiment may change
    folds = 5                       # validation folds, all inside train
    seconds = 300                   # time limit for one experiment
    experiments = 50                # stop after this many
    min_gain = 0.0                  # smallest gain worth keeping, in metric units
    simpler_loss = 0.001            # how much a smaller model may lose and still be kept

    [attest]                        # for tests plumb cannot see from the repo
    "mlts-model-2" = { level = "manual", evidence = "docs/ab-test-2026-10.md" }
    "mlts-infra-6" = { level = "n/a", reason = "batch scoring only, no live serving" }

    [budget]                        # CI gate; or put this in a separate file
    min = { ml_test_score = 1.0, health = 0.8 }
    audits = { "train-test-overlap" = "error", "single-feature-leakage" = "error" }
    tolerances = { feature_drop = 0.005, slice_gap = 0.05 }
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plumb import rubric

# Defaults for every threshold a check uses. A budget's [tolerances] overrides them.
DEFAULT_TOLERANCES: dict[str, float | None] = {
    # feature-minimization: a feature is removable if neutralizing it costs at most
    # this much of the primary metric (absolute, e.g. 0.005 AUC).
    "feature_drop": 0.005,
    # slice-quality / fairness-gap: flag groups this far below the overall metric.
    "slice_gap": 0.05,
    # single-feature-leakage: one feature alone reaching this AUC (or R^2) is suspect.
    "leakage_score": 0.95,
    # drift: two-sample KS statistic (numeric) or total variation distance
    # (categorical) above which a feature counts as shifted.
    "drift_stat": 0.1,
    # drift: the check fails when more than this share of features shift.
    "drift_share": 0.2,
    # train-test-overlap: share of test rows that are copies of a train row.
    "overlap_max": 0.01,
    # schema-conformance: share of a column's test values allowed outside the schema.
    "schema_violation_max": 0.01,
    # null-rate-shift: change in a column's null rate, in absolute terms.
    "null_shift_max": 0.05,
    # beats-baselines: the simple model may beat yours by no more than this.
    "simpler_model_margin": 0.0,
    # training-reproducible: refit metric may differ from the artifact's by this.
    "repro_metric_tol": 0.01,
    # related-features: features that predict each other this well (R^2) count as one.
    "related_features": 0.8,
    # explanation-stability: importance may grow or shrink this many times over on a refit.
    "explanation_change": 2.0,
    # row-reasons: at least this share of rows keep their top reason on a refit.
    "reason_kept": 0.8,
    # bad-dates: name a date if a test quarter without it has this much less error.
    "date_effect": 0.05,
    # overfitting: train may score this much better than test, as a share of the test score.
    "overfit_gap": 0.1,
    # slower-than-baseline: how many times as long as the linear model is slow.
    "slowdown": 2.0,
    # correlated-features: rank correlation at which two features move together.
    "correlation": 0.9,
    # model-delta: the new model may be worse than the previous one by this.
    "regression_tol": 0.005,
    # prediction-latency: fail above this many ms per row (None: informative only).
    "latency_ms_per_row": None,
    # lint: data-science lint findings per 1,000 lines that scores zero.
    "lint_per_kloc_zero": 20.0,
}


@dataclass
class DataConfig:
    train: Path | None = None
    test: Path | None = None
    serving: Path | None = None
    label: str | None = None
    time_column: str | None = None
    id_columns: list[str] = field(default_factory=list)
    weight: str | None = None
    features: list[str] = field(default_factory=list)
    slices: list[str] = field(default_factory=list)
    sensitive: list[str] = field(default_factory=list)

    @property
    def configured(self) -> bool:
        return bool(self.train and self.test and self.label)

    @property
    def not_features(self) -> set[str | None]:
        return {self.label, self.time_column, self.weight, *self.id_columns}


@dataclass
class ModelConfig:
    path: Path | None = None
    previous: Path | None = None
    metric: str | None = None
    framework: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    refit: bool = True
    explain: bool | None = None  # None: only if the project imports an explainer
    alert_budget: float | None = None  # the share of rows someone can follow up
    max_refits: int = 40
    refit_jobs: int | None = None  # refits at a time; None picks from the core count
    max_rows: int = 50_000

    @property
    def configured(self) -> bool:
        return self.path is not None


@dataclass
class PipelineConfig:
    spec: list[Path] = field(default_factory=list)
    compile: list[str] = field(default_factory=list)
    python: str | None = None


@dataclass
class ResearchConfig:
    build: str | None = None
    edit: list[str] = field(default_factory=list)
    folds: int = 5
    seconds: float = 300
    experiments: int = 50
    min_gain: float = 0.0
    simpler_loss: float = 0.001


@dataclass
class Budget:
    min: dict[str, float] = field(default_factory=dict)
    audits: dict[str, str] = field(default_factory=dict)
    tolerances: dict[str, float | None] = field(default_factory=dict)

    @property
    def has_assertions(self) -> bool:
        return bool(self.min or self.audits)


@dataclass
class Settings:
    root: Path
    config_path: Path | None
    data: DataConfig
    model: ModelConfig
    pipeline: PipelineConfig
    attest: dict[str, dict[str, Any]]
    budget: Budget
    credit_own_checks: bool = True
    research: ResearchConfig = field(default_factory=ResearchConfig)
    answers: dict[str, dict[str, Any]] = field(default_factory=dict)  # ml-review.toml
    ignore: frozenset[str] = frozenset()  # names of checks that are turned off

    def tol(self, key: str) -> Any:
        if key in self.budget.tolerances:
            return self.budget.tolerances[key]
        return DEFAULT_TOLERANCES[key]

    @property
    def tolerances(self) -> dict[str, Any]:
        return {k: self.tol(k) for k in DEFAULT_TOLERANCES}


def _jobs(value: Any) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"[model] refit_jobs must be a whole number of 1 or more, got {value!r}")
    return value


def _alert_budget(value: Any) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1:
        raise ValueError("[model] alert_budget is a share of rows, more than 0 and less than 1 "
                         f"(0.01 for 1%), got {value!r}")
    return float(value)


def _research(raw: dict[str, Any]) -> ResearchConfig:
    unknown = set(raw) - set(ResearchConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown [research] setting(s): {sorted(unknown)}")
    cfg = ResearchConfig(**raw)
    if cfg.build is not None and not re.fullmatch(r"[^:]+\.py:[A-Za-z_]\w*", str(cfg.build)):
        raise ValueError(f'[research] build must look like "src/train.py:build_model", '
                         f"got {cfg.build!r}")
    if not isinstance(cfg.edit, list) or not all(isinstance(f, str) for f in cfg.edit):
        raise ValueError("[research] edit must be a list of file paths")
    for key, low in (("folds", 2), ("experiments", 1)):
        value = getattr(cfg, key)
        if not isinstance(value, int) or isinstance(value, bool) or value < low:
            raise ValueError(f"[research] {key} must be a whole number of {low} or more, "
                             f"got {value!r}")
    for key in ("seconds", "min_gain", "simpler_loss"):
        value = getattr(cfg, key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"[research] {key} must be a number of 0 or more, got {value!r}")
    if cfg.seconds == 0:
        raise ValueError("[research] seconds must be more than 0")
    return cfg


def _path(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else (root / p)


def _budget(raw: dict[str, Any]) -> Budget:
    unknown = set(raw.get("tolerances", {})) - set(DEFAULT_TOLERANCES)
    if unknown:
        raise ValueError(f"unknown tolerance(s) in budget: {sorted(unknown)}")
    levels = set(raw.get("audits", {}).values()) - {"error", "warn", "off"}
    if levels:
        raise ValueError(f"audit assertion levels must be error/warn/off, got {sorted(levels)}")
    return Budget(
        min={k: float(v) for k, v in raw.get("min", {}).items()},
        # An assertion can name a check by its ID too.
        audits={rubric.CHECKS[k.upper()]["name"] if k.upper() in rubric.CHECKS else k: v
                for k, v in raw.get("audits", {}).items()},
        tolerances=dict(raw.get("tolerances", {})),
    )


def _ignored(raw: dict[str, Any], more: Iterable[str], budget: Budget) -> frozenset[str]:
    if unknown := set(raw) - {"ignore"}:
        raise ValueError(f"unknown [checks] setting(s): {sorted(unknown)}")
    listed = raw.get("ignore", [])
    if not isinstance(listed, list) or not all(isinstance(c, str) for c in listed):
        raise ValueError('[checks] ignore must be a list of check IDs, like ["MLR301"]')
    ignore = frozenset(rubric.check_name(c) for c in [*listed, *more])
    # Otherwise a line in one file could quietly switch off a gate in another.
    both = [c for c in sorted(ignore) if budget.audits.get(c, "off") != "off"]
    if both:
        raise ValueError(f"the budget asserts {', '.join(both)}, which is also ignored. "
                         "Take it out of one of them")
    return ignore


def load(root: Path, config: Path | None = None, budget: Path | None = None,
         ignore: Iterable[str] = ()) -> Settings:
    from plumb import review  # review needs Settings from here

    root = root.resolve()
    if config is None and (root / "plumb.toml").exists():
        config = root / "plumb.toml"
    raw: dict[str, Any] = {}
    if config is not None:
        raw = tomllib.loads(Path(config).read_text())

    d = raw.get("data", {})
    data = DataConfig(
        train=_path(root, d.get("train")),
        test=_path(root, d.get("test")),
        serving=_path(root, d.get("serving")),
        label=d.get("label"),
        time_column=d.get("time_column"),
        id_columns=list(d.get("id_columns", [])),
        weight=d.get("weight"),
        features=list(d.get("features", [])),
        slices=list(d.get("slices", [])),
        sensitive=list(d.get("sensitive", [])),
    )
    if data.weight and data.weight in {data.label, data.time_column, *data.features}:
        raise ValueError(f"[data] weight {data.weight!r} can't also be the label, the time column "
                         "or a feature")
    m = raw.get("model", {})
    model = ModelConfig(
        path=_path(root, m.get("path")),
        previous=_path(root, m.get("previous")),
        metric=m.get("metric"),
        framework=m.get("framework"),
        params=dict(m.get("params", {})),
        refit=bool(m.get("refit", True)),
        explain=m.get("explain"),
        alert_budget=_alert_budget(m.get("alert_budget")),
        max_refits=int(m.get("max_refits", 40)),
        refit_jobs=_jobs(m.get("refit_jobs")),
        max_rows=int(m.get("max_rows", 50_000)),
    )

    if model.explain not in (None, True, False):
        raise ValueError(f"[model] explain must be true or false, got {model.explain!r}")
    if model.framework not in (None, "sklearn", "xgboost", "lightgbm"):
        raise ValueError(f"[model] framework must be sklearn, xgboost or lightgbm, "
                         f"got {model.framework!r}")

    pl = raw.get("pipeline", {})
    pipeline = PipelineConfig(
        spec=[p for x in pl.get("spec", []) if (p := _path(root, x))],
        compile=list(pl.get("compile", [])),
        python=pl.get("python"),
    )

    budget_raw = raw.get("budget", {})
    if budget is not None:
        budget_raw = tomllib.loads(Path(budget).read_text())
        budget_raw = budget_raw.get("budget", budget_raw)

    attest = raw.get("attest", {})
    for key, value in attest.items():
        if value.get("level") not in {"manual", "automated", "n/a"}:
            raise ValueError(f"[attest] {key}: level must be manual, automated or n/a")

    asserted = _budget(budget_raw)
    return Settings(
        root=root,
        config_path=Path(config).resolve() if config else None,
        data=data,
        model=model,
        pipeline=pipeline,
        attest=attest,
        budget=asserted,
        credit_own_checks=bool(raw.get("plumb", {}).get("credit_own_checks", True)),
        research=_research(raw.get("research", {})),
        answers=review.load(root),
        ignore=_ignored(raw.get("checks", {}), ignore, asserted),
    )
