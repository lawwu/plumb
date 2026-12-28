"""Practice audits: one per ML Test Score test, and one per automatable Rule of ML.

An MLTS practice audit scores the paper's points, not pass/fail:

  0    no evidence the test is done
  0.5  manual: evidence the test is done by hand (a notebook, a doc, code that CI
       never runs), or plumb ran a check that executes it in this audit
  1    automated: the test runs on a repeated basis (a test CI runs, CI config,
       a bot), or plumb runs the check in CI

``[attest]`` in plumb.toml records what plumb cannot see (an A/B readout, a
canary policy in another repo); attested evidence is labelled as such in the
report. Detection is heuristic by design: plumb shows every piece of evidence
it counted so a reviewer can disagree with it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from plumb import rubric
from plumb.audits import evidence as E
from plumb.audits.base import REGISTRY, Audit, Evidence, Product, table
from plumb.gatherers.code import ML_LIBS

ORDER = {"none": 0, "manual": 1, "automated": 2}

SEED_CALLS = ("seed", "manual_seed", "set_seed", "seed_everything", "set_random_seed",
              "manual_seed_all")


@dataclass
class Practice:
    section: str
    n: int
    how: str  # what earns the points, shown in the report
    detectors: list[E.Detector] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)  # plumb checks that execute this test
    informs: list[str] = field(default_factory=list)  # checks that bear on it but don't execute it
    needs_serving: bool = False  # `checks` only execute the test against a serving sample
    custom: Callable[[dict[str, Any]], list[Evidence]] | None = None
    cap_manual: bool = False  # evidence can show the practice exists, not that it repeats


def _infra1(a) -> list[Evidence]:
    """Seeds and pinned dependencies are preconditions; the test itself is a re-run."""
    seeds = E.collect(a, [E.calls(*SEED_CALLS), E.kwarg("random_state"), E.kwarg("seed"),
                          E.code_text(r"['\"](?:seed|random_state|random_seed)['\"]\s*:")])
    out = seeds[:3]
    for f in a["repo"].lockfiles:
        out.append(Evidence(f, "dependencies pinned in a lockfile"))
    out += E.collect(a, [E.files("*.dvc", "dvc.yaml", "dvc.lock")])
    if not (seeds and a["repo"].lockfiles):
        return []  # half the precondition is not the practice
    return out


def _model1(a) -> list[Evidence]:
    out = E.collect(a, [E.files("*model_card*", "*model-card*", "*modelcard*",
                                ".github/pull_request_template.md")])
    for f in a["repo"].codeowners:
        out.append(Evidence(f, "CODEOWNERS makes review of model changes mandatory", True))
    return out


def _monitor1(a) -> list[Evidence]:
    return [Evidence(f, "dependency bot opens PRs on new releases", True)
            for f in a["repo"].dep_bots]


def _shared_feature_code(a) -> list[Evidence]:
    """Rule #32 / MLTS Monitor 3: serving and training import the same feature code."""
    code = a["code"]
    out = []
    serving = code.serving_modules()
    training = [t for t in code.training_modules() if t not in serving]
    for sv in serving:
        shared = code.local_imports(sv) & set().union(*(code.local_imports(t) | {t}
                                                         for t in training)) if training else set()
        if shared:
            out.append(E._ev(a, sv, None, f"serving reuses {', '.join(sorted(shared)[:3])}"))
    return out


def _integration(a) -> list[Evidence]:
    out = E.collect(a, [E.test_functions(r"pipeline|end_to_end|e2e|integration|smoke|train")])
    out += [E._ev(a, t, None, "integration test file") for t in sorted(a["repo"].test_files)
            if "integration" in t or "e2e" in t]
    return out


PRACTICES = [
    # ---- Data and features
    Practice("data", 1, "Declare a schema (pandera, Great Expectations, TFDV) and validate "
             "data against it in a test or pipeline step CI runs.",
             [E.imports("pandera", "great_expectations", "tensorflow_data_validation"),
              E.calls("DataFrameSchema", "infer_schema", "validate_schema", "ExpectationSuite"),
              E.files("*schema*.json", "*schema*.yaml", "*schema*.yml"),
              E.pipeline_role("validate_data", "pipeline step validates data each run")],
             ["schema-conformance"], informs=["pipeline-validates-data"]),
    Practice("data", 2, "Measure each feature's contribution (permutation importance, "
             "ablation, SHAP) and act on it; plumb's feature-minimization check does this.",
             [E.calls("permutation_importance", "SelectFromModel", "RFE", "RFECV",
                      "SequentialFeatureSelector", "BorutaPy"),
              E.imports("shap", "eli5", "boruta"), E.attr("feature_importances_")],
             ["feature-minimization"]),
    Practice("data", 3, "Know what each feature costs (compute, latency, maintenance) and "
             "remove ones that don't pay for themselves.",
             [E.code_text(r"feature[_ ]cost|feature[_ ]latency"),
              E.doc_text(r"feature[_ ]cost|cost of (each|a) feature")],
             ["feature-minimization"], informs=["degenerate-features"]),
    Practice("data", 4, "Write down feature requirements (allowed sources, banned fields, "
             "age limits) and enforce them.",
             [E.files("*feature*allow*", "*feature*deny*", "*feature*block*",
                      "*data_dictionary*", "*data-dictionary*", "*features.md"),
              E.doc_text(r"banned features|feature allow-?list|feature deny-?list")],
             informs=["pii-columns"]),
    Practice("data", 5, "Control access to raw data, anonymize identifiers, keep data out "
             "of the repo.",
             [E.imports("presidio_analyzer", "presidio_anonymizer", "scrubadub"),
              E.code_text(r"anonymi[sz]|pseudonymi[sz]|redact"),
              E.doc_text(r"\bPII\b|anonymi[sz]|data retention|access control")],
             informs=["pii-columns", "data-in-git"]),
    Practice("data", 6, "A feature store or registry, or a documented path that gets a new "
             "feature from idea to production in weeks.",
             [E.imports("feast", "tecton", "hsfs", "featureform", "hopsworks"),
              E.doc_text(r"feature store|adding a (new )?feature")]),
    Practice("data", 7, "Unit-test feature and preprocessing code.",
             [E.tests_importing(r"feature|preprocess|transform|clean|encod|prep")]),
    # ---- Building the model
    Practice("model", 1, "Model configs live in version control with mandatory review "
             "(CODEOWNERS) and a model card.",
             custom=_model1),
    Practice("model", 2, "Show offline metrics track online ones, e.g. an A/B test or "
             "shadow comparison. Usually attested: plumb cannot see production.",
             [E.code_text(r"online[_ ]metric|shadow[_ ]mode|a/b[_ ]test|interleav"),
              E.doc_text(r"online metric|a/b test|shadow (mode|traffic)|offline.{0,20}online")]),
    Practice("model", 3, "Tune hyperparameters systematically (grid, random, Bayesian).",
             [E.calls("GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
                      "HalvingRandomSearchCV", "BayesSearchCV", "create_study", "Tuner",
                      "fmin"),
              E.imports("optuna", "hyperopt", "ray.tune", "keras_tuner", "skopt")]),
    Practice("model", 4, "Measure how fast quality decays with model age (backtests, "
             "time-sliced evaluation) and retrain on that schedule.",
             [E.calls("TimeSeriesSplit"), E.code_text(r"staleness|backtest|walk[_-]?forward"),
              E.ci_text(r"^\s*-?\s*cron\s*:")],
             ["staleness-curve"], informs=["temporal-split"]),
    Practice("model", 5, "Compare against a trivial and a simple baseline every time.",
             [E.calls("DummyClassifier", "DummyRegressor"),
              E.code_text(r"\bbaseline\b", exclude_tests=False)],
             ["beats-baselines"]),
    Practice("model", 6, "Evaluate quality on important slices of the data.",
             [E.calls("MetricFrame"), E.code_text(r"\bslic(e|es|ing)\b.*(score|metric|auc)")],
             ["slice-quality"]),
    Practice("model", 7, "Test for fairness and inclusion across sensitive groups.",
             [E.imports("fairlearn", "aif360", "aequitas")],
             ["fairness-gap"]),
    # ---- Pipeline and release
    Practice("infra", 1, "Seed every source of randomness and pin dependencies, then prove "
             "it: train twice and compare. plumb's training-reproducible check does the "
             "re-run.",
             custom=_infra1, checks=["training-reproducible"],
             informs=["pipeline-pinned-images"], cap_manual=True),
    Practice("infra", 2, "Unit-test model code: shapes, a step that lowers loss, "
             "save/load round trips.",
             [E.tests_importing(r"model|train|estimator|network|net\b|predict")]),
    Practice("infra", 3, "Run the whole pipeline end to end on a small sample in a test.",
             custom=_integration),
    Practice("infra", 4, "Gate export on quality: fail the pipeline if the new model "
             "misses a threshold. plumb audit --budget in CI is one such gate.",
             [E.code_text(r"(assert|if)\s[^\n]*(auc|accuracy|f1|rmse|mae|r2|score|metric)"
                          r"[^\n]*[<>]=?", exclude_tests=True),
              E.ci_text(r"plumb\s+audit[^\n]*--budget"), E.pipeline_gates()],
             informs=["beats-baselines", "model-delta", "pipeline-gates-deploy"]),
    Practice("infra", 5, "Make the model inspectable: explanations, single-example "
             "debugging, a loadable artifact.",
             [E.imports("shap", "lime", "eli5", "captum", "interpret", "dtreeviz"),
              E.calls("plot_tree", "export_text", "export_graphviz")],
             informs=["model-loads"]),
    Practice("infra", 6, "Canary new models on a slice of traffic before full rollout. "
             "Usually configured outside the repo; attest it.",
             [E.doc_text(r"canary|traffic[_ -]?split|progressive rollout"),
              E.code_text(r"canary|traffic[_ -]?split")]),
    Practice("infra", 7, "Version served models and practise rolling back.",
             [E.calls("register_model", "transition_model_version_stage",
                      "set_registered_model_alias"),
              E.code_text(r"rollback|roll back|model[_ ]version"),
              E.doc_text(r"rollback|roll back|model registry")]),
    # ---- Watching it live
    Practice("monitor", 1, "Get notified when dependencies change (Dependabot, Renovate).",
             custom=_monitor1),
    Practice("monitor", 2, "Validate live inputs against the schema, in the serving path or "
             "a monitor.",
             [E.imports("pandera", "great_expectations", "evidently", "whylogs", "nannyml",
                        "deepchecks", "alibi_detect", exclude_tests=True)],
             ["schema-conformance"], needs_serving=True),
    Practice("monitor", 3, "Compute serving features with the training code and compare "
             "their distributions (Rules #32 and #37).",
             custom=_shared_feature_code, checks=["feature-drift"], needs_serving=True),
    Practice("monitor", 4, "Alert when the serving model is older than its staleness "
             "budget; retrain on a schedule.",
             [E.ci_text(r"^\s*-?\s*cron\s*:"), E.code_text(r"model[_ ]age|max[_ ]age|freshness"),
              E.schedules(),
              E.doc_text(r"model age|retrain(ing)? (schedule|cadence)")]),
    Practice("monitor", 5, "Check for NaN and infinite values in training and serving.",
             [E.calls("isfinite", "isnan", "isinf", "assert_all_finite", "clip_grad_norm_",
                      "check_numerics", "detect_anomaly")],
             ["finite-predictions"]),
    Practice("monitor", 6, "Track training time, serving latency and throughput over "
             "versions.",
             [E.imports("pytest_benchmark", "prometheus_client", "asv"),
              E.code_text(r"latency|p99|throughput", exclude_tests=True)],
             informs=["prediction-latency"]),
    Practice("monitor", 7, "Track prediction quality on served data and compare each model "
             "with the one it replaces.",
             [E.imports("evidently", "nannyml", "whylogs", "alibi_detect"),
              E.code_text(r"champion|challenger|previous[_ ]model")],
             ["model-delta"]),
]


def _practice_run(p: Practice):
    pid = rubric.mlts_id(p.section, p.n)

    def run(a, s) -> Product:
        att = s.attest.get(pid)
        if att and att.get("level") == "n/a":
            return Product(None, "notApplicable", level="n/a",
                           explanation=att.get("reason", "attested not applicable"))
        ev = (p.custom(a) if p.custom else []) + E.collect(a, p.detectors)
        level = "none"
        if ev:
            level = "automated" if any(e.automated for e in ev) else "manual"
            if p.cap_manual:
                level = "manual"
        if att:
            ev.insert(0, Evidence("plumb.toml [attest]", att.get("evidence", "attested"),
                                  att["level"] == "automated"))
            if ORDER[att["level"]] > ORDER[level]:
                level = att["level"]

        warnings = []
        checks: dict[str, Product] = a.get("__checks__", {})
        def ran_ok(ids):
            return [c for c in ids if c in checks
                    and checks[c].mode not in ("notApplicable", "error", "ignored")]

        executes = ran_ok(p.checks)
        if p.needs_serving and s.data.serving is None:
            executes = []
        ran = ran_ok(dict.fromkeys(p.checks + p.informs))
        if executes and s.credit_own_checks:
            via_ci = a["repo"].ci_runs.get("plumb", False)
            for c in executes:
                ev.append(Evidence(f"plumb check · {c}", checks[c].display or "executed",
                                   via_ci))
            mine = "automated" if via_ci else "manual"
            if ORDER[mine] > ORDER[level]:
                level = mine
        for c in ran:
            sc = checks[c].score
            if sc is not None and sc < 0.9:
                warnings.append(f"plumb measured a problem: {REGISTRY[c].failure_title or c}")

        label = {"none": "Not in place", "manual": "Manual (½ point)",
                 "automated": "Automated (1 point)"}[level]
        if warnings:
            # Points score that the test runs (the paper); the row must still say it fails.
            label += f" · ▲ plumb measured a problem ({len(warnings)})"
        items = [{"where": e.where, "what": e.what,
                  "kind": "automated" if e.automated else "manual"} for e in ev[:12]]
        return Product(
            rubric.POINTS[level], "numeric", label,
            table([("where", "Evidence"), ("what", "What"), ("kind", "Counts as")], items)
            if items else None,
            evidence=ev, level=level, warnings=warnings,
        )
    return run


def _register_practices():
    for p in PRACTICES:
        pid = rubric.mlts_id(p.section, p.n)
        REGISTRY[pid] = Audit(
            id=pid,
            title=f"{p.section.title()} {p.n} · {rubric.mlts_title(p.section, p.n)}",
            description=p.how,
            requires=["repo", "code"],
            run=_practice_run(p),
            kind="practice",
            refs=[pid] + [f"check:{c}" for c in dict.fromkeys(p.checks + p.informs)],
        )


_register_practices()


# ------------------------------------------------------------- Rules of ML


@dataclass
class Rule:
    n: int
    how: str
    detect: Callable[[dict[str, Any], Any], list[Evidence]]
    applies: Callable[[dict[str, Any]], bool] = lambda a: True


def _rule2(a, s):
    ev = E.collect(a, [E.calls("log_metric", "log_metrics", "add_scalar"),
                       E.code_text(r"wandb\.log\(")])
    if s.model.metric:
        ev.insert(0, Evidence("plumb.toml [model] metric", f"primary metric: {s.model.metric}"))
    return ev


def _rule5(a, s):
    code = a["code"]
    out = []
    for t in sorted(a["repo"].test_files):
        m = code.modules.get(t)
        if m and code.local_imports(t) and not (m.top_imports & ML_LIBS):
            out.append(E._ev(a, t, None, "tests local code without importing an ML library"))
    return out


def _rule9(a, s):
    gate = E.collect(a, [
        E.code_text(r"(assert|if)\s[^\n]*(auc|accuracy|f1|rmse|mae|r2|score|metric)[^\n]*[<>]=?",
                    exclude_tests=True),
        E.ci_text(r"plumb\s+audit[^\n]*--budget")])
    pipeline_gate = E.collect(a, [E.pipeline_gates()])
    if pipeline_gate or any("plumb" in e.what for e in gate):
        return pipeline_gate + gate
    saves = E.collect(a, [E.calls("dump", "save_model", "log_model", "save", "save_pretrained",
                                  "export")])
    return gate if saves else []


def _rule11(a, s):
    ev = E.collect(a, [E.files("*data_dictionary*", "*data-dictionary*", "*features.md",
                               "*feature_docs*", "docs/features*")])
    for f in a["repo"].codeowners:
        ev.append(Evidence(f, "CODEOWNERS assigns owners"))
    return ev if any("CODEOWNERS" not in e.where for e in ev) else []


def _rule29(a, s):
    code = a["code"]
    out = []
    for sv in code.serving_modules():
        m = code.modules[sv]
        hit = re.search(r"log[^\n]*(feature|payload|request|input)", m.source, re.IGNORECASE)
        if hit:
            out.append(E._ev(a, sv, m.source.count("\n", 0, hit.start()) + 1,
                             "logs serving inputs"))
    return out


def _has_serving(a) -> bool:
    return bool(a["code"].serving_modules())


RULES = [
    Rule(2, "Declare the metric that matters before modelling, and log it every run.", _rule2),
    Rule(5, "Tests that exercise data loading and plumbing without the model.", _rule5),
    Rule(9, "Check quality before writing the model artifact, not after deploying it.", _rule9),
    Rule(11, "Document each feature column and give it an owner.", _rule11),
    Rule(29, "Log the features the serving path actually used, for training reuse.",
         _rule29, _has_serving),
    Rule(32, "Serving imports the same feature code training uses.",
         lambda a, s: _shared_feature_code(a), _has_serving),
]


def _rule_run(r: Rule):
    def run(a, s) -> Product:
        att = s.attest.get(f"rule-{r.n}")
        if att and att.get("level") == "n/a":
            return Product(None, "notApplicable", explanation=att.get("reason", "attested"))
        if not r.applies(a):
            return Product(None, "notApplicable", explanation="no serving code found")
        ev = r.detect(a, s)
        if att:
            ev.insert(0, Evidence("plumb.toml [attest]", att.get("evidence", "attested")))
        items = [{"where": e.where, "what": e.what} for e in ev[:10]]
        return Product(1.0 if ev else 0.0, "binary", "" if ev else "no evidence found",
                       table([("where", "Evidence"), ("what", "What")], items) if items else None,
                       evidence=ev)
    return run


for _r in RULES:
    REGISTRY[f"rule-{_r.n}"] = Audit(
        id=f"rule-{_r.n}", title=f"Rule #{_r.n} · {rubric.RULES[_r.n]}", description=_r.how,
        requires=["repo", "code"], run=_rule_run(_r), kind="rule", refs=[f"rule-{_r.n}"],
        failure_title=f"Rule #{_r.n} · {rubric.RULES[_r.n]}",
    )
