# plumb

A [Lighthouse](https://github.com/GoogleChrome/lighthouse)-style auditor for machine
learning projects. Point it at a repo, and optionally at the repo's data and model, and
it produces an HTML, JSON and Markdown report and a CI gate. The report is scored on two
published rubrics:

- **The ML Test Score** (Breck, Cai, Nielsen, Salib, Sculley, *The ML Test Score: A Rubric
  for ML Production Readiness and Technical Debt Reduction*, IEEE Big Data 2017). The
  paper's 28 tests, its scoring (½ point for a test done by hand, 1 for an automated one;
  the final score is the **minimum** of the four sections) and its bands, in our own words.
- **[Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)**
  (Zinkevich). plumb checks 14 of the 43 rules. `plumb rubric` lists those, the ones
  plumb doesn't check yet, and the ones only a person can judge.

```bash
uv run plumb audit path/to/project                       # writes path/to/project/.plumb/
uv run plumb audit . --budget plumb-budget.toml          # exits 1 if the budget fails
uv run plumb rubric                                      # print both rubrics
uv run plumb checks                                      # list every check by its ID
uv run plumb checks MLR201                               # what one means, and what to do
uv run plumb init .                                      # starter plumb.toml
uv run plumb research start                              # an experiment loop for an agent (below)
```

## How it maps onto Lighthouse

| Lighthouse | plumb |
| --- | --- |
| Gatherers collect artifacts from the page | `gatherers/`: **repo** (files, CI, docs, lockfiles), **git** (what is tracked), **code** (AST of `.py` and notebook cells), **lint** (ruff), **data** (train/test/serving), **model** (scores, refits) |
| Audits are pure functions of artifacts | `audits/`: **checks** that measure (leakage, drift, baselines, slices…), **practice** audits (one per ML Test Score test) and **rule** audits |
| Score display modes: binary, numeric, manual, informative, notApplicable, error | Same six. A failing gatherer turns only the audits that need it into errors |
| `default-config.js`: categories made of weighted audit refs | `categories.py`: four ML Test Score categories (gauge = points out of 7), Rules of ML, and Data & Model Health |
| LHR JSON + report renderer | `report.json`, a self-contained `report.html` (light/dark, JSON embedded), `report.md` for PR comments |
| Lighthouse CI assertions and budgets | `[budget]`: minimum category scores, `ml_test_score`, per-audit `error`/`warn`, and the tolerances every check uses |

## Where the rules live

Both rubrics are data, kept in a separate repo, [ml-rules](https://github.com/lawwu/ml-rules). It holds the
published rules, and our own rules on top: one per idea, with a weight and every published rule that
says it. plumb ships a copy in `src/plumb/ml-rules.json`, and `RULE_CHECKS` in `categories.py`
says which rule each scored check tests. Two checks of the same rule share its weight. ml-rules
also holds the checks' IDs and what each one finds. The code, the thresholds, the advice and the
Data & Model Health weights stay in plumb.

To change a rule, edit it in `ml-rules`, raise the version there and export a new copy:

```bash
../ml-rules/ml_rules.py export src/plumb/ml-rules.json
```

Every report prints the version it used, so you can tell a score that moved because the rules
changed from one that moved because the project did.

## The report

`report.html` opens with **What to do**: every failing check as one action, most important first.

1. **Fix first:** problems that make the model's scores untrustworthy, such as leakage.
2. **Not checked:** what plumb couldn't measure, and what to add or fix so that it can.
3. **Fix before release:** problems that can hurt people, or let a bad model through.
4. **Worth improving:** the rest, folded away.

Each action says what plumb found and what to do, with a figure where there is something to
measure. Scores and every check's evidence come after. `report.md` and the terminal show the same
list, and `report.json` has it under `actions` for a coding agent to work through. The order and
the advice are in `src/plumb/actions.py`.

The figures follow the approach of the
[html-explainer](https://github.com/lawwu/skills/tree/main/plugins/lawwu-skills/skills/html-explainer)
skill. plumb draws them itself, so making a report needs no network and no AI model.

## What it reuses

ruff (with the pandas-vet `PD` and NumPy `NPY` rule sets added), scikit-learn (scorers,
Dummy baselines, `permutation_importance`, `clone` for refits), scipy (two-sample KS for
drift), pandas and pyarrow (loading data). There are no rubric-specific dependencies.

## Large datasets

plumb reads data files one column at a time, so an audit needs memory for the largest column
and a few numbers per row, not for the whole table. Parquet is the better format for large
files: a CSV can't be read by column, so plumb first copies it to temporary Parquet files,
which takes some time and disk space. The checks for duplicates, overlap, ranges and missing
values read every row. The models see a random sample of each file, up to `[model] max_rows`
rows (50,000 by default). `plumb research` is the exception: it trains on all of train, so
it loads the whole file.

## Models it can audit

| Model | How plumb loads it | Refits use |
| --- | --- | --- |
| scikit-learn estimator or Pipeline | joblib or pickle | `clone` |
| `XGBClassifier`, `XGBRegressor`, `LGBMClassifier`, `LGBMRegressor` | joblib or pickle | `clone` |
| `lightgbm.Booster` | `save_model` `.txt` file, or pickled | the parameters the model file stores |
| `xgboost.Booster` | pickled | the parameters the pickle stores |
| `xgboost.Booster` | `save_model` `.json`, `.ubj` or `.bst` file | `[model] params`, else XGBoost's defaults (with a warning) |

Install the optional libraries with `pip install 'plumb[xgboost]'`, `plumb[lightgbm]` or
`plumb[boosting]`. `plumb.adapters` wraps the native boosters so they act like
scikit-learn estimators. Both libraries take categorical features only as the pandas
`category` type, so for their models plumb converts text columns to categories first,
with the categories fixed from the training data.

```toml
[model]
path = "models/model.json"
framework = "xgboost"        # optional; by default the extension decides
params = { eta = 0.05, max_depth = 4, seed = 0 }  # refit parameters for a .json booster
```

`.bst` is the file name Vertex AI's prebuilt XGBoost serving container expects, so it
reads as an XGBoost model file. XGBoost guesses its format from the contents; a `.bst`
written in XGBoost's old binary format may need re-saving as `.json` first.

A native classifier's labels must be the codes it was trained on (0, 1, …), since the
booster has no record of the original labels. Ranking and survival objectives are not
supported: there is no classification or regression metric to score them with.

## Sampled data and weights

If you kept 1 in 25 negatives, name a column that says how many rows each row stands for:
25 for a negative, 1 for a positive.

```toml
[data]
weight = "sample_weight"
```

plumb keeps the column out of the features and uses it in every refit, score, slice, baseline and
drift statistic, and in `plumb research`. Without it, a test set sampled this way makes average
precision look several times better than it is. ROC AUC doesn't change when a whole class is
reweighted.

- **Test data that wasn't sampled** can leave the column out. Each test row then counts once, and the
  report says so. Serving data works the same way, without the note.
- **A model that takes no `sample_weight` when it trains** can't be refitted this way, and the report
  says which checks that stopped. Its scores are still weighted. In a scikit-learn Pipeline, the
  weights go to the last step.
- **Don't weight twice.** Leave out `scale_pos_weight` if it makes up for the same sampling.
- Counts of rows, such as duplicates and train/test overlap, aren't weighted.

## The checks

Every check has an ID, such as `MLR201`, that never changes. It is in the terminal, all three
reports and [a page that explains each one](https://github.com/lawwu/ml-rules/blob/main/CHECKS.md).
The first digit is the kind: 1 data, 2 a fair test, 3 building the model, 4 judging the result,
5 live use, 6 explaining the model. The practice audits keep the numbers their papers gave them.

To turn a check off, list it in `plumb.toml`, or for one run use `--ignore MLR301,MLR310`:

```toml
[checks]
ignore = [
    "MLR301",  # a random forest: the gap on its own training rows means nothing
]
```

The report lists what was turned off. `[budget.audits]` takes IDs too, and plumb stops with an error
if the budget asserts a check that is ignored.

| Check | What it measures | ML Test Score / Rule |
| --- | --- | --- |
| train-test-overlap | test rows that are copies of train rows: the same features, `id_columns` and `time_column` | leakage |
| single-feature-leakage | a depth-3 tree on each feature alone; one that nearly solves the task is suspect | leakage |
| preprocessing-before-split | a scaler, imputer or encoder fit earlier in a scope than `train_test_split` (from the AST) | leakage |
| temporal-split | the test period starts after training ends | Rule #33 |
| schema-conformance | test or serving data against a schema inferred from train | Data 1, Monitor 2 |
| feature-drift | KS (numeric) or total variation distance (categorical), train vs serving or test | Rule #37, Monitor 3 |
| null-rate-shift | null rates that moved | Rule #10 |
| pii-columns, data-in-git | personal-data-like columns; data or model files committed | Data 4, Data 5 |
| beats-baselines | your model against a Dummy and a linear model on the same split | Model 5, Rules #1, #14 |
| alert-budget | recall, precision and lift for the highest-scored rows (below) | — |
| slice-quality, fairness-gap | metric per group of the configured slice and sensitive columns, with a 95% range and its train rows | Model 6, Model 7 |
| **feature-minimization** | the smallest feature set within a tolerance of the full model (below) | Data 2, Data 3, Rule #22 |
| training-reproducible | two refits give identical predictions; a refit matches the artifact | Infra 1 |
| related-features, explanation-stability | features that share their SHAP credit; whether importance survives retraining (below) | ml-rules |
| row-reasons | whether a single row's top reason survives retraining (below) | ml-rules |
| finite-predictions, prediction-latency, staleness-curve | NaN and infinity; ms per row; metric by test quarter | Monitor 5, Monitor 6, Model 4 |
| bad-dates, time-or-overfitting | single dates that drag the score down; how much of the loss on test is overfitting and how much is time (below) | Model 4 |
| model-delta | metric and disagreement against `[model] previous` | Rule #24, Monitor 7 |
| ds-lint | ruff findings per 1,000 lines | — |
| pipeline-validates-data | a data-validation step runs upstream of every training step | Data 1 |
| pipeline-gates-deploy | every upload and deploy step sits inside a `dsl.If` that reads an evaluation step | Infra 4, Rule #9 |
| pipeline-pinned-images | step container images pinned by digest (1), version tag (½) or floating (0) | Infra 1 |
| pipeline-caching | which training, validation and evaluation steps reuse cached results (informative) | — |

### How the model fits and was set up

These look for what [skore's automated
checks](https://docs.skore.probabl.ai/stable/user_guide/automated_checks.html) look for, with plumb's
own code. They have weight 0: they are shown and never change a score. To make one count, assert it in
`[budget.audits]`.

| ID | Check | Fails when | skore |
| --- | --- | --- | --- |
| MLR301 | overfitting | the score on train beats the one on test by over `overfit_gap` (10%) | SKD001 |
| MLR302 | underfitting | the model is no better than a dummy, on train and on test | SKD002 |
| MLR304 | strong-baseline | gradient boosting with default settings scores clearly better | SKD009 |
| MLR305 | slower-than-baseline | it takes `slowdown` (2) times as long as a linear model, and a second more, for no better score | SKD010 |
| MLR307 | correlated-features | two features have a rank correlation of `correlation` (0.9) or more | SKD008 |
| MLR308 | search-edge | a saved search's best setting is the lowest or highest tried | SKD014 |
| MLR309 | search-gaps | a saved search left out settings that usually matter | SKD015 |
| MLR310 | default-settings | nothing that shapes the model was changed from its default | SKD016 |
| MLR401 | rare-classes | a class is rare and `[model] metric` is accuracy | SKD004, SKD005 |
| MLR402 | uneven-folds | one fifth of train, by time or place in the file, scores unlike the rest | SKD003 |
| MLR403 | dominant-feature | one feature alone does about as well as the whole model | SKD011 |
| MLR601 | coefficient-scale | a linear model's inputs are on different scales | SKD006 |
| MLR602 | impurity-importance | built-in importance favors features with many values | SKD007 |

A gap between scores (MLR301, 304, 305 and 402) must also be larger than chance explains. Checks plumb
already had cover the rest: temporal-split (SKD013, only with a `time_column`),
train-test-overlap and duplicate-rows (SKD017), and feature-minimization (SKD012).

## Vertex AI and Kubeflow pipelines

Vertex AI Pipelines runs pipelines written with the Kubeflow Pipelines (KFP) SDK and
compiled to a PipelineSpec. plumb reads the compiled spec, offline and without cloud
credentials: every step, its container image, what it depends on, which steps run only
inside a `dsl.If`, and whether caching is on. That graph is stronger evidence than names
in code. A step's role (validates data, trains, evaluates, uploads, deploys) comes from
its display name, component name, Python function name and, for Google Cloud Pipeline
Components, its launcher module. Each pipeline check lists the steps it matched, so a
misread role is visible.

plumb finds specs three ways:

```toml
[pipeline]
spec = ["pipelines/train.yaml"]       # compiled specs (any in the repo are found anyway)
compile = ["src/pipeline.py:train"]   # or compile these pipeline functions
python = ".venv/bin/python"           # interpreter with kfp for compiling (default: .venv)
```

Compiling imports the project's code in a subprocess using the project's own Python,
so it runs that code: as with loading a model, audit only projects you trust. A
PipelineJob JSON, which wraps the spec, also works. If plumb finds `@dsl.pipeline`
code but no compiled spec, the pipeline checks say so instead of scoring.

Pipeline evidence feeds the practice audits too. A data-validation step counts as
automated evidence for Data 1. An evaluation-gated upload counts for Infra 4 and Rule
#9. A `create_schedule` call counts for Monitor 4, since the schedule keeps retraining
after the script that created it has run once.

Not yet covered: anything that needs the live Vertex project, such as run history,
Model Registry versions, endpoint traffic splits and Model Monitoring jobs.

### Alert budget

When people can only follow up some rows, say how many:

```toml
[model]
alert_budget = 0.01   # the top 1% by score
```

The report then leads with recall and lift there, next to the main metric, and SHAP explains the
rows the model would flag. Without it, plumb shows 0.1%, 1%, 5% and 10%. With a weight column, the
budget is a share of the weighted rows. This needs a model that scores rows as one of two classes.

### Why a score drops

With a `time_column`, plumb looks at a drop in two ways. Neither changes a category score.

- **bad-dates:** adds up what each date's rows take from the score of their quarter of the test
  period. A date is named if that is more than chance and other dates explain, and the quarter
  without it has at least `date_effect` (5%) less error. It needs 8 dates in a quarter. For average
  precision it ranks dates by their part in the AUC, then checks them on average precision.
- **time-or-overfitting:** trains the model again on 80% of train. What it loses on the other 20%,
  from the same period, is overfitting. What it loses beyond that on test is change over time. It
  needs test data from after the training period.

### Ranges

A 95% range leaves out a twentieth of the rows at a time and scores the rest. Rows that share
`id_columns` are left out together. There is no range with fewer than 5 rows of the rarer class. A
flagged slice whose range reaches the overall value is marked "maybe chance"; it still fails.

### Explanations

If the project imports `shap`, `lime`, `eli5`, `captum` or `interpret`, or `[model]` has
`explain = true`, plumb checks whether the model's SHAP importance can be relied on. The rules
behind both checks, and the papers they come from, are in
[ml-rules](https://github.com/lawwu/ml-rules).

- **related-features:** features that predict each other share the credit, so each looks less
  important than it is. plumb groups features whose every pair is linked by an R² of
  `related_features` (0.8), and shows what they're worth together and alone. It uses bin averages,
  so it finds curved and categorical links too.
- **explanation-stability:** plumb retrains the model on five resamples of the training rows and
  explains it again. A feature that matters more than average fails if its share changes more than
  `explanation_change` (2) times over.

- **row-reasons:** for each explained row, how often the feature with the most credit is still the top
  one in those five models. It fails if fewer than `reason_kept` (0.8) of the reasons stay the same.
  This can fail when explanation-stability passes: overall importance can hold still while the
  reasons for single rows swap.

All three are shown at weight 0, so they never change a score. plumb works out the SHAP values itself, the
way SHAP's permutation explainer does, from 100 test rows and 100 training rows. With an `alert_budget`, the test rows are the
flagged ones. You don't need to
install SHAP. The values are for your own columns, before any encoding inside a Pipeline.
Importance shows what the model uses, not what would happen if you changed a feature.

### Feature minimization

Greedy backward elimination that never sees the test set. Train is split into a fit part
and a validation part (the latest 20% by time when there is a `time_column`). Features
are tried weakest-first by permutation importance on validation. Each one is
*neutralized* (set to its train median or mode, so the model's input schema is
unchanged), the model is refit, and the feature stays dropped if validation quality stays
within `feature_drop` of the full model. The chosen set is then confirmed once on test,
and the report warns if the smaller set loses more than the tolerance there. Refitting
rather than only permuting matters: a model retrained without a feature can recover its
signal from correlated features, which permutation importance alone cannot show.

Refits are the slow part of an audit, so plumb runs up to four at once, each limited to
its share of the cores. It guesses which features will go, runs the trials that follow
from those guesses together, and discards any that started from a wrong guess, so the
result is the same as trying them in turn. Set `[model] refit_jobs = 1` if a model can't
be fitted in several threads at once or memory is tight. The two refits behind
`training-reproducible` still run in turn at the model's own thread settings, because
limiting threads could hide nondeterminism.

## Autoresearch: let an agent improve the model

`plumb research` is [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) loop
for tabular models. An agent makes one change, plumb scores it, git keeps or undoes it, and
the loop repeats. You write the agent's instructions, not the experiments.

| autoresearch | `plumb research` |
| --- | --- |
| `train.py`, the one file the agent edits | the files in `[research] edit` |
| `prepare.py`, the fixed data and evaluation | plumb itself, outside the project |
| 5 minutes of training per experiment | `seconds`, a limit on each experiment |
| `val_bpb` on one validation set | the project's metric over several folds inside train |
| keep any improvement | keep a gain that beats the noise, or smaller code that scores about the same |
| `git reset` | restores only the editable files, and saves every attempt's diff |
| `results.tsv`, `program.md` | the same, in `.plumb/` |
| loop until interrupted | stop after `experiments`, then one look at the test set |

```toml
[research]
build = "src/churn/train.py:build_model"   # returns an unfitted scikit-learn-style model
edit = ["src/churn/train.py", "src/churn/features.py"]
```

```bash
uv run plumb research start      # score the unchanged code, create branch autoresearch/<tag>
uv run plumb research try -m "drop the noise columns"   # score the edits, then keep or undo
uv run plumb research log        # the rules, the score to beat, everything tried
uv run plumb research finish     # score the first and best versions once on the test set
```

plumb doesn't start an agent. After `start`, tell a coding agent to "read
`.plumb/program.md` and run the loop"; it needs permission to edit those files and run
`plumb research`, nothing more. Add your own ideas to `program.md`, which plumb never
overwrites. When you like the result, merge the branch and run your own training script.

**Why the rule is stricter.** Over many tries on one validation set, "keep any improvement"
collects luck. On the example data, a change that does nothing (a different random seed)
looked like a gain 50% of the time. plumb's rule, a paired gain of more than 2 standard
errors across the folds, kept 4% to 11% of them. Some luck still gets through, so expect the
final test gain to be smaller than the validation gain. `finish` reports both, with a 95%
range. In a six-experiment run on `churn_good`, AUC rose 0.037 on validation and 0.019 on
test (0.756 to 0.776).

plumb also refuses to score an experiment if any other file, `plumb.toml` or the data
changed, and it won't keep a version that predicts differently when trained again. This
catches accidents, not a determined cheat: experiment code runs as you, so it could still
open the test file. Read the diffs before merging.

## How practice audits earn points

An ML Test Score test earns its points from **evidence**, and the report lists every
piece of evidence it counted so a reviewer can disagree:

- **1 point, automated:** the evidence is in a test that CI runs, in CI config, in a file
  CI invokes, or is a bot (Dependabot or Renovate). If CI runs `plumb audit`, the tests
  plumb's own checks execute count as automated too.
- **½ point, manual:** the evidence exists (a notebook, a doc, code that CI never runs),
  or plumb ran a check that executes the test during this audit. Set
  `[plumb] credit_own_checks = false` to stop plumb crediting its own runs.
- **[attest]** records what plumb cannot see from the repo, such as an A/B readout or a
  canary policy that lives elsewhere. Attested items are labelled as such in the report.

Points follow the paper: they score whether a test is *done*, not whether it *passes*.
When plumb measures a failure on a test (for example, the simpler model wins), the
practice row says "plumb measured a problem" and the Health category takes the hit.

Some checks *inform* a test without *executing* it. The PII scan bears on Data 5's
privacy controls but is not one, so it can warn but never earns Data 5 a point. The drift
and schema checks execute Monitor 2 and 3 only when a serving sample is configured.

## Questions only you can answer

Some rules can't be checked by any tool, such as whether the final test data was ever scored
before. The report asks them as questions: 11 for every project, and 4 more for some kinds of
model. Type your answers in `report.html`, press **Copy answers**, and replace everything in
`ml-review.toml`, beside `plumb.toml`, with what it copied:

```toml
["test-set-used-once"]
asked = "How many models were tried, on which data, and has the final test data ever been scored before?"
answer = "Three, compared on validation data. The test data was scored once, for the final one."
by = "Sam"
on = "2026-12-22"
rules = "0.1.0"
model = "bbad143502ce"
data = "7fbb33328c1d"
```

`model` and `data` are fingerprints of the model file and of the train and test files. When a
file an answer was about changes, or the question is reworded, the next report shows the
answer under "Check again". Four of the 11 are about the project (who uses the model, who it
could harm, who was asked, what it can't know), so a new model or new data doesn't affect them.

Answers never change a score. To record evidence that earns ML Test Score points, use `[attest]`.

A coding agent can draft the answers from your notes and `report.json`. Read each one, and put
your name on it only if you agree.

## Examples

```bash
uv sync
uv run python examples/make_examples.py      # generates data and models (gitignored)
uv run plumb audit examples/churn_good --budget examples/churn_good/plumb-budget.toml
uv run plumb audit examples/churn_leaky
uv run plumb audit examples/churn_vertex       # compiled Vertex AI pipelines only
```

- `churn_good` scores ML Test Score 4.5. It has a temporal split, an export gate, a
  pandera schema, shared feature code for serving, tests, CI, Dependabot and CODEOWNERS.
  Its budget passes. plumb still finds two real problems: a linear baseline beats its
  gradient-boosted model, and 7 of its 12 features can go.
- `churn_leaky` scores ML Test Score 0.5. Every planted problem is caught: the
  label-derived column, the email column, duplicated rows across the split, a random
  split of time-ordered data, the scaler fit before the split, and a nondeterministic
  random forest. Its budget fails, with exit status 1.
- `churn_vertex` has only pipeline code and its compiled specs, no data or model. Its
  reviewed pipeline validates data and deploys only if the AUC passes. plumb flags the
  shortcut pipeline someone added next to it, which trains on unvalidated data and
  uploads and deploys with no gate, plus a trainer image tagged `:latest`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ty check
uvx zizmor .github/
```

CI runs the tests on the oldest and newest Python plumb supports, ruff, ty, and two checks
on the workflows themselves. `.github/workflows/actions.lock` records the exact commit of
every action, and CI fails if a workflow uses one it doesn't record or a tag has moved.
After changing a workflow, relock with `gh actions-lock` (a GitHub CLI extension:
`gh extension install github/gh-actions-lock`). Keep comments off `uses:` lines; relocking
drops them. Dependabot proposes Actions and `uv.lock` updates weekly, each at least 7 days
old. Patch updates merge themselves once every other check passes; minor and major updates
wait for a person.

### Versions

People install plumb from `main`, so every change to `src/` that lands there is a release. Raise
`version` in `pyproject.toml` with it (the only place it's written) and run `uv lock`; CI fails a
pull request that forgets. If an old copy still runs, add `--refresh` to `uvx`.

## Credit

The Rules of ML headings plumb quotes are from
[Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml),
created and shared by Google and used under the
[Creative Commons Attribution 4.0 License](https://creativecommons.org/licenses/by/4.0/).

The ML Test Score's numbering and scoring are from the
[paper by Breck et al.](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
(IEEE Big Data 2017). The paper is copyright IEEE, so plumb describes each test in its own words.
`src/plumb/ml-rules.json` also credits the other sources its rules draw on.

## Limits

- The practice audits are heuristics: imports, call names, file names and regexes. They
  can be fooled in both directions, which is why every piece of evidence is shown.
- The model gatherer handles models that take a DataFrame: scikit-learn, XGBoost and
  LightGBM (see *Models it can audit*). Loading a model unpickles it, so audit only
  projects you trust.
- LightGBM through 4.7.0 can read or write outside its memory when a `.txt` model has been
  tampered with ([CVE-2026-92786](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5), no
  fixed release yet). plumb never uses the SHAP prediction that alert is about, and it
  refuses a `.txt` model whose tree structure is invalid before LightGBM opens it. That
  protects plumb only, not your own code that loads the same file.
- Model 2 (offline vs online metrics), Infra 6 (canaries) and Infra 7 (rollback) mostly
  live outside the repo. Attest them. For Vertex AI projects, the next step is to read
  them from the live project (endpoint traffic splits, older Model Registry versions).
- Pipeline step roles are inferred from names. A step called `step-component` that
  trains reveals nothing; give steps display names (`task.set_display_name("Train")`).
- Next steps: an agentic reviewer tier for the judgment tests (it would read the repo,
  answer each test's question with cited evidence, and be shown separately from the
  deterministic checks); adapters for PyTorch and CatBoost; a live Vertex AI gatherer
  (pipeline run history so Monitor 6 and 7 can detect regressions across runs, Model
  Registry versions, endpoint traffic splits, Model Monitoring jobs).
