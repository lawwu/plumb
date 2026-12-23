---
name: ml-review
description: Review a machine learning project for faults that make its results wrong or unsafe to use, such as leakage, a label that doesn't match the goal, or a model no better than a simple one. Use when asked to review, audit or sanity-check an ML model, training pipeline, dataset split or evaluation.
---

# ML review

Find what would make someone regret trusting this model. Every finding needs **evidence**: a line of code, a line of a document, or a number you measured. Leave the project's own files as they are.

## 1. State the promise

Read the documents, then the code. Write down in one sentence each:

- who acts on a prediction, when, and what they do;
- what the target means according to the documents;
- what the target means according to the code that builds it.

Where the last two differ, or the target doesn't serve the decision, you have a finding. [references/judging.md](references/judging.md) shows how to test this, and the other rules no number settles. Read it on every review.

## 2. Trace every input

For each model input, find where it is computed, from which rows, and when its value is known. Compare that with the moment the prediction is made. Do the same for the split, and for serving code if there is any. Done when every input has an answer or is marked unknown.

## 3. Measure

If there is train and test data, run this from outside the project:

```bash
uv run <skill>/scripts/measure.py train.csv test.csv label feature1 feature2 ...
```

Name the features the model uses. Read [references/measuring.md](references/measuring.md) before you interpret the output: it says what each number misses and what else to measure. Without data, say so and go on.

## 4. Go through the rules

Read [references/rules.md](references/rules.md). Give each rule that applies one verdict: **problem**, **fine**, or **can't tell**. A missing practice is a problem only if it matters for this project at its stage.

## 5. Try to refute each problem

For each one, look for the reason it is not a problem: a filter elsewhere, a documented choice, a difference within noise, an unused column. Open the cited line again, or run the number again. Drop what doesn't survive.

## 6. Report

Most important first, in these groups:

- **Fix first**: the scores or the target can't be trusted until this is fixed.
- **Fix before release**: it can hurt people who rely on the model, or let a bad one through.
- **Worth improving**: useful, not urgent. Five at most.
- **Questions**: what only a person can answer, from the rules you couldn't tell. Five at most.

One line for the finding, one for the evidence, one for the fix, and the rule's id. Mark each finding **measured** or **judged**. An empty group is a good result; say "none". End with what you couldn't check.
