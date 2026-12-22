# Program

You are improving a model by running experiments on your own. plumb scores each one and
decides whether it stays. This file is yours to edit: add what you know about the problem,
ideas to try and ideas to avoid.

## Setup

1. Run `plumb research log`. It shows the metric, the score to beat, the files you may edit,
   the function that builds the model, and everything tried so far.
2. Read those files, and the README and data dictionary if there are any.

## The loop

Repeat until `plumb research log` shows no experiments left:

1. Pick one idea. Make that one change in the editable files, so the result means something.
2. Run `plumb research try -m "what you changed and why"`.
3. Read the result.
   - **keep**: plumb committed it. Build on it.
   - **discard** or **timeout**: plumb undid it. Take a different idea, not a small variation.
   - **crash**: your edits are still there. Fix a simple mistake and try again, or undo them
     with the `git restore` command it prints. A crash uses up an experiment.

Then run `plumb research finish` and report what it prints, including a disappointing result.

Don't stop to ask whether to continue. If you run out of ideas, reread the log for near
misses: each attempt's diff is in `.plumb/research/<tag>/NNN.patch`, and two that narrowly
failed may work together.

## What is worth trying

- Remove things: features, steps, parameters. A smaller version that scores about the same
  is kept, and is a good result.
- A simpler model. A linear one is often hard to beat on tabular data.
- Features built from existing columns, inside the model's pipeline so they are fitted on
  training rows only.
- Regularization, learning rate and tree size, a few at a time.

## Rules

- Edit only the files `plumb research log` lists. plumb refuses to score anything else.
- The build function returns an unfitted model. Never read data files from it.
- Never open the test data or run a script that prints a test score. The test set is scored
  once, by `finish`, and only means something if nothing was chosen with it.
- Don't try random seeds as experiments. That searches for luck.
- Don't commit, reset or switch branches. plumb does the git work.
- Don't install packages or change `plumb.toml`.
