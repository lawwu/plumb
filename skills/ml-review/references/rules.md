# The rules

Generated from [ml-rules](https://github.com/lawwu/ml-rules) 0.2.0 (`sha256:d9e7aa50caeb`) by plumb's `docs/ml-review/make_rules.py`. Change them there. The sources and their licences are listed there too.

## A number can show it

- `data-cleaned`: Find missing, repeated and impossible values, and ordinary-looking ones that stand for unknown.
- `labels-controlled`: Label data by a controlled process, check that the labels are right, and compare labellers before mixing them.
- `data-checked`: Check data against what valid input looks like, notice when it quietly changes, and stop what is built from it when a check fails.
- `enough-data`: Have enough data to train the model and trust its score; if you sample, weight for what you dropped.
- `no-answer-in-features`: No feature gives away the answer, or holds something you wouldn't know when predicting. Note: A tool can flag a suspect feature; whether it is legitimate takes someone who knows the data.
- `no-overlap-across-split`: No row, and no person, place or thing the model must handle unseen, is on both sides of the split.
- `time-ordered-test`: Test on data from after the training data, once its outcomes have settled, using only what was known when each prediction was due.
- `test-set-separate`: Keep the test data out of everything that shapes the model: exploring, choosing features, scaling, filling in and training.
- `beats-simple-baselines`: Start simple; anything more complex must clearly beat a trivial guess and a simple, readable model.
- `features-earn-their-place`: Every feature is documented and improves the model by more than it costs; drop the ones that don't.
- `metric-suits-problem`: Use more than one measure, and none that looks good by default, as accuracy does when one class is rare.
- `predictions-mean-what-they-say`: If people act on a probability or an amount, check that it is right on average, overall and over time. Note: No source says this. In all three projects the rules were tried on in December 2026, it was wrong or nobody had checked.
- `compared-like-for-like`: Compare models on the same rows, target and tuning effort, changing one thing at a time, and see where their predictions differ.
- `gains-beat-chance`: Repeat the scoring, say how much it varies, and call a model better only when the gain is larger than chance would explain.
- `errors-studied-by-group`: Measure where the model goes wrong or treats people unfairly, group by group, before trying to fix it.
- `serving-skew-measured`: Log the inputs the live model uses, and measure how they differ from the training data. *Only for models in live use.*
- `related-features-explained-together`: Read features that stand in for each other, or work together, as a group: an explanation splits or hides their share. *Only for models whose predictions are explained.* Note: Kumar et al. (2020, https://arxiv.org/abs/2002.11097), section 3.1.1, show how adding a duplicate feature changes the Shapley values of the others.
- `explanations-hold-up`: Explain only a model that does well on unseen data, then retrain on resampled data, explain again, and report only what holds up. *Only for models whose predictions are explained.* Note: The background rows SHAP compares with matter too: in one study of one neural network, SHAP values varied less as the background grew from 100 to 1,000 rows (Yuan et al., 2022, https://arxiv.org/abs/2204.11351).

## The code or documents show it

- `goal-agreed`: Agree on the goal first, with one simple measure of it, and fix the measure if it stops matching the goal.
- `data-and-model-versioned`: Version the data, code, settings and model together, so any model can be rebuilt and any prediction traced.
- `private-and-secure`: Decide which data the model may use, and protect personal data and the application from people who shouldn't reach them.
- `pipeline-tested`: Test the pipeline from start to finish and in parts, including the parts around the model, and stop on missing or infinite numbers.
- `model-changes-reviewed`: Model code and settings are reviewed and version-controlled.
- `feature-code-shared`: Prepare data with the same code when training and when predicting.
- `checked-against-reality`: Check scores and outputs against something outside the model: real use, real users or an independent judge.
- `quality-gate-before-export`: Check quality before a model is released, and stop the release if it falls short. *Only for models in live use.*
- `safe-rollout`: Try a new model on a little live traffic first, with a quick way back and something simpler to fall back on. *Only for models in live use.*
- `stale-models-caught`: Know how fast quality falls, and raise an alarm when the model ages, its sources change or a fault is found in what it learned from. *Only for models in live use.*
- `cost-and-speed-tracked`: Track what the model costs to train and run, and how fast it is, and set limits. *Only for models in live use.*
- `ensembles-built-without-leaks`: Train the combiner on predictions for data its parts never saw, and feed it only those predictions. *Only for models that combine other models.*

## Only a person can settle it: look for an answer in the project, or ask the question

- `use-planned`: Let who will use the output, when, and with how much delay in the data shape what you build. Ask: Who acts on a prediction, how soon, and how old is the data by then?
- `risks-assessed`: Work out who the model could harm before you build it; tell people it is involved, and give them a way to object. Ask: Who is worse off when the model is wrong, and how could they find out and challenge it?
- `experts-consulted`: Ask people who know the subject, and find out what has already been tried. Ask: Who knows this problem best, and what did they say about the data, the results and earlier attempts?
- `data-origin-understood`: Know who recorded the data, what one row means, and what is wrong, late or filtered out. Ask: Who collected this data and why, what does one row count, and which rows never reach you?
- `test-set-used-once`: Choose between models on validation data, and score only the final one on the test data, once. Ask: How many models were tried, on which data, and has the final test data ever been scored before?
- `test-set-representative`: The test data looks like what the model will meet, including cases a filter would have hidden. Ask: Who or what will the model be used on, and which of them are missing from the test data?
- `model-suits-problem`: Try several kinds of model whose assumptions fit the data, and tune each one systematically. Ask: What does this kind of model assume, is it true here, and what else was tried and tuned?
- `new-information-at-plateau`: When progress stops, look for new data or new kinds of information instead of more tuning. Ask: What information about the problem does the model not have at all?
- `usefulness-over-accuracy`: Judge the decisions the model leads to, including the cut-off, the false alarms and the work they cause. Ask: What does a miss cost, what does a false alarm cost, and does the cut-off reflect that?
- `reasons-make-sense`: Look at what drives the predictions, and check that it isn't a coincidence or a fault in the data. Ask: Which features matter most, what pattern do the predictions follow, and would an expert expect that?
- `claims-match-evidence`: Claim no more than the data you tested on supports, and doubt scores on well-worn benchmarks. Ask: Where has this model not been tested, and does anyone think it has?
- `own-choices-not-learned`: A model that decides what people see also decides what it learns next; keep position and past exposure from passing as preference. *Only for ranking and recommendations.* Ask: What did the last model never show anyone, and what does this one learn from that?
- `popularity-is-not-quality`: Don't take popularity, clicks that can be gamed or interests from another product as proof that people want an item. *Only for ranking and recommendations.* Ask: How do you measure relevance and variety directly, and who has a reason to game the clicks?
- `heuristics-replaced-on-purpose`: When hand-written rules grow too tangled, replace them with a model, and decide what happens to each old rule. *Only for models that replace hand-written rules.* Ask: Which hand-written rules does this model replace, and which became features, stayed or went?
- `specific-features-readable`: With plenty of data, prefer many simple, specific features, combined in ways a person can explain. *Only for large linear models with hand-built features.* Ask: Could you explain each derived feature in a sentence, and does it carry over to new items?
- `explanations-answer-a-question`: Say which question an explanation answers: it shows what the model used, not what would happen if you changed that feature. *Only for models whose predictions are explained.* Note: On acting on them, see section 4.2 of Problems with Shapley-value-based explanations as feature importance measures (Kumar et al., 2020, https://arxiv.org/abs/2002.11097). Ask: Who reads these explanations, what will they do because of them, and does that treat a feature as a cause?
