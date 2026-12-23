# Reading the numbers

Rule ids are from [rules.md](rules.md). No number here is a verdict.

| Number | Suspect when | It misleads when |
| --- | --- | --- |
| identical rows (`no-overlap-across-split`) | more than about 1% of test | a few coarse columns make honest look-alikes, or an id or export date hides real copies: compare again without it |
| in train too (`no-overlap-across-split`) | a person or place id repeats, and the model must handle new ones | the same ones really do come back: then a time split is right |
| ranges of time columns (`time-ordered-test`) | test starts before train ends | time has no bearing on the task |
| alone (`no-answer-in-features`) | near 1, or far above every other column | a weak column can still be a leak; settle it by when the value is known |
| missing (`data-checked`) | the share jumps between train and test | |
| ranges, commonest (`data-cleaned`) | impossible values such as -999, or a spike at 0 or 99 | the value is real and common |
| drift (`data-checked`) | above about 0.1 | the column is a date or a counter, so it has to move |
| constant, linear (`beats-simple-baselines`) | the project's model is no better than either | the ranges overlap: then call it "no clear gain" (`gains-beat-chance`) |

A score far better than the task should allow is itself a sign of a leak.

Measure these too, with a few lines of your own, when the project gives you what they need:

- **The project's own model** on the test rows, beside the constant and linear scores.
- **By group** (`errors-studied-by-group`): the same score per region, product or age band, with row counts. Small groups swing by chance.
- **A fairer split**: refit with the suspect column removed, or with whole people or later dates held out. The drop in score is the size of the fault.
- **Refit** (`data-and-model-versioned`): train twice and compare predictions.
- **Average prediction against average outcome** (`predictions-mean-what-they-say`), when people act on the amount or the probability.

Put scratch files outside the project.
