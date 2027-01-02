# Judging what no number settles

Rule ids are from [rules.md](rules.md).

## Does the target match the goal? (`goal-agreed`, `labels-controlled`)

- Rebuild the target by hand for a few rows from the rawest data available. Compare units, time windows, what the clock starts from, and what happens to rows whose outcome isn't known yet.
- Compare the target's average with any rate the documents mention.
- Ask what the model is rewarded for. Someone who needs a safe upper limit is not served by an average, and someone with 50 calls a day is not served by a score over all rows.

## Could we know this input in time? (`no-answer-in-features`, `time-ordered-test`)

- Picture the prediction moment. For each input ask what event writes it. An event after that moment is a leak, however weak the input looks alone.
- An aggregate (an average per shop, a count per user) is a leak when the rows it summarises include the row itself, later rows or test rows.
- The name is a hint and not evidence. Look for the code or document that says when the value is written. If there is none, make it a question.

## Is the test like real use? (`test-set-representative`, `no-overlap-across-split`)

- Find what repeats: people, places, machines. If the model will meet new ones, the split must keep each on one side. If it will meet the same ones again later, a split by time is right and shared ids are fine.
- Look for filters before the split that real use won't have.

## Do the claims hold? (`claims-match-evidence`, `test-set-used-once`)

- Check each number in the documents against a saved result, or score the saved model yourself.
- Loading a saved model runs its code. Do it only when the user trusts the project.
- Check which rows a reported score came from.

## Is training the same as serving? (`feature-code-shared`)

- Where both compute the same input, compare them line by line: units, time zones, defaults for missing values, category spelling.
