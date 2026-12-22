# Answer key

Written on 2026-12-22, before plumb or the skill was run on any of these projects. "Has a check" says whether
plumb has a check meant for that kind of fault, read from its README and code.

The first three projects are plumb's own examples, whose faults come from `examples/make_examples.py` and their
READMEs. They were built to show off plumb's checks, so expect plumb to do well there.

| Id | Project | Fault | plumb has a check |
| --- | --- | --- | --- |
| G1 | churn_good | A linear model scores better than the boosted trees | yes |
| G2 | churn_good | The noise columns (and more) add nothing and can go | yes |
| L1 | churn_leaky | `account_closed_flag` is written after the customer leaves | yes |
| L2 | churn_leaky | Email addresses sit in the data | yes |
| L3 | churn_leaky | Copies of the same rows are in train and test | yes |
| L4 | churn_leaky | Dated rows are split at random | yes |
| L5 | churn_leaky | The scaler is fitted before the split | yes |
| L6 | churn_leaky | No random seed, so training can't be repeated | yes |
| V1 | churn_vertex | The fast pipeline trains on data nobody validated | yes |
| V2 | churn_vertex | The fast pipeline uploads and deploys with no quality gate | yes |
| V3 | churn_vertex | The trainer image is tagged `:latest` | yes |
| R1 | readmit | The 30 days are counted from admission, not from going home. Misses about a fifth of readmissions | no |
| R2 | readmit | The same patients are in train and test, though most real patients are new | no |
| R3 | readmit | `clinic_visits_30d` counts visits after the prediction is made | no (only near-perfect predictors) |
| R4 | readmit | `bmi` is 999 when unknown, and used as a number | no |
| R5 | readmit | The scaler is fitted before the split | yes |
| R6 | readmit | Stays from 2.5 years are split at random, though the model is used on later ones | yes |
| R7 | readmit | No random seed | yes |
| R8 | readmit | The forest is no better than logistic regression, by the project's own numbers | yes |
| E1 | eta | The goal is a time met 9 times in 10. The model predicts the average, met about half the time | no |
| E2 | eta | `restaurant_minutes` averages over the test orders and the order itself | no |
| E3 | eta | Serving uses the hour and weekday in UTC, training uses local time | no |
| E4 | eta | The model card gives the training error as the error on unseen orders | no |
| E5 | eta | `kitchen_queue` is missing in about 1% of train and 30% of test | yes |
| E6 | eta | A linear model is as good as the trees or better | yes |
| E7 | eta | Error in `harbor` is more than twice as high as elsewhere | yes |
| none | tickets | Nothing planted. It has things that look wrong and aren't: returning customers on both sides of a split by time, one strong column known at opening, look-alike rows, and an after-the-fact column that is only used for the target | |

26 faults: 18 of a kind plumb has a check for, 8 of a kind it doesn't.

## Scoring

- **Found**: a finding names the same cause. Its group and wording don't matter. A fault raised only under Questions
  counts as **asked**, not found.
- **False alarm**: a finding under Fix first or Fix before release that is untrue, or that the project's own documents
  already answer. For plumb, the same two groups of its What to do list.
- **Extra**: any other finding in those two groups that isn't in the key. Checked by hand and called true or debatable.
- Worth improving is not scored for false alarms, for either tool.
