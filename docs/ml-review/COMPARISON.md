# plumb or a skill?

**Keep plumb, and add the small [ml-review skill](../../skills/ml-review/SKILL.md) on top. Don't refactor plumb into a skill.** Each found faults the other missed:

- **plumb** found all 18 planted faults of the kinds it checks, the same way every time, in 4 to 43 seconds with no AI. It
  found none of the 8 faults that take judgment, such as a target that doesn't match the stated goal.
- **The skill** found those 8 in all three runs. It missed 5 of 54 chances on the kinds plumb checks, all in one project.
- Together they would have found all 26. That adds up separate results. A combined run has not been tested.

This is a small test: 6 small projects, 26 faults, 18 skill runs, one AI model (Claude Opus 5.6), 2026-12-22.
plumb was at commit `4af4124` and the rules at 0.1.0. Rules 0.2.0 has since added three about explained models, untested here.

## Results

| | plumb | Skill |
| --- | --- | --- |
| Faults of a kind plumb checks (18) | 18 of 18 | 49 of 54 (18 faults, 3 runs) |
| Faults plumb has no check for (8) | 0 of 8 | 24 of 24 (8 faults, 3 runs) |
| False alarms marked important | 0, and 1 debatable | 0 found |
| Other real problems marked important | 3 | 50 mentions of about 23 problems |
| Faults with the same outcome on every run | 26 of 26 | 24 of 26 |
| Time per project | 4 to 43 s | 1.6 to 7.8 min, median 3.4 min |
| Tokens per run (median) | none | 11,000 written, 72,000 new input, 553,000 re-read from cache |
| Setup | `plumb.toml` for each project | none |

"Marked important" means Fix first or Fix before release. Many of the skill's input tokens come from the app it ran in.

| Project | Faults | plumb | Skill, runs 1 / 2 / 3 | plumb time | Skill time (median) |
| --- | --- | --- | --- | --- | --- |
| churn_good (plumb example) | 2 | 2 | 2 / 2 / 2 | 42 s | 373 s |
| churn_leaky (plumb example) | 6 | 6 | 4 / 5 / 4 | 11 s | 202 s |
| churn_vertex (plumb example) | 3 | 3 | 3 / 3 / 3 | 4 s | 95 s |
| readmit (new) | 8 | 4 | 8 / 8 / 8 | 12 s | 218 s |
| eta (new) | 7 | 3 | 7 / 7 / 7 | 43 s | 341 s |
| tickets (new, nothing planted) | 0 | 0 | 0 / 0 / 0 | 4 s | 184 s |

Every fault is listed in [answer-key.md](answer-key.md).

**What the skill missed**, all in `churn_leaky`:

- The random split of dated rows, in all three runs. Each tried a split by date and saw little change. One called the random
  split harmless. The other two raised the dates without making it a finding.
- The scaler fitted before the split, in one run, which measured the effect as under 0.001 and called it harmless.
- The email addresses in the data, in one run.

So the skill weighs a bad habit by the harm it did this time, while plumb flags the habit. For a CI check, plumb's way is
better.

**What plumb got wrong:**

- On `eta` it gave full marks for sharing code between training and serving, because both import one file. The serving code
  uses UTC and training uses local time.
- It said `readmit`, `eta` and `tickets` have no feature documentation. All three have `docs/columns.md`. It ranks this low.
- Its feature check crashed on `eta`, on a city that first appears late in the training data. The report says so.

**Real problems nobody planted.** The skill found these, and I confirmed each one:

- `churn_good`: tenure is longer than the time since signup for about 80% of customers. The endpoint returns an error when a
  number arrives as `15` and not `15.0`.
- `churn_vertex`: the scheduled pipeline can't read its `gs://` file, because the step doesn't install `gcsfs`.
- `tickets`, the project meant to be clean: the model catches no more escalations in its top tenth than sorting by severity
  does (30% each). An hourly batch averages two tickets, so it has no top tenth.

## Pros and cons

| | Pros | Cons |
| --- | --- | --- |
| **plumb** | Same answer each time. Seconds, free, no AI. Can fail a build. Scores can be compared over time. Refits and drops features systematically | Sees only what someone wrote a check for. Silence can look like approval. Needs a config file. About 6,200 lines to maintain |
| **Skill** | Reads the goal, the documents and the code together. Explains the harm in the project's own terms. Needs no setup. About 21 KB, and a change is an edit to a text file | Minutes and tokens per run. Wording, order and some findings vary. Can talk itself out of a rule. Can't gate CI reliably. Depends on the AI model |

## What to change

Done with this document: the skill is in plumb's repo, the README points to it, and a test fails when its rules fall behind
`ml-rules.json`. It works without plumb. Still to do:

1. **Add one line to step 3 of `SKILL.md`:** if plumb is installed, run `plumb audit` and start from the `actions` in
   `report.json`. Don't drop a plumb finding because its effect is small today; say that it is small. I left this out because
   it hasn't been tested.
2. **Keep AI out of plumb itself.** The README used to plan an "agentic reviewer tier". The skill is that tier.
3. **Let the skill draft `ml-review.toml`,** the answers to plumb's 11 questions. A person still signs them.

Fixes for plumb itself:

- Show how many test ids also occur in train, for each column in `id_columns`. It would have shown the shared patients.
- Flag a far-off value that repeats, such as 999 in 12% of rows.
- Say "both import `features.py`" for shared serving code, and not give full marks for it.
- Find feature documentation in files such as `docs/columns.md`.
- Handle categories that are new since the feature check's fit rows.
- Fix the two bugs in the examples.

## What came from taste-skill

[taste-skill](https://github.com/Leonxlnx/taste-skill) (MIT, read at commit `bada7b7`) gave ideas only. No text or code was
copied.

- **Kept:** a short entry file (its is 5.9 KB, this one 2.8 KB), detail in files read when needed, a script for facts, and a
  last step that checks the work.
- **Left out:** its scale. Behind that short file are 3,531 files, 120 MB and about 39,000 lines of scripts. It also has a
  hook that stops the agent from finishing while checks fail.
- **The lesson for plumb:** taste-skill isn't a case for replacing code with a prompt. It is a short prompt on top of a lot
  of code, which is what plumb with a skill would be.

## What this test can't show

- **Whether the skill's text helps.** I didn't run the same AI without it, to stay within 18 runs. The AI may find much of
  this alone. This is the first thing to test next, before adding to the skill.
- **How it does on real projects.** These are small, tabular and made up, with short code and clear documents. Real goals are
  often not written down.
- **Other AI models.** A smaller one may do worse.
- **An independent score.** I wrote the skill, the faults and the key, and scored the reviews knowing which was which. The
  skill was frozen before the faults were written, and the key before any run. But the skill's guide mentions averages against
  limits, averages per shop, values like -999, late inputs and time zones, and I later planted faults of those kinds. That favours the skill.
- **A fair fight on every fault.** I chose 8 faults because plumb has no check for them. The 18 and 8 split is my design, not
  how often such faults occur.
- **How rare misses and false alarms are.** Three runs per project can't show this. I checked the reviews' important claims
  against the code or data, but not every number. Two about Vertex AI (caching, and how traffic splits over time) weren't
  tested on Google Cloud, and I didn't rerun the traffic figures.

Three details:

- One `eta` run listed the machine's processes and saw parts of two other reviews' scripts. It had already tested for the main
  faults, so I kept it. I found no other run reading outside its folders, and none changed a project file.
- The skill's copies had no `plumb.toml`, and a docstring that gave away the `churn_vertex` answer was removed for both tools.
- plumb's times are from its first pass, three projects at a time. Skill runs shared the machine, up to nine at once.

## Run it again

```bash
uv run python docs/ml-review/make_projects.py /tmp/projects
```

`readmit` has no random seed (that is one of its faults), so its scores will differ slightly.
