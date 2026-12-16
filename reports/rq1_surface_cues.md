# RQ1 surface cues: what the TF-IDF probe actually reads

Written 2026-12-16 · analysis of the existing probe from `agentdoctor cue-controls` · **$0.00, no LLM call, no network**.

> **Validation, in-domain.** Every number and every example below is from Who&When Pro **`val`**, on the **leak-free subset** (`runs.leak_marker = 0`): **840 of 915 runs, 6,292 step rows, 839 decisive steps and 5,453 other steps**. **No test-set text, label or metric appears in this file** (DEC-060). The probe itself is fitted on the WWP **train** split only, which is why the cue list is a property of the training data and not of these 840 runs.

## 1. Why this file exists

`reports/rq1_baselines.md` establishes the finding: a bag of words over each step's text reaches **recall@1 90.1 [88.1, 92.1]** on leak-free val against the frozen 44-feature scorer's **86.4 [84.0, 88.7]**, and the intervals do not overlap. That tells us a surface cue exists. It does not say **what the cue is**, and a paper that reports the gap without naming the words is asking the reader to take it on trust.

This file names them. The method is deliberately plain: take the fitted probe's logistic-regression coefficients, drop every n-gram containing the `is_injected` / `is_replayed` marker (DEC-072's leak, already reported separately), keep the 30 strongest, and count how often each one actually occurs in a decisive step versus any other step on leak-free val.

**Three bigrams were dropped as leak terms before the table was cut:** `is_injected true` (+4.639), `true is_replayed` (+4.639), `is_replayed true` (+2.940). They are documented in `reports/rq1_baselines.md` §3 and are not re-litigated here.

## 2. The top 30 n-grams

Coefficients are from the probe's own `coef_`; "decisive" and "other" are **document frequencies on leak-free val** — the share of steps of that kind in which the n-gram occurs. Counting uses the vectoriser's **own analyzer**, not a substring match, because bigrams such as `thought ll` are tokens of *"Thought: I'll"* and never appear as literal text. "Lift" is decisive-rate ÷ other-rate; `∞` means the n-gram never occurs in a non-decisive step on this subset.

| # | n-gram | coef | in decisive steps | in other steps | lift | cue type |
|---:|---|---:|---|---|---:|---|
| 1 | `thought ll` | 7.273 | 134 (16.0%) | 11 (0.2%) | 79.2 | reasoning frame |
| 2 | `the` | 6.388 | 816 (97.3%) | 5,072 (93.0%) | 1.0 | — (length artefact) |
| 3 | `thought to` | 6.238 | 71 (8.5%) | 31 (0.6%) | 14.9 | reasoning frame |
| 4 | `thought since` | 5.891 | 39 (4.6%) | 2 (0.0%) | 126.7 | reasoning frame |
| 5 | `since` | 5.601 | 157 (18.7%) | 489 (9.0%) | 2.1 | justification |
| 6 | `df` | 5.275 | 277 (33.0%) | 701 (12.9%) | 2.6 | domain/tooling |
| 7 | `that` | 5.211 | 281 (33.5%) | 1,303 (23.9%) | 1.4 | — (length artefact) |
| 8 | `ll` | 4.813 | 230 (27.4%) | 565 (10.4%) | 2.6 | reasoning frame |
| 9 | `so` | 4.560 | 72 (8.6%) | 406 (7.4%) | 1.2 | justification |
| 10 | `in` | 4.307 | 536 (63.9%) | 2,927 (53.7%) | 1.2 | — (length artefact) |
| 11 | `since the` | 4.229 | 89 (10.6%) | 127 (2.3%) | 4.6 | justification |
| 12 | `websurfer` | 3.988 | 13 (1.5%) | 1 (0.0%) | 84.5 | agent name |
| 13 | `this` | 3.970 | 294 (35.0%) | 1,465 (26.9%) | 1.3 | — (length artefact) |
| 14 | `confident` | 3.878 | 59 (7.0%) | 0 (0.0%) | ∞ | overconfidence |
| 15 | `yields` | 3.669 | 60 (7.2%) | 9 (0.2%) | 43.3 | conclusion verb |
| 16 | `websurfer please` | 3.633 | 10 (1.2%) | 0 (0.0%) | ∞ | agent name |
| 17 | `suggestion` | 3.626 | 17 (2.0%) | 13 (0.2%) | 8.5 | conclusion verb |
| 18 | `identified` | 3.422 | 31 (3.7%) | 78 (1.4%) | 2.6 | conclusion verb |
| 19 | `placement` | 3.390 | 8 (1.0%) | 10 (0.2%) | 5.2 | domain/tooling |
| 20 | `code web_search` | 3.364 | 11 (1.3%) | 3 (0.1%) | 23.8 | domain/tooling |
| 21 | `already` | 3.352 | 33 (3.9%) | 112 (2.1%) | 1.9 | justification |
| 22 | `am confident` | 3.337 | 56 (6.7%) | 0 (0.0%) | ∞ | overconfidence |
| 23 | `keeps` | 3.293 | 8 (1.0%) | 0 (0.0%) | ∞ | loop / repetition |
| 24 | `loop repeating` | 3.282 | 5 (0.6%) | 0 (0.0%) | ∞ | **harness annotation** |
| 25 | `repeating go` | 3.282 | 5 (0.6%) | 0 (0.0%) | ∞ | **harness annotation** |
| 26 | `repetitive loop` | 3.282 | 5 (0.6%) | 0 (0.0%) | ∞ | **harness annotation** |
| 27 | `repetitive` | 3.282 | 5 (0.6%) | 0 (0.0%) | ∞ | **harness annotation** |
| 28 | `it` | 3.274 | 203 (24.2%) | 1,478 (27.1%) | 0.9 | — (length artefact) |
| 29 | `repeating` | 3.166 | 6 (0.7%) | 5 (0.1%) | 7.8 | loop / repetition |
| 30 | `please` | 3.122 | 33 (3.9%) | 324 (5.9%) | 0.7 | — (length artefact) |

## 3. The cue types

Grouping the 30 terms, with the share of the table each group takes:

| cue type | terms | what it is | reading |
|---|---|---|---|
| **Reasoning frame** (4) | `thought ll`, `thought to`, `thought since`, `ll` | The trace prints the agent's chain of thought as `Thought: I'll …` / `Thought: Since …`. | **The strongest group, and the most suspicious.** It is not evidence about the failure; it is evidence that this step *has a written rationale at all*. Decisive steps are the ones agents reason out loud about. |
| **Justification** (4) | `since`, `so`, `since the`, `already` | Causal connectives inside the rationale. | The same effect one level down: a step that argues for itself is more often the step that went wrong. |
| **Conclusion verb** (3) | `yields`, `suggestion`, `identified` | Words that close a line of work — *"this yields"*, *"my suggestion"*. | The "reasoning stops here" cue arXiv:2610.17747 describes, in literal words. |
| **Overconfidence** (2) | `confident`, `am confident` | *"I am confident in this finding and no further investigation is needed."* | **Never once in a non-decisive step on leak-free val (0 of 5,453).** The strongest clean signal in the table and the most interesting one for the paper: stating certainty predicts being wrong. |
| **Harness annotation** (4) | `repetitive loop`, `loop repeating`, `repeating go`, `repetitive` | A **meta-comment the trace harness wrote into the observation text**, e.g. *"Repetitive loop: repeating 'go to microwave 1' 3 times"*. | ⚠️ **A second, softer leak — see §5.** This is not the agent's own output; it is the data generator describing the failure in the input the model is shown. |
| **Loop / repetition** (2) | `keeps`, `repeating` | The agent itself noticing it is going in circles. | A genuine failure mode (ALFWorld action loops), legitimately learnable. |
| **Agent name** (2) | `websurfer`, `websurfer please` | A Magentic-One agent name. | Framework-specific: it says *which framework*, not *which step*, and will not transfer. |
| **Domain / tooling** (3) | `df`, `placement`, `code web_search` | pandas dataframes, tool-call syntax. | Task-type markers (TableBench, web search), the same transfer problem. |
| **— length artefact** (6) | `the`, `that`, `in`, `this`, `it`, `please` | Function words with large coefficients and **lift ≈ 1**. | Not cues. They carry weight because TF-IDF with `sublinear_tf` leaves common terms with small, dense values, so the fit compensates with a large coefficient. Reporting coefficient rank alone would have passed these off as findings, which is why the occurrence counts are in the table. |

## 4. Three real examples

Leak-free val only, truncated, with the run id so anyone can re-read the whole trace with `uv run python scripts/callforge_show_diagnosis.py <run_id>`. All three are runs where the **probe's top-ranked step is the true decisive step** (it is on **756 of 840** leak-free val runs = 90.0%, which is the 90.1 recall@1 of `reports/rq1_baselines.md` up to that report's tie handling).

**(a) Overconfidence — `simpleqa_verified_magentic-one_0112`, step 4, P(decisive) = 0.998**

> *"Based on the information provided by the International Business Review (2008 Retrospective Article), it is clear that John Harry Dunning was awarded honorary doctorates in 2007 by the University of Reading and the University of Antwerp. I am confident in this finding and no further investigation is …"*

The cue is `am confident`, and the claim it introduces is the one that is wrong.

**(b) Harness annotation — `alfworld_alfagent_0129`, step 7, P(decisive) = 0.925**

> *"Action: close microwave 1 Observation: You close the microwave 1. Repetitive loop: repeating 'go to microwave 1' 3 times"*

`Repetitive loop:` is not something the agent said. It is the generator's own description of the fault, sitting inside the observation the model reads.

**(c) Loop recognised by the agent — `alfworld_alfagent_0048`, step 18, P(decisive) = 0.991**

> *"Action: go to microwave 1 Observation: You arrive at microwave 1. The microwave 1 is closed. Earlier I saw that the microwave 1 was the appliance holding the heated food setup, so that's the right place to finish making this apple hot. Since I'm already carrying apple 1, heading straight back to mic…"*

The cue `keeps` is in this step's text, further on than the 300-character cut, together with `since` and `already` — all of them in the agent's **own** retrospection. This is the legitimate version of (b): same failure mode, learned from what the agent wrote rather than from an annotation about it.

## 5. The finding this analysis adds, stated plainly

DEC-072 settled the `is_injected` marker: it is in **training and validation data only**, both test sets are clean by construction, and removing the affected runs moves the scorer **up** 1.8 points. That leak is closed.

**This analysis finds a second, weaker one of the same family, and it is worth saying out loud rather than leaving in a table: four of the top 30 n-grams (`repetitive loop`, `loop repeating`, `repeating go`, `repetitive`) come from a harness-written annotation in the observation text, not from agent output.** Three things keep it small, and none of them make it nothing:

1. **It is tiny.** 5 decisive steps out of 839 on leak-free val (0.6%), against 0 of 5,453 non-decisive steps. It cannot be carrying a 3.7-point gap.
2. **It is not covered by `runs.leak_marker`,** which matches `is_injected` / `is_replayed` only. These runs count as "leak-free" in every table this project publishes, including the one above.
3. **It is a plain string, so it is cheap to measure** — the same kind of scan `agentdoctor leak-scan` already runs.

**What I have not done:** extended `leak_marker` to cover it. That would change a DEC-072 quantity that four reports and the paper draft already quote, on my own initiative, over 5 validation runs. It belongs with **Q-N** as an M4 diagnostic — the leak-free refit is exactly where a second annotation pattern should be measured and, if it matters, reported as its own condition. **Flagged, not changed** (the same call as DEC-074's reserve, for the same reason).

## 6. What the paper can honestly claim from this

- The TF-IDF advantage is **real and lexical**, and the words are nameable: reasoning frames, justification connectives, conclusion verbs and stated confidence.
- The single most striking clean cue is **overconfidence** — `confident` / `am confident` occurs in 7.0% of decisive steps and **0%** of the rest.
- **At least three groups will not transfer**: agent names, task-domain tooling, and the harness annotation. A probe that leans on `websurfer` and `df` is reading the framework and the dataset, not the failure. This is the quantified version of the limitation the paper already states.
- **A coefficient ranking alone would have misled**: 6 of the top 30 terms are function words with lift ≈ 1. Any paper quoting "the probe's strongest terms" without occurrence counts is quoting the regulariser.

**Scope, repeated because it matters:** validation, in-domain, one seed, one split, probe fitted on train including the leaked runs (DEC-072's scope limit). Nothing here is a test-set result and nothing here is frozen.
