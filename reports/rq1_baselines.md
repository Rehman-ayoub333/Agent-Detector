# RQ1 cue-controlled baselines (DEC-071)

Generated 2026-12-15 14:07 UTC · `agentdoctor cue-controls` · **$0.00, no LLM call, no network**.

Two published audits of this benchmark family say a step ranker must be shown to beat more than chance:

- **Structural Baselines Matter** (arXiv:2610.16661, preprint 2026) — simple position rules score close to several published methods, so *always-first* and *always-last* are mandatory rows.
- **Auditing Failure Attribution** (arXiv:2610.17747, preprint 2026) — on Who&When Pro a TF-IDF classifier finds the injected step 95-100% of the time in some systems, because injection leaves a "reasoning stops here" cue, and fine-tuned judges drop 31-99 points when it is removed.

Both claims are quoted from `docs/paper/AgentDoctor_publication_file.pdf` (checked 14 Dec 2026), Part 2 §1; the figures are **as reported by those authors and not re-run here**.

> **Validation, in-domain.** Every number below is on Who&When Pro `val` and `routerfit`. DEC-060 holds every test-set metric until after the router freeze, and `guard_against_test_sets` enforces it in code. M1 already measured B0 collapsing from 36.9% on val to 2.7% on Who&When, so these are an upper bound on what transfers.

## 1. The table

Recall@k, averaged over runs, with a percentile bootstrap 95% CI over runs (DEC-025, 10,000 resamples, seed 42) — **the same `evaluate_ranking` and `bootstrap_ci` the scorer report uses**. `k_rel` is DEC-067's production width, `max(2, ceil(0.10 x n_steps))`, applied per run.

### validation (`val`, 915 runs)

| row | recall@1 | recall@3 | recall@k_rel |
|---|---|---|---|
| B0 (position prior) | 37.1 [34.0, 40.2] | 75.8 [73.1, 78.6] | 65.1 [62.0, 68.2] |
| B1 (rules + B0) | 38.1 [35.0, 41.2] | 76.4 [73.5, 79.1] | 65.1 [61.9, 68.3] |
| length-only scorer | 62.8 [59.7, 65.9] | 88.5 [86.4, 90.6] | 81.7 [79.2, 84.2] |
| always-first step | 0.0 [0.0, 0.0] | 36.9 [33.8, 39.9] | 12.0 [10.0, 14.2] |
| always-last step | 36.3 [33.2, 39.4] | 75.8 [73.1, 78.6] | 65.1 [62.0, 68.2] |
| TF-IDF + logistic regression | 90.5 [88.5, 92.3] | 97.6 [96.5, 98.6] | 96.3 [95.0, 97.5] |
| cue detector ("reasoning stops here") | pending | pending | pending |
| label-leak detector (`is_injected`) | 45.3 [42.1, 48.5] | 76.6 [73.7, 79.3] | 70.1 [67.2, 73.1] |
| scorer without text features | 58.4 [55.1, 61.7] | 87.2 [85.0, 89.3] | 81.5 [79.0, 83.9] |
| full scorer (v1, frozen) | 84.6 [82.2, 86.9] | 97.0 [95.8, 98.1] | 94.7 [93.2, 96.2] |

### router-fit (`routerfit`, 100 runs)

| row | recall@1 | recall@3 | recall@k_rel |
|---|---|---|---|
| B0 (position prior) | 24.0 [16.0, 33.0] | 63.0 [54.0, 72.0] | 59.0 [49.0, 68.0] |
| B1 (rules + B0) | 22.0 [14.0, 30.0] | 63.0 [54.0, 72.0] | 56.0 [46.0, 66.0] |
| length-only scorer | 64.0 [54.0, 73.0] | 88.0 [81.0, 94.0] | 80.0 [72.0, 87.0] |
| always-first step | 0.0 [0.0, 0.0] | 32.0 [23.0, 41.0] | 13.0 [7.0, 20.0] |
| always-last step | 21.0 [13.0, 29.0] | 63.0 [54.0, 72.0] | 59.0 [49.0, 68.0] |
| TF-IDF + logistic regression | 81.0 [73.0, 88.0] | 95.0 [90.0, 99.0] | 92.0 [86.0, 97.0] |
| cue detector ("reasoning stops here") | pending | pending | pending |
| label-leak detector (`is_injected`) | 24.0 [16.0, 33.0] | 63.0 [54.0, 72.0] | 59.0 [49.0, 68.0] |
| scorer without text features | 65.0 [56.0, 74.0] | 86.0 [79.0, 92.0] | 83.0 [75.0, 90.0] |
| full scorer (v1, frozen) | 85.0 [78.0, 92.0] | 96.0 [92.0, 99.0] | 93.0 [88.0, 97.0] |

## 2. What the table says

On validation the full scorer reaches recall@1 **84.6 [82.2, 86.9]**. Every comparison below is against that, in points, on val:

- **always-first step** reaches recall@1 0.0 [0.0, 0.0], **84.6 points behind** the full scorer.
- **always-last step** reaches recall@1 36.3 [33.2, 39.4], **48.2 points behind** the full scorer.
- **length-only scorer** reaches recall@1 62.8 [59.7, 65.9], **21.8 points behind** the full scorer.
- **scorer without text features** reaches recall@1 58.4 [55.1, 61.7], **26.1 points behind** the full scorer.
- **TF-IDF + logistic regression** reaches recall@1 90.5 [88.5, 92.3], **5.9 points ahead of** the full scorer.
- **label-leak detector (`is_injected`)** reaches recall@1 45.3 [42.1, 48.5], **39.3 points behind** the full scorer.

### The three things this table settles

**1. The TF-IDF probe beats the frozen scorer.** 90.5 [88.5, 92.3] against 84.6 [82.2, 86.9] at recall@1, +5.9 points, and the two confidence intervals do not overlap. A bag of words over each step's text, with no position, no agent, no embedding and no gradient boosting, localises the decisive step **better** than the 44-feature ranker. arXiv:2610.17747 reported exactly this on Who&When Pro and it reproduces here. The scorer's recall is therefore not evidence that the scorer understands the failure.

**2. Two-thirds of recall@1 survives with no text at all.** Position, agent and step-kind features alone reach 58.4 [55.1, 61.7], i.e. 69% of the full scorer's recall@1, so the text features are worth 26.1 points on top of trace shape. That difference is an **upper bound** on what reading the text contributes, not a measurement of understanding: position is itself a cue (arXiv:2610.16661), so the text-free row is not cue-free either.

**3. Part of the benchmark's input contains the answer verbatim.** See §3 — this was not a cue but a literal label, and it was found by reading the TF-IDF probe's own coefficients.

## 3. A label leak in the input text, found 15 Dec 2026

> **This was not looked for. It was found by printing the TF-IDF probe's strongest terms, two of which were the bigrams `is_injected true` and `true is_replayed`.**

In the `debate` and `dylan` frameworks a step's `content` is a serialised per-agent turn list that still carries the injection harness's own flags. The literal string `'is_injected': True` therefore appears **inside the text the scorer and both LLM arms are shown**, on the decisive step:

| set | runs | runs carrying the flag | first flagged step **is** the labelled step | share of the set | frameworks |
|---|---:|---:|---:|---:|---|
| `train` | 4,376 | 420 | 420 (100% of flagged) | 9.6% | debate 311, dylan 109 |
| `val` | 915 | 75 | 75 (100% of flagged) | 8.2% | debate 60, dylan 15 |
| `routerfit` | 100 | 0 | 0 (0% of flagged) | 0.0% | — |

Read the fourth column carefully: **every single run that carries the flag carries it on the labelled step, and on no other step first**. The precision is 100%, not approximately. This is not a surface cue of the kind arXiv:2610.17747 describes — a model that greps for one fixed string is a perfect oracle on that slice of the data.

Three consequences, stated plainly:

1. **Up to 8.2 points of the scorer's validation recall@1 could come from this string**, because that is the share of val whose answer is written in its own input. The leak detector row in §1 measures the effect directly: it is B0's ranking plus this one regex.
2. **The frozen prompt is affected too, not just the scorer.** DEC-069 froze the prompt template, not the trace text it renders, and the cheap and strong arms are shown step content verbatim. Any A1/A2 number on an affected run may be a read, not a diagnosis.
3. **`routerfit` is clean** (0 of 100 runs carry the flag), which is why the TF-IDF probe's margin shrinks there. That is a coincidence of sampling, not a property of the set, and it means router-fit numbers are not contaminated by this particular leak.

**Nothing has been changed in response.** Stripping the flag would alter the text the frozen prompt renders and would invalidate the strong arm's completed runs, so it is Rehman's call, not a repair to be made quietly mid-session. See `docs/PROGRESS.md` §7 Q-L for the decision this needs and the options.

## 4. How each row is built

| row | definition | fitted on |
|---|---|---|
| B0 | steps ordered by distance from the learned label position (relative position 0.975) | WWP train |
| B1 | first tool-error step, else first exact-duplicate step, else B0; the rule's pick on top, B0's order underneath | WWP train (its B0 fallback) |
| length-only scorer | the same LGBMRanker on `n_chars`, `n_lines`, `chars_over_run_median` only (DEC-068) | WWP train |
| always-first step | steps in trace order, step 0 on top (arXiv:2610.16661) | nothing |
| always-last step | steps in reverse trace order, final step on top (arXiv:2610.16661) | nothing |
| TF-IDF + logistic regression | per-step TF-IDF (1-2 grams, sublinear tf, min_df 3, 50,000 features) + balanced logistic regression, ranked by P(decisive step) (arXiv:2610.17747) | WWP train |
| cue detector ("reasoning stops here") | **pending, not implemented** | — |
| label-leak detector | the step whose text contains `'is_injected': True` on top, B0's order underneath; found 15 Dec 2026, see §3 | nothing |
| scorer without text features | the same LGBMRanker on position, agent and step-kind features only (14 of 44) | WWP train |
| full scorer (v1, frozen) | `models/scorer_lgbm_v1.txt`, re-read not retrained | WWP train |

### The text ablation, exactly

**Kept (14):** `step_idx`, `rel_pos`, `n_steps`, `is_first`, `is_last`, `steps_remaining`, `agent_changed`, `agent_step_share`, `agent_first_appearance`, `is_final_answer_agent`, `n_agents`, `is_tool_call`, `is_tool_result`, `is_message`

**Dropped (30):** the length/hedging/negation counts, the three regex rules, the four cosines and the 16 PCA components — every feature computed from the step's own text.

Both ablations are fitted at the frozen v1 grid point (leaves 31, lr 0.05, min_child 30) with early stopping on val NDCG@3, which is how the DEC-068 length-only row was produced, so the comparison is about features only. Early stopping watches val, so these two rows are **not** clean held-out numbers for themselves; they are deliberately generous to the ablation, which only strengthens a finding that the ablation loses.

The TF-IDF probe was fitted on 30,833 train step rows from 4,373 runs. Its 12 strongest terms for P(decisive step):

    thought ll (+7.27), the (+6.39), thought to (+6.24), thought since (+5.89), since (+5.60), df (+5.28), that (+5.21), ll (+4.81), is_injected true (+4.64), true is_replayed (+4.64), so (+4.56), in (+4.31)

## 5. The "reasoning stops here" detector is pending, not built

**Status: pending.** The publication file (docs/paper/AgentDoctor_publication_file.pdf, checked 14 Dec 2026) states only *that* a 'reasoning stops here' cue exists and that a TF-IDF classifier exploits it (Part 2 section 1, 'Papers that question the benchmarks'; and G4). It gives no definition of the detector: not the cue's surface form, not the window it is measured over, not the decision rule, not whether it is a rule or a trained model. Implementing it from that description would mean inventing a method and attributing it to arXiv:2610.17747. Deferred until the paper itself is read.

The TF-IDF row above is the part of arXiv:2610.17747 that *is* defined precisely enough in the publication file to implement, and it probes the same cue indirectly: if the cue is lexical, a bag-of-words model is exactly what finds it.

## 6. What this does not change

DEC-071 adds baselines. It changes no frozen item: not the prompts or their hashes (DEC-069), not the filter width (DEC-067), not the splits, not the models, not the scorer artefact, and not the dates. No row here is a test-set number (DEC-060).

Wall clock 183.4 s. Cost $0.00.
