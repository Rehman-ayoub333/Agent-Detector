# AgentDoctor

**When is a cheap model enough? Cost-aware escalation for failure attribution in LLM multi-agent systems.**

[![CI](https://github.com/Rehman-ayoub333/Agent-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Rehman-ayoub333/Agent-Detector/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Prompt freeze](https://img.shields.io/badge/prompt%20freeze-v1-informational.svg)](configs/frozen.yaml)
![Status](https://img.shields.io/badge/status-active%20research-orange.svg)

## Abstract

When a multi-agent LLM system fails, someone has to work out which agent went wrong and at which
step. Published methods answer that question with large language models and report accuracy while
leaving the cost of the diagnosis itself unmeasured. AgentDoctor treats cost as a first-class
result: a free gradient-boosted step scorer narrows a trace to a handful of candidate steps, a
cheap model diagnoses most runs, and an **escalation policy** sends a run to a strong model only
when the evidence says the cheap answer cannot be trusted. Every number is reported on a cost–accuracy curve rather
than as a single accuracy figure, and the whole study runs under a hard $20 budget with a
list-price ledger behind every call. The work is a BS Computer Science final year project at
Government College University Faisalabad, with a paper draft due March 2027.

## Why this matters

Failure attribution is the step between "the agent system failed" and "here is what to change", and
right now it is expensive enough that nobody runs it twice. The published methods reach about
50-55% exact-step accuracy on Who&When by spending *more* frontier-model calls, and several report
no cost at all — so a practitioner cannot tell whether a method is better or merely more expensive,
and a team running a thousand failed traces a week cannot act on any of it. The cheap model here
costs **7.5x less per run** than the strong one and is only **9.0 points** behind it on the
calibration set. If an escalation policy can tell which runs fall in that 9-point gap, diagnosis
becomes something you run on every failure instead of on the ones you can afford. If it cannot,
that is worth knowing too, and this repository is set up to report that outcome with the same care
as a positive one.

## Research questions

| | Question | Measured by |
|---|---|---|
| **RQ1** | How well can a cheap step scorer, with no LLM calls, narrow down the failing step? | recall@k against position-only and rule-based baselines, and against a length-only ablation |
| **RQ2** (main) | Using the scorer's confidence and the cheap model's answer to decide when to escalate, what cost–accuracy trade-off is reachable, compared with cheap-only, strong-only and fixed top-k filtering? | dollars per run against step and agent accuracy, swept over the escalation threshold |
| **RQ3** | On a re-runnable test application, do attribution-guided fixes repair failures more often than simply re-running the task? | fix success rate on the project's own app only |

RQ1 and RQ2 belong to the March 2027 paper. RQ3 belongs to the June 2027 final report.

## Method overview

```mermaid
flowchart LR
    T["Failed run<br/>task + agent steps"] --> S["Step scorer<br/>LightGBM ranker<br/>44 features, no LLM"]
    S --> F["Top-k filter<br/>k = max(2, ceil(0.10 n))"]
    F --> C["Cheap model<br/>Groq gpt-oss-20b"]
    C --> R{"Escalation policy<br/>escalate?"}
    R -- "confident" --> O["Diagnosis<br/>agent, step, failure type"]
    R -- "uncertain" --> G["Strong model<br/>Claude Sonnet 5.5<br/>Message Batches API"]
    G --> O
    O --> L["Cost ledger<br/>tokens and list price per call"]
```

The scorer is trained once and costs nothing to run. The filtered view keeps the task, the agent
list, the scorer's top-k steps and their neighbours, with original step numbers preserved so a
filtered answer stays comparable with a full-log answer. Prompts are capped and trimmed to a
measured token budget, identically for both model arms, so the comparison between them is about
the models and not about the prompt. The escalation policy is the subject of RQ2 and is built in
Milestone 3. Two variants are studied: a **pre-call escalation policy**, which decides from the
scorer's signals alone whether to skip the cheap model entirely, and a **post-call (cascade)
escalation policy**, which reads the cheap model's own answer before deciding.

> ML papers call this a *router* [RouteLLM]; it is a software decision rule, not a network device.
> The code, the CLI (`agentdoctor router ...`), the database values and the split file
> `routerfit.txt` keep the shorter name, because those artefacts are frozen for reproducibility.

## Datasets

| Dataset | Role here | Size used | Source | Licence |
|---|---|---|---|---|
| Who&When | **Test only.** Never trained on, never tuned against. | 184 runs, 4,092 steps | [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) | See the dataset card; not independently recorded in this repository |
| Who&When Pro (text split) | Train, validation, the calibration set (router-fit), prompt development | 6,257 runs, 44,212 steps | [Leoxx/whowhen_pro](https://huggingface.co/datasets/Leoxx/whowhen_pro) | CC BY 4.0 (confirmed on the card, `reports/week1_checks.md` §1.9) |
| ResearchDesk | The project's own re-runnable app, for RQ3 | Not built yet; from April 2027 | This repository (`app/`) | MIT, as the code |

Splits are grouped by seed task and stratified by benchmark, so no task appears on both sides of
a split: `train 4376 · val 915 · test 943 · routerfit 100 · promptdev 30 · testB 120 · testA 184`.
Raw data is not committed; `data/raw/MANIFEST.json` records every file's size, SHA-256 and the
Hugging Face commit it came from. 23 runs were excluded for GAIA overlap with the test benchmark.

## Current status

| Milestone | Scope | Share done |
|---|---|---|
| M1 | Data foundation, schema, splits, LLM client, cost ledger, first baselines | 100% |
| M2 | Step scorer, prompt iteration, frozen all-at-once baselines | 95% |
| M3 | Escalation policy and threshold sweep (RQ2) | 85% |
| M4 | Final runs and results | 5% |
| M5 | Paper draft (due 26 March 2027) | 10% |
| M6 | RQ3 and ResearchDesk | 0% |
| M7 | Dashboard | 0% |
| M8 | Final submission | 0% |

**Overall 39.3%; paper track (M1-M5) 56.1%.** `docs/PROGRESS.md` is the authoritative status file.

What those partial numbers do and do not mean:

- **M2 at 95%** - the step scorer is trained, gated and frozen by hash; the prompt is frozen
  (`prompt-freeze-v1`, 13 December 2026); the strong arm has run on all three sets; the cheap arm
  is running one free-tier day at a time and is **not finished** (seed 0: calibration set complete
  at 100/100, Test B complete at 120/120 and Test A at 116 of 184; two further seeds not
  started; estimated completion 15 January 2027). What remains in M2 is calendar time, not work.
- **M3 at 85% - the escalation policy is FROZEN** (`policy-freeze-v1`, 22 December 2026): the
  post-call cascade at **τ = 0.80**, written into `configs/frozen.yaml` with the sha256 of both
  calibration artefacts and tagged on the commit that holds it. Everything it needed is in place:
  both filtered arms complete on the calibration set (A4 on 18 December, A3 on 21 December at
  100/100 with 1.0% abstentions), the calibration procedure built to the frozen specification and
  run for real (`agentdoctor router fit`, offline, no test label read), both policies fitted with
  5-fold cross-fitted probabilities, the threshold swept 0 to 1 in steps of 0.01, every point
  priced from the ledger by arm, and each policy matched against a random-escalation control at its
  own rate. The ten mechanical preconditions are checked by `agentdoctor policy check`, not
  recalled (`docs/FREEZE_CHECKLIST.md`). It is **not higher than 85%** because the frozen policy
  has not yet been *applied* to anything: the test sets open in M4, under DEC-060.
- **M4 at 5%** - the pre-registered analysis is written and tested, and `agentdoctor analysis
  --dry` lists exactly which inputs it still needs. **Four of its twelve arm-by-set cells are
  ready, four partial, four missing** - the filtered arms have not run on either test set, and the
  cheap arm is still advancing one free-tier day at a time. No test metric has been computed.
- **M5 at 10%** - six of the paper draft's nine sections are written and all 28 references are in
  place, with every arXiv ID verified against the arXiv API (`reports/reference_check.md`). §9 now
  carries both disclosed deviations, including the operating-point rule amended before the freeze
  (DEC-082). The abstract, the RQ2 results and the conclusion are placeholders.

No test-set accuracy has been computed, for any system, by design.

## Results so far

> **No test-set number appears below, and none has been computed for any system.** The project's
> own rules held every test metric back until the escalation threshold was frozen, which happened
> on 22 December 2026 (`policy-freeze-v1`). The test sets stay closed until the pre-registered
> analysis has every input it needs — `agentdoctor analysis --dry` says which are still missing —
> and the evaluation code raises an exception rather than scoring a test split before then. What
> follows is: diagnosis results on 30 prompt-development traces, step-scorer results on the
> validation split, and the calibration the policy was fitted on. All in-domain.

Every result below, at a glance — **split, size and what it is allowed to support**:

| Result | Split | n | Status |
|---|---|---:|---|
| Diagnosis accuracy, both arms | prompt-dev (a sample of validation) | 30 | in-domain, **not test** |
| RQ1 step-scorer ranking | validation | 915 | in-domain, **not test** |
| Escalation headroom | calibration set (router-fit) | 100 | exploratory, full-log arms, **not test** |
| The escalation calibration (frozen τ) | calibration set (router-fit) | 100 | fitted on this set, **not test** |
| Anything on Test A or Test B | — | — | **not computed, by rule** |

Diagnosis on the 30 prompt-development traces, with 95% bootstrap confidence intervals
(`reports/prompt_dev.md`):

| System | Step exact | Agent | Invalid / abstain |
|---|---|---|---|
| Cheap arm (`gpt-oss-20b`) | 66.7% [50.0, 83.3] | 73.3% [56.7, 90.0] | 0% |
| Strong arm (`claude-sonnet-5-5`) | 80.0% [63.3, 93.3] | 86.7% [73.3, 96.7] | 0% |
| B1 heuristic baseline | 26.7% [10.0, 43.3] | 40.0% [23.3, 56.7] | — |
| B0 last-step prior | 23.3% [10.0, 40.0] | 36.7% [20.0, 53.3] | — |
| B0r random step | 10.0% [0.0, 23.3] | 30.0% [13.3, 46.7] | — |

### RQ1: the step scorer against cue-controlled baselines

Validation split, 915 runs, no LLM calls and no cost. Recall@1 with a 95% bootstrap confidence
interval over runs. Every row is a ranking over the run's steps, measured with the same code, so
the rows are comparable. Reported twice: on all runs, and on the 840 runs whose text carries no
injection-harness marker (see Research integrity below). Source: `reports/rq1_baselines.md`.

| Row | recall@1 (all runs) | recall@1 (leak-free) |
|---|---|---|
| Always-first step (arXiv:2610.16661) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Always-last step (arXiv:2610.16661) | 36.3 [33.2, 39.4] | 39.6 [36.2, 42.8] |
| B0, position prior | 37.1 [34.0, 40.2] | 40.4 [37.1, 43.6] |
| B1, rules then B0 | 38.1 [35.0, 41.2] | 40.5 [37.2, 43.7] |
| Scorer without text features (14 of 44) | 58.4 [55.1, 61.7] | 59.1 [55.8, 62.3] |
| Length-only ablation (3 features) | 62.8 [59.7, 65.9] | 64.6 [61.4, 67.8] |
| **Step scorer (LightGBM, 44 features)** | **84.6 [82.2, 86.9]** | **86.4 [84.0, 88.7]** |
| TF-IDF plus logistic regression (arXiv:2610.17747) | **90.5 [88.5, 92.3]** | **90.1 [88.1, 92.1]** |

Three findings are reported here rather than left for a reviewer to notice:

1. **A TF-IDF bag of words beats the step scorer**, 90.5 against 84.6 at recall@1, with
   non-overlapping intervals. No position, no embeddings, no gradient boosting. The published
   audit arXiv:2610.17747 predicts exactly this on Who&When Pro and it reproduces here. The
   scorer's recall is therefore not evidence that the scorer understands the failure.
2. **Most of the recall survives with no text at all.** Position, agent and step-kind features
   alone reach 58.4, which is 69% of the full scorer's recall@1. Reading the text is worth at most
   26 points on top of trace shape, and that is an upper bound rather than a measurement, because
   position is itself a cue.
3. **These are in-domain numbers.** The same B0 baseline that reaches 36.9% on this validation
   split reaches 2.7% on Who&When, so the out-of-domain figure will be substantially lower.

### Headroom for escalation (calibration set (router-fit), 100 runs, no marker present)

What escalation could gain, measured from answers already paid for, at ledger list prices. The
escalation decision is per run. Source: `reports/router_headroom.md`.

| Reference policy | Step accuracy | Escalation rate | $ per run | Share of always-strong cost |
|---|---|---|---|---|
| Always cheap | 76.0 [67.0, 84.0] | 0% | $0.000848 | 13.3% |
| Always strong | 85.0 [78.0, 92.0] | 100% | $0.006368 | 100% |
| Oracle policy (uses the label; unreachable) | 91.0 [85.0, 96.0] | 24% | $0.002173 | 34.1% |
| Random policy at the same 24% rate | 78.0 [70.7, 85.1] | 24% | $0.002173 | 34.1% |

The strong model costs 7.5 times the cheap one per run, and the gap escalation has to work with is
9.0 points. The oracle sits 6.0 points above always-strong, because the cheap model gets some runs
the strong model misses. At 100 runs the oracle's interval and the random control's interval
overlap, so the calibration set alone cannot distinguish a good policy from a lucky one. **An exploratory
fit was run and is reported as no evidence that the signals work**: it clears the project's
threshold rule only because always-cheap is already at 99.3% of that threshold, it gains 1.0 point
by escalating 5 to 6% of runs, and it lands inside the random control's interval.

### The escalation calibration (calibration set (router-fit), 100 runs) — FROZEN 22 December 2026

The filtered arms the policy actually routes between, A3 → A4, fitted by `agentdoctor router fit`.
Offline, no API call, no test label read. Source: `reports/escalation_calibration.md`.

| Policy | Step accuracy | Escalation rate | $ per run | Share of always-strong cost |
|---|---|---|---|---|
| Always cheap (A3) | 75.0 [66.0, 83.0] | 0% | $0.000742 | 13% |
| Always strong (A4) | 82.0 [74.0, 89.0] | 100% | $0.005717 | 100% |
| Oracle policy (uses the label; unreachable) | 89.0 [83.0, 95.0] | 25% | $0.001986 | 35% |
| Random policy at the same 25% rate | 76.8 [69.3, 83.8] | 25% | $0.001986 | 35% |
| **Post-call cascade at τ = 0.80 (FROZEN)** | **87.0 [80.0, 93.0]** | **30%** | **$0.002457** | **43%** |
| Random policy at that same 30% rate | 77.2 [70.0, 84.2] | 30% | $0.002457 | 43% |

**The escalation signals work on this set: the cascade at τ = 0.80 scores 5 points above the strong
model while spending 43% of its cost** (Δ vs always-strong **+5.0 [+0.0, +10.0]**, paired, so it
clears the −5 point non-inferiority margin), and it beats random escalation at the same rate
(87.0 against 77.2).

**The policy is frozen** — `policy-freeze-v1`, 22 December 2026, commit `a0b0cd6`. The `policy:`
block in `configs/frozen.yaml` pins τ = 0.80, `cascade: true`, and the sha256 of both calibration
artefacts, so τ stays re-derivable from bytes a reader can check. Test metrics come next, and not
before (DEC-060).

**One deviation is disclosed with it.** Two of the project's own frozen documents specified the
operating point differently, and on this data they chose differently. The system specification's
rule (04 §3.5: the cheapest τ scoring at least 90% *of* the strong arm's accuracy) selects
**τ = 0.00** — escalate nothing — because 90% of 82.0% is a 73.8% floor the cheap arm clears on its
own at 75.0%. That point is not a router, its random-escalation control is identical to it by
construction, and its Δ of **−7.0 [−16.0, +2.0]** fails the project's own non-inferiority bar. The
master specification's success criterion — most accurate τ at ≤ 50% of always-strong cost, required
to beat the random control — selects the cascade at τ = 0.80 instead. **DEC-082 resolved the
conflict in favour of the master specification, before any test label was read, and nothing was
refitted:** both points were already on the pre-registered τ grid. Both rules and both policies are
reported in `reports/escalation_thresholds.json` and in the paper's §9.

## Research integrity

Two things found in this project's own data are reported here because a reader should not have to
find them in a decision log.

**A label marker inside the model's input.** The string `'is_injected': True` appears in the step
text that both the scorer and the language models are shown, on the labelled step, in the `debate`
and `dylan` frameworks - those serialise the fault-injection harness's own flags into a step's
content. It was found by printing the strongest coefficients of the TF-IDF baseline above. Counts
from `agentdoctor leak-scan`, a pure string match that reads no labels:

| Set | Runs | Carrying the marker | Share |
|---|---|---|---|
| train | 4,376 | 420 | 9.6% |
| val | 915 | 75 | 8.2% |
| Who&When Pro test | 943 | 102 | 10.8% |
| calibration set (router-fit), prompt-dev, Test A, Test B | 434 | 0 | 0% |

**Both test sets are clean by construction, not by luck.** Test A is Who&When, a different dataset
with natural failures and no injection harness. Test B is the Who&When Pro multi-agent sample, and
every `debate` and `dylan` run in the database is single-agent, so the two affected frameworks are
structurally excluded from it. The marker is deliberately **not** stripped, because removing it
would change the text a frozen prompt renders and invalidate completed, paid-for runs for no
test-set benefit; instead every affected metric is reported twice, as above.

**And the honest correction:** removing the marked runs makes the scorer *better*, not worse
(84.6 to 86.4). The scorer was not leaning on the marker. What survives is the first finding in
RQ1 above, which is about surface cues in general and not about this one string.

## Cost control

The budget is a hard constraint, not an estimate.

- **$20 total cap**, enforced in code: every call is projected before it is made and refused if it
  would breach the cap or its per-experiment allowance.
- **One entry point.** All model calls go through a single function that checks the budget, caches
  the response, and writes a row to the ledger whether the call succeeds or fails.
- **List-price accounting.** Reported cost is always the published list price, with dated prices in
  `configs/pricing.yaml` carrying their source URL and check date, so a provider's repricing
  cannot silently rewrite history. Batch-API calls are costed at the batch list price.
- **Spent so far: $4.1806 of $20** across 1,293 calls, leaving $15.8194. By model:
  `claude-sonnet-5-5` $3.6743 (660 calls, at the Batch API's half price,
  reconciled against the provider's own figures to the cent) and `openai/gpt-oss-20b` $0.4060
  (602 calls), plus $0.1003 on a model retired in December. Per purpose: `test_arms` $2.4398 of
  its $8.00 cap and `routerfit_arms` $1.3631 of its $3.00. **No per-purpose cap has been
  breached, and none is close.**
- **The cheap model's $0.4060 is list price, not money spent**: it runs on a free tier that bills
  $0. It is counted against the cap anyway, which is conservative in the right direction and keeps
  one number meaningful instead of two.
- **The free tier is measured, not assumed, and re-measured when it might have changed.** One live
  call's `x-ratelimit-*` headers give **8,000 tokens per minute** and **100 requests per day** —
  read on 14 and 18 December and again on **22 December 2026**, unchanged, which is how the
  account is known to be on the free tier still rather than the Developer tier
  (`scripts/groq_tier_probe.py`, DEC-083). The 200,000-tokens-per-day limit appears in no header
  and comes from the provider's own refusal message. Tokens per day is the binding constraint, so
  the cheap arm advances about 40 calls a day and no faster.

Run `agentdoctor budget` for the live figure and `agentdoctor strong project` for the projection;
neither makes an API call.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies are fully pinned.

```bash
git clone https://github.com/Rehman-ayoub333/Agent-Detector.git
cd Agent-Detector
uv sync                        # installs the pinned environment

cp .env.example .env           # then open .env and paste your keys
uv run agentdoctor keys        # reports set / missing / placeholder, never the value

uv run pytest                  # the full suite; live API tests are skipped by default
uv run ruff check .
```

Two keys are needed, and only for the arms that call a model:

| Variable | Used for | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | the cheap arm (`openai/gpt-oss-20b`) | [console.groq.com](https://console.groq.com/keys) |
| `ANTHROPIC_API_KEY` | the strong arm (`claude-sonnet-5-5`, Batch API) | [platform.claude.com](https://platform.claude.com/) |

Keys live only in `.env`, which is git-ignored and never read into a log or a report.

Useful commands, none of which spend money unless stated:

```bash
uv run agentdoctor data download         # fetch both datasets into data/raw/
uv run agentdoctor data build            # parse into SQLite, remove overlap, write splits
uv run agentdoctor scorer run --shift-checks   # train and evaluate the step scorer ($0)
uv run agentdoctor scorer score          # rebuild step_scores from the frozen scorer ($0)
uv run agentdoctor baselines             # the no-LLM baselines ($0)
uv run agentdoctor cue-controls          # the RQ1 cue-controlled baselines ($0)
uv run agentdoctor leak-scan             # the is_injected marker count per split ($0)
uv run agentdoctor router headroom       # reference escalation policies, calibration set ($0)
uv run agentdoctor data backfill-arm     # attribute old ledger rows to an arm ($0)
uv run agentdoctor freeze                # verify the freeze; non-zero on a violation
uv run agentdoctor budget                # spend so far, by purpose and by model
uv run agentdoctor arms run --arm A1 --set promptdev --dry-run   # project a run, call nothing
```

### See one diagnosis

To look at a single trace and the diagnoses already stored for it, with no API call and no cost:

```bash
uv run python scripts/callforge_show_diagnosis.py
uv run python scripts/callforge_show_diagnosis.py bigcodebench_macnet_0005
```

It opens the local database read-only and prints the trace, the scorer's ranking and what each
model arm answered. It needs `agentdoctor data build` to have been run first, because the database
is not committed.

## Repository layout

| Path | Contents |
|---|---|
| `src/agentdoctor/` | the package: data loading, scorer, diagnosis arms, LLM client, cost ledger, CLI |
| `docs/` | the specification and the decision log; `PROGRESS.md` is the status file |
| `configs/` | model roles, dated prices, and `frozen.yaml` (the prompt freeze) |
| `prompts/` | the frozen prompt and its few-shot examples |
| `reports/` | generated reports; every number quoted elsewhere comes from here |
| `tests/` | the test suite, including the freeze hash check |
| `data/` | datasets and the SQLite database (contents git-ignored, manifest committed) |
| `models/` | trained scorer artefacts |
| `results/` | experiment outputs |
| `app/` | reserved for ResearchDesk (RQ3, from April 2027) and the dashboard; empty so far |
| `logs/` | JSONL run logs (git-ignored) |
| `scripts/` | standalone helpers: the daily runner's scheduled task, the diagnosis viewer |
| `.github/` | CI workflow, issue templates, pull-request template |

Repository documentation: [CONTRIBUTING.md](CONTRIBUTING.md) (setup, tests, commit style),
[SECURITY.md](SECURITY.md) (how keys are handled and how to report a problem),
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md) (milestones and the
decisions behind them) and [CITATION.cff](CITATION.cff).

## Reproducibility notes

- **The prompt and the trained scorer are frozen, and the freeze is enforced.**
  `configs/frozen.yaml` records the SHA-256 of both prompt files and all four scorer artefacts; a
  paid run verifies them before spending anything, and the test suite repeats the hashes
  independently of the manifest, so editing a file *and* updating the manifest still fails. The
  output budgets, retry limits, pacing, prompt cap and filter width are frozen alongside, because
  each of them changes what the model sees. Verify with `agentdoctor freeze`.
- **Rebuilding never retrains.** `agentdoctor scorer score` repopulates the stored step rankings by
  loading the frozen model, never by refitting it, and a test reads that module's source to make
  sure it cannot. The frozen hashes still verifying after a rebuild is what proves it.
- **Deterministic where it can be.** Splits use seed 42 and their SHA-256 sums are committed and
  reproduced byte-identically; the scorer's grid search, PCA and scaler are fitted on the training
  split only. `temperature` is **not sent** to the strong model: Claude Sonnet 5.5 rejects a
  non-default sampling parameter, so determinism rests on the lowest effort setting and a strict
  JSON schema instead.
- **Results are not re-run to look better.** Reports are rebuilt from the database rather than from
  a transcript, so any number can be regenerated for free and traced to the calls that produced it.
  Failed calls stay in the ledger at $0 with their provider error text.
- **Test metrics are withheld by rule** until after the escalation-policy freeze, so no modelling choice can be
  made while a test number is visible.

## Roadmap

| Date | Milestone |
|---|---|
| **Done 18 December 2026** | A4, the strong filtered arm, on the calibration set (100/100) |
| ~21 December 2026 | A3, the cheap filtered arm, on the calibration set — **complete 21 December, 100 of 100, 1.0% abstentions** |
| 15 January 2027 | Cheap arm finishes all three seeds on the free tier (estimated, one day at a time) |
| As soon as A3 is complete | Escalation policy fitted and threshold swept; **the policy freeze now happens when its inputs exist, not on a fixed date** (DEC-080), with **7 February 2027** kept as the deadline. `docs/FREEZE_CHECKLIST.md` lists the preconditions; `agentdoctor policy check` verifies them |
| 1 February 2027 | Novelty re-check against new publications |
| 8 – 28 February 2027 | Final runs on Who&When and Who&When Pro; **results frozen 28 February** |
| **26 March 2027** | **Paper draft (RQ1, RQ2)** |
| April–May 2027 | ResearchDesk and the fix-and-rerun loop (RQ3) |
| May 2027 | Dashboard |
| **June 2027** | **Final report and submission** |

## Citation

The paper is in preparation and is not yet citable. Until it appears, please cite the software.
GitHub reads [`CITATION.cff`](CITATION.cff), so the *Cite this repository* button on the sidebar
gives you APA or BibTeX directly; that file is the authoritative metadata and the BibTeX below is
kept in step with it by hand.

```bibtex
@misc{ayoub2027agentdoctor,
  author       = {Ayoub, Rehman},
  title        = {AgentDoctor: Cost-Aware Escalation for Failure Attribution
                  in LLM Multi-Agent Systems},
  year         = {2027},
  note         = {BS Computer Science final year project,
                  Government College University Faisalabad. Paper in preparation.},
  howpublished = {\url{https://github.com/Rehman-ayoub333/Agent-Detector}}
}
```

## Licence

Code is released under the [MIT Licence](LICENSE). The datasets keep their own licences; see the
Datasets table above.

## Author

**Rehman Ayoub** — BS Computer Science, Government College University Faisalabad (2026–27).
GitHub: [@Rehman-ayoub333](https://github.com/Rehman-ayoub333) ·
Repository: [Agent-Detector](https://github.com/Rehman-ayoub333/Agent-Detector)

---

*History: the strong arm originally used a Gemini model. It was replaced in December 2026 because
the free tier allowed 20 requests per day and the paid tier required a prepayment larger than the
project's entire budget (DEC-064).*
