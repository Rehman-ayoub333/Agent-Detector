# AgentDoctor

**When is a cheap model enough? Cost-aware escalation for failure attribution in LLM multi-agent systems.**

[![CI](https://github.com/Rehman-ayoub333/Agent-Doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/Rehman-ayoub333/Agent-Doctor/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Prompt freeze](https://img.shields.io/badge/prompt%20freeze-v1-informational.svg)](configs/frozen.yaml)
![Status](https://img.shields.io/badge/status-active%20research-orange.svg)

## The result

AgentDoctor works out which agent, and at which step, a failed LLM agent run went wrong, and it
prices that diagnosis instead of reporting accuracy alone. **On planted errors the escalation policy
works**: on the Who&When Pro test set it is 10.8 points more accurate than always calling the strong
model, at 38% of its cost. **On two separate sets of real, human-labelled errors it fails** — on
Who&When and again on a disjoint tool-use benchmark it is *less* accurate than always-strong while
costing about as much, and its routing is worth no more than escalating as many runs at random.

| Test set | Errors | Runs | Router | Always strong | Always cheap | Random, same rate | Cost vs always-strong |
|---|---|---:|---:|---:|---:|---:|---:|
| **Test B** — Who&When Pro | planted | 120 | **90.0%** | 79.2% | 75.8% | 76.7% (at 25%) | **38.1%** |
| **Test A** — Who&When | real | 184 | 33.7% | 35.9% | 23.4% | 34.6% (at 90%) | 103.1% |
| **Test 3** — TrajErrBench (tau2) | real | 280 | 33.9% | 35.0% | 21.4% | 33.6% (at 90%) | 91.2% |

Step-attribution accuracy, one escalation policy frozen before any test label was read and applied
unchanged to all three sets. Confidence intervals, costs per run and the pre-specified verdicts are
in [`reports/m4_results.md`](reports/m4_results.md) (Tests A and B) and
[`reports/third_dataset.md`](reports/third_dataset.md) (Test 3).

## Abstract

When a multi-agent LLM system fails, someone has to work out which agent went wrong and at which
step. Published methods answer that question with large language models and report accuracy while
leaving the cost of the diagnosis itself unmeasured. AgentDoctor treats cost as a result in its
own right: a free gradient-boosted step scorer narrows a trace to a handful of candidate steps, a
cheap model diagnoses most runs, and an **escalation policy** sends a run to a strong model only
when the evidence says the cheap answer cannot be trusted. **The headline is split, and the negative
half is the larger finding:** the policy beats always calling the strong model on planted errors, by
10.8 points at 38% of its cost, and then fails on real human-labelled errors twice over — on
Who&When and again on a disjoint tool-use benchmark it is less accurate than always-strong, costs
about as much, and routes no better than escalating as many runs at random. Every number is reported
on a cost–accuracy curve rather than as a single accuracy figure, under a hard $20 budget with a
list-price ledger behind every call. The work is a BS Computer Science final year project at
Government College University Faisalabad, with a paper draft due March 2027.

## Related work

Cost-aware gating for failure attribution is already published, and we make **no priority claim**:
[arXiv:2612.08485](https://arxiv.org/abs/2612.08485) (5 December 2026) gates an LLM judge behind a
rule-based debugger on the same 184 Who&When runs, with a cheap-judge-to-strong-judge cascade, a
random gate at equal call budgets and a threshold fixed in advance. What is particular here is
narrower: a **learned** policy rather than a constant, **both** models priced in dollars rather than
compared by call count, and **planted and natural** errors rather than natural alone — the full
correction and the sweep behind it are in [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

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
| ResearchDesk | The project's own re-runnable app, for RQ3 | **Built 24 Dec 2026 (DEC-090); the clean-run pilot has run twice (DEC-094, re-run under DEC-095) — 120 dev-seed runs, no fault injection and no diagnosis yet.** | This repository (`src/agentdoctor/researchdesk/`) | MIT, as the code |
| **TrajErrBench (tau2-bench part, English)** | **The third dataset (DEC-099, 25 Dec 2026): real, human-labelled agent failures, used to ask whether the frozen router transfers.** 120 calibration / 280 test. | 400 runs, 11,709 steps | [THU-KEG/TrajDebug](https://github.com/THU-KEG/TrajDebug) @ `5b04f98`, [arXiv:2608.06346](https://arxiv.org/abs/2608.06346) | **Two, recorded separately:** MIT for TRAJDEBUG's code and its *annotations* (our label); the tau2-bench *task text and trajectories* are **not relicensed** and stay under upstream terms. Research reproduction only; nothing is redistributed (`reports/trajerrbench_check.md` §1) |

Splits are grouped by seed task and stratified by benchmark, so no task appears on both sides of
a split: `train 4376 · val 915 · test 943 · routerfit 100 · promptdev 30 · testB 120 · testA 184`,
plus the third dataset's `third_cal 120 · third_test 280` over 232 task groups.
Raw data is not committed; `data/raw/MANIFEST.json` records every file's size, SHA-256 and the
Hugging Face (or git) commit it came from. 23 runs were excluded for GAIA overlap with the test
benchmark; **the third dataset needed no exclusions — its overlap with both existing datasets is
zero at every band, maximum cosine 0.61.**

> ⚠️ **One agent, not a team.** Every TrajErrBench run is a single LLM agent with tools talking to
> a simulated user, so `is_multi_agent` is False on all 400 and the "which agent" half of failure
> attribution does not exist there. Only step attribution is measured on it.

## Current status

| Milestone | Scope | Share done |
|---|---|---|
| M1 | Data foundation, schema, splits, LLM client, cost ledger, first baselines | 100% |
| M2 | Step scorer, prompt iteration, frozen all-at-once baselines | 100% |
| M3 | Escalation policy and threshold sweep (RQ2) | 100% |
| M4 | Final runs and results | 90% |
| M5 | Paper draft (due 26 March 2027) | 70% |
| M6 | RQ3 and ResearchDesk | 30% |
| M7 | Dashboard | 0% |
| M8 | Final submission | 0% |

**Overall 67.0%; paper track (M1–M5) 91.4%.** Weights are DEC-059 rule 3: M1 10, M2–M5 15 each,
M6–M8 10 each. The third dataset is **finished**, not in flight: its 280 test labels were opened on
25 December 2026 and all three of DEC-099's tests are answered in
[`reports/third_dataset.md`](reports/third_dataset.md).

[`docs/PROGRESS.md`](docs/PROGRESS.md) is the authoritative status file and carries the session log.
What each partial percentage means — what was measured, corrected or dropped behind M4, M5 and M6 —
is in [`docs/STATUS_HISTORY.md`](docs/STATUS_HISTORY.md).

## Results

The headline is the table at the top of this page. The test sets were opened on 23 December 2026
(DEC-084) and the third on 25 December; the policy was **applied, never refitted**, and nothing —
the threshold, the margin, the baselines, the selection rule — was changed after the numbers were
seen. Four things a reader should not have to dig for:

- **The frozen router did not transfer**, and the second real-error set says the same thing as the
  first, which is what moves the claim from "it failed on Who&When" to "it did not transfer".
- **The cause is measured, not guessed**: the frozen step scorer's recall@3 is 96.0% on the
  calibration set and **35.4%** on Test A, and five of the nine escalation signals read that scorer.
  A policy built only from the four signals that never touch it also fails, so what the evidence
  supports is that the escalation **signal set as a whole** did not transfer.
- **RQ1 does not transfer either, and we report it.** On Test A the frozen scorer's recall@1 is
  **5.5%**, *below* the trivial always-first-step baseline at 11.0%.
- **Two findings in our own data are disclosed rather than buried**: a fault-injection marker
  (`'is_injected': True`) sits inside the text the models are shown on 8-11% of the planted splits
  (and on 0% of every test set, by construction), and a plain TF-IDF bag of words beats the step
  scorer in domain, 90.5 against 84.6 at recall@1.

**Full results, with every confidence interval, baseline, ablation, exploratory diagnosis and the
research-integrity audit: [`docs/RESULTS.md`](docs/RESULTS.md).** The generated sources are
[`reports/m4_results.md`](reports/m4_results.md),
[`reports/third_dataset.md`](reports/third_dataset.md),
[`reports/m4_exploratory.md`](reports/m4_exploratory.md) and
[`reports/rq1_baselines.md`](reports/rq1_baselines.md). The headline was independently recomputed by
`scripts/verify_m4.py`, which re-derives both test sets from the database and the frozen
coefficients without importing the analysis code.

![Cost against accuracy on both test sets](reports/figures/f1_cost_accuracy.png)

## Interface preview

![Dashboard mock-up: toggles for the kind of errors and for who answers, a flow showing 28 runs keeping the cheap answer against 252 sent to the strong model at 33.9% correct, and a bar chart putting the router at 33.9% beside always-strong 35.0%, always-cheap 21.4% and a random pick at 33.6%.](docs/assets/interface_overview.png)

*Interface design prototype. The dashboard is not built yet.*

The design and the page-by-page specification are in
[`docs/05b_frontend_spec.md`](docs/05b_frontend_spec.md) and
[`docs/05_dashboard_design.md`](docs/05_dashboard_design.md). Milestone M7 is at 0%; the numbers
drawn in the mock-up are the real ones from `reports/third_dataset.md`.

## Cost control

The budget is a hard constraint, not an estimate.

- **$20 total cap**, enforced in code: every call is projected before it is made and refused if it
  would breach the cap or its per-experiment allowance.
- **One entry point.** All model calls go through a single function that checks the budget, caches
  the response, and writes a row to the ledger whether the call succeeds or fails.
- **List-price accounting.** Reported cost is always the published list price, with dated prices in
  `configs/pricing.yaml` carrying their source URL and check date, so a provider's repricing
  cannot silently rewrite history. Batch-API calls are costed at the batch list price.
- **Spent so far: $8.6678 of $20** across 7,057 calls, leaving $11.3322. By model:
  `claude-sonnet-5-5` $5.5938 (964 calls, at the Batch API's half price, reconciled against the
  provider's own figures to the cent), `openai/gpt-oss-20b` $2.3748 and `openai/gpt-oss-120b`
  $0.5989, plus $0.1003 on a model retired in December. Per purpose: `test_arms` $6.3785 of its
  $8.00 cap and `routerfit_arms` $1.6648 of its $3.00. **No per-purpose cap has been breached.**
  Every one of the 2,292 calls that finished the experiment on 23 December was dry-run against its
  cap first.
- ⚠️ **The per-purpose caps no longer sum to $20, and that is recorded rather than tidied away.**
  DEC-004's original six do (and still do); DEC-099 added three more worth $7.19 for the third
  dataset, so the column totals $27.19. **A per-purpose cap can only ever refuse a call sooner
  than the global one, never later**, so an over-summing column cannot let money escape — it can
  only make two groups compete for the same dollar, which the $20 global cap then settles. Three
  tests pin all of that. The four *finished* purposes are deliberately not shrunk to make the
  column add up, because a cached replay still projects its worst case before it reaches the
  cache, and a cap trimmed to exactly what was spent would refuse a $0.0000 re-run of a frozen arm.
- **The cheap model's $2.1280 was list price on a free tier until 23 December, and is real money
  after it.** Groq's free tier bills $0 and was charged at list price anyway (DEC-014), which is
  conservative in the right direction; the Developer tier that took effect on 23 December (DEC-086)
  bills for real, so the convention and the invoice now agree.
- **The tier is measured, not assumed, and re-measured when it might have changed.** One live
  call's `x-ratelimit-*` headers gave **8,000 tokens per minute** and **100 requests per day** on
  14, 18 and 22 December; on **23 December 2026** the same probe
  (`scripts/groq_tier_probe.py`) read **250,000 tokens per minute** and **500,000 requests per
  day**, so the Developer tier had taken effect (DEC-086). The free tier's
  200,000-tokens-per-day limit appeared in no header and came from the provider's own refusal
  message; the paid tier reports no per-day token limit at all, so the value in
  `configs/models.yaml` is labelled as a **self-imposed** ceiling rather than a measurement, and
  the binding guards are the per-purpose USD caps. While the free tier was in force the cheap arm
  advanced about 40 calls a day and no faster, which is why it took three weeks to get most of the
  way through Test A and one afternoon to finish everything else.

Run `agentdoctor budget` for the live figure and `agentdoctor strong project` for the projection;
neither makes an API call.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies are fully pinned.

```bash
git clone https://github.com/Rehman-ayoub333/Agent-Doctor.git
cd Agent-Doctor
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
  howpublished = {\url{https://github.com/Rehman-ayoub333/Agent-Doctor}}
}
```

## Licence

Code is released under the [MIT Licence](LICENSE). The datasets keep their own licences; see the
Datasets table above.

## Author

**Rehman Ayoub** — BS Computer Science, Government College University Faisalabad (2026–27).
GitHub: [@Rehman-ayoub333](https://github.com/Rehman-ayoub333) ·
Repository: [Agent-Doctor](https://github.com/Rehman-ayoub333/Agent-Doctor)

---

*History: the strong arm originally used a Gemini model. It was replaced in December 2026 because
the free tier allowed 20 requests per day and the paid tier required a prepayment larger than the
project's entire budget (DEC-064).*
