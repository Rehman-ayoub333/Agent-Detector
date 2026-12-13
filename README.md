# AgentDoctor

**When is a cheap model enough? Cost-aware escalation for failure attribution in LLM multi-agent systems.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Prompt freeze](https://img.shields.io/badge/prompt%20freeze-v1-informational.svg)](configs/frozen.yaml)
![Status](https://img.shields.io/badge/status-active%20research-orange.svg)

## Abstract

When a multi-agent LLM system fails, someone has to work out which agent went wrong and at which
step. Published methods answer that question with large language models and report accuracy while
leaving the cost of the diagnosis itself unmeasured. AgentDoctor treats cost as a first-class
result: a free gradient-boosted step scorer narrows a trace to a handful of candidate steps, a
cheap model diagnoses most runs, and a router escalates to a strong model only when the evidence
says the cheap answer cannot be trusted. Every number is reported on a cost–accuracy curve rather
than as a single accuracy figure, and the whole study runs under a hard $20 budget with a
list-price ledger behind every call. The work is a BS Computer Science final year project at
Government College University Faisalabad, with a paper draft due March 2027.

## Research questions

| | Question | Measured by |
|---|---|---|
| **RQ1** | How well can a cheap step scorer, with no LLM calls, narrow down the failing step? | recall@k against position-only and rule-based baselines, and against a length-only ablation |
| **RQ2** (main) | Using the scorer's confidence and the cheap model's answer to decide when to escalate, what cost–accuracy trade-off is reachable, compared with cheap-only, strong-only and fixed top-k filtering? | dollars per run against step and agent accuracy, swept over the router threshold |
| **RQ3** | On a re-runnable test application, do attribution-guided fixes repair failures more often than simply re-running the task? | fix success rate on the project's own app only |

RQ1 and RQ2 belong to the March 2027 paper. RQ3 belongs to the June 2027 final report.

## Method overview

```mermaid
flowchart LR
    T["Failed run<br/>task + agent steps"] --> S["Step scorer<br/>LightGBM ranker<br/>44 features, no LLM"]
    S --> F["Top-k filter<br/>k = max(2, ceil(0.10 n))"]
    F --> C["Cheap model<br/>Groq gpt-oss-20b"]
    C --> R{"Router<br/>escalate?"}
    R -- "confident" --> O["Diagnosis<br/>agent, step, failure type"]
    R -- "uncertain" --> G["Strong model<br/>Claude Sonnet 5.5<br/>Message Batches API"]
    G --> O
    O --> L["Cost ledger<br/>tokens and list price per call"]
```

The scorer is trained once and costs nothing to run. The filtered view keeps the task, the agent
list, the scorer's top-k steps and their neighbours, with original step numbers preserved so a
filtered answer stays comparable with a full-log answer. Prompts are capped and trimmed to a
measured token budget, identically for both model arms, so the comparison between them is about
the models and not about the prompt. The router is the subject of RQ2 and is built in Milestone 3.

## Datasets

| Dataset | Role here | Size used | Source | Licence |
|---|---|---|---|---|
| Who&When | **Test only.** Never trained on, never tuned against. | 184 runs, 4,092 steps | [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) | See the dataset card; not independently recorded in this repository |
| Who&When Pro (text split) | Train, validation, router fitting, prompt development | 6,257 runs, 44,212 steps | [Leoxx/whowhen_pro](https://huggingface.co/datasets/Leoxx/whowhen_pro) | CC BY 4.0 (confirmed on the card, `reports/week1_checks.md` §1.9) |
| ResearchDesk | The project's own re-runnable app, for RQ3 | Not built yet; from April 2027 | This repository (`app/`) | MIT, as the code |

Splits are grouped by seed task and stratified by benchmark, so no task appears on both sides of
a split: `train 4376 · val 915 · test 943 · routerfit 100 · promptdev 30 · testB 120 · testA 184`.
Raw data is not committed; `data/raw/MANIFEST.json` records every file's size, SHA-256 and the
Hugging Face commit it came from. 23 runs were excluded for GAIA overlap with the test benchmark.

## Current status

| Milestone | Scope | Share done |
|---|---|---|
| M1 | Data foundation, schema, splits, LLM client, cost ledger, first baselines | 100% |
| M2 | Step scorer, prompt iteration, frozen all-at-once baselines | 65% |
| M3 | Router and threshold sweep (RQ2) | 0% |
| M4 | Final runs and results | 0% |
| M5 | Paper draft (due 26 March 2027) | 0% |
| M6 | RQ3 and ResearchDesk | 0% |
| M7 | Dashboard | 0% |
| M8 | Final submission | 0% |

**Overall 19.8%; paper track (M1–M5) 28.2%.** The prompt is frozen as of 13 December 2026
(`prompt-freeze-v1`), which is the gate that allows the test-set runs to begin.
`docs/PROGRESS.md` is the authoritative status file.

## Results so far

> **These are prompt-development results on 30 traces, not test results.** They exist to show the
> pipeline works end to end and to check the invalid-answer rate before the prompt freeze. No
> test-set number is reported here, and none has been computed: the project's own rules hold test
> metrics back until after the router freeze, so that nothing can be tuned against them.

Diagnosis on the 30 prompt-development traces, with 95% bootstrap confidence intervals
(`reports/prompt_dev.md`):

| System | Step exact | Agent | Invalid / abstain |
|---|---|---|---|
| Cheap arm (`gpt-oss-20b`) | 66.7% [50.0, 83.3] | 73.3% [56.7, 90.0] | 0% |
| Strong arm (`claude-sonnet-5-5`) | 80.0% [63.3, 93.3] | 86.7% [73.3, 96.7] | 0% |
| B1 heuristic baseline | 26.7% [10.0, 43.3] | 40.0% [23.3, 56.7] | — |
| B0 last-step prior | 23.3% [10.0, 40.0] | 36.7% [20.0, 53.3] | — |
| B0r random step | 10.0% [0.0, 23.3] | 30.0% [13.3, 46.7] | — |

Step scorer on the validation split, no LLM calls and no cost (`reports/scorer_v1.md`):

| System | recall@1 | recall@3 | recall@k, relative k |
|---|---|---|---|
| LightGBM ranker | 84.6% [82.2, 86.9] | 97.0% [95.8, 98.1] | 94.7% [93.2, 96.2] |
| Length-only ablation | 62.8% [59.7, 65.9] | 88.5% [86.4, 90.6] | 81.7% [79.2, 84.2] |
| B0 last-step prior | 37.1% [34.0, 40.2] | 75.8% [73.1, 78.6] | 65.1% [62.0, 68.2] |

Two caveats are reported with these numbers rather than discovered later. First, they are
in-domain: the same baseline that reaches 36.9% on this validation split reaches 2.7% on Who&When,
because the two datasets place their failures differently, so the out-of-domain figure will be
substantially lower. Second, three length features alone recover much of the scorer's ranking
ability, which is why the length-only ablation is a required row in every scorer report.

## Cost control

The budget is a hard constraint, not an estimate.

- **$20 total cap**, enforced in code: every call is projected before it is made and refused if it
  would breach the cap or its per-experiment allowance.
- **One entry point.** All model calls go through a single function that checks the budget, caches
  the response, and writes a row to the ledger whether the call succeeds or fails.
- **List-price accounting.** Reported cost is always the published list price, with dated prices in
  `configs/pricing.yaml` carrying their source URL and check date, so a provider's repricing
  cannot silently rewrite history. Batch-API calls are costed at the batch list price.
- **Spent so far: $0.3729 of $20** across 128 calls. The remaining plan projects **$5.77**, from
  per-call tokens measured in the ledger rather than estimated.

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
uv run agentdoctor baselines             # the no-LLM baselines ($0)
uv run agentdoctor freeze                # verify the prompt freeze; non-zero on a violation
uv run agentdoctor budget                # spend so far, by purpose and by model
uv run agentdoctor arms run --arm A1 --set promptdev --dry-run   # project a run, call nothing
```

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

## Reproducibility notes

- **The prompt is frozen and the freeze is enforced.** `configs/frozen.yaml` records the SHA-256 of
  every prompt file; a paid run verifies them before spending anything, and the test suite fails if
  any frozen file changes. The output budgets, retry limits, pacing, prompt cap and filter width are
  frozen alongside the prompt, because each of them changes what the model sees.
- **Deterministic where it can be.** Splits use seed 42 and their SHA-256 sums are committed and
  reproduced byte-identically; the scorer's grid search, PCA and scaler are fitted on the training
  split only. `temperature` is **not sent** to the strong model: Claude Sonnet 5.5 rejects a
  non-default sampling parameter, so determinism rests on the lowest effort setting and a strict
  JSON schema instead.
- **Results are not re-run to look better.** Reports are rebuilt from the database rather than from
  a transcript, so any number can be regenerated for free and traced to the calls that produced it.
  Failed calls stay in the ledger at $0 with their provider error text.
- **Test metrics are withheld by rule** until after the router freeze, so no modelling choice can be
  made while a test number is visible.

## Roadmap

| Date | Milestone |
|---|---|
| January 2027 | Router fitted and threshold swept; router freeze 7 February |
| February 2027 | Final runs on Who&When and Who&When Pro; results frozen 28 February |
| **26 March 2027** | **Paper draft (RQ1, RQ2)** |
| April–May 2027 | ResearchDesk and the fix-and-rerun loop (RQ3) |
| May 2027 | Dashboard |
| **June 2027** | **Final report and submission** |

## Citation

The paper is in preparation. Until it appears, please cite the repository:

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
