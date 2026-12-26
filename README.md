# AgentDoctor

**When is a cheap model enough? Cost-aware escalation for failure attribution in LLM multi-agent systems.**

[![CI](https://github.com/Rehman-ayoub333/Agent-Doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/Rehman-ayoub333/Agent-Doctor/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Prompt freeze](https://img.shields.io/badge/prompt%20freeze-v1-informational.svg)](configs/frozen.yaml)
![Status](https://img.shields.io/badge/status-active%20research-orange.svg)

## The result

AgentDoctor works out which agent, and at which step, a failed LLM agent run went wrong, and
prices that diagnosis instead of reporting accuracy alone. **On planted errors its escalation
policy works**: 10.8 points more accurate than always calling the strong model, at 38% of the cost.
**On two separate sets of real, human-labelled errors it fails** — less accurate than always-strong
while costing about as much, and routing no better than escalating as many runs at random.

| Test set | Errors | Runs | Router | Always strong | Always cheap | Random, same rate | Cost vs always-strong |
|---|---|---:|---:|---:|---:|---:|---:|
| **Test B** — Who&When Pro | planted | 120 | **90.0%** | 79.2% | 75.8% | 76.7% (at 25%) | **38.1%** |
| **Test A** — Who&When | real | 184 | 33.7% | 35.9% | 23.4% | 34.6% (at 90%) | 103.1% |
| **Test 3** — TrajErrBench (tau2) | real | 280 | 33.9% | 35.0% | 21.4% | 33.6% (at 90%) | 91.2% |

Step accuracy; one policy, frozen before any test label was read and applied unchanged.
Intervals, costs and verdicts: [`reports/m4_results.md`](reports/m4_results.md),
[`reports/third_dataset.md`](reports/third_dataset.md).

## Abstract

Published failure-attribution methods report accuracy and leave the cost of the diagnosis
unmeasured. AgentDoctor prices it: a free step scorer narrows a trace, a cheap model diagnoses most
runs, and an **escalation policy** pays for a strong model only when the cheap answer cannot be
trusted. **The negative half of the headline is the larger finding** — the policy beats
always-strong on planted errors, then fails twice over on real human-labelled errors, no better
than random at its own escalation rate. Everything sits on a cost–accuracy curve under a hard $20
budget. A BS Computer Science final year project at Government College University Faisalabad.

## Related work

Cost-aware gating for failure attribution is already published and we make **no priority claim**:
[arXiv:2612.08485](https://arxiv.org/abs/2612.08485) gates an LLM judge behind a rule-based
debugger on the same 184 Who&When runs, with a cheap-to-strong cascade, a random gate and a
threshold fixed in advance. What is particular here is narrower — a **learned** policy, **both**
models priced in dollars, **planted and natural** errors — and the full correction is in
[`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

## Research questions

- **RQ1** — can a scorer with no LLM calls narrow down the failing step?
- **RQ2 (main)** — what cost–accuracy trade-off does escalation reach?
- **RQ3** — do attribution-guided fixes beat a plain re-run on the project's own app?

RQ1 and RQ2 belong to the March 2027 paper, RQ3 to the June 2027 report; how each one is measured
is in [`docs/METHOD.md`](docs/METHOD.md).

## Method and data

A failed run passes a free **LightGBM step scorer** (44 features, no LLM) and a **top-k filter**
to a **cheap model** (Groq `gpt-oss-20b`); the **escalation policy** keeps that answer or pays for
the **strong model** (`claude-sonnet-5-5`, Batch API). Both arms see the same filtered view under
the same capped prompt, so the comparison is about the models.

Three datasets: **Who&When Pro** (planted errors — train, validation, calibration, Test B),
**Who&When** (Test A, never trained or tuned on) and **TrajErrBench**'s tau2 part (120 calibration
/ 280 held out, disjoint from both others at maximum cosine 0.61). Splits are grouped by task, and
raw data is not committed.

**Diagram, pipeline, licences and reproducibility rules: [`docs/METHOD.md`](docs/METHOD.md).**

## Results

**The router did not transfer**, and the second real-error set says the same as the first. Test
sets A and B were opened on 23 December 2026 (DEC-084) and the third on 25 December; the policy was
**applied, never refitted**, and nothing changed after the numbers were seen.

- **The signal set is where it broke.** The scorer's recall@3 is 96.0% on calibration and **35.4%**
  on Test A, and five of the nine signals read it — but a policy built from the four that never
  touch it fails too, so the signals failed **as a set**.
- **RQ1 does not transfer either**: on Test A the scorer's recall@1 is **5.5%**, *below* the
  trivial always-first-step baseline at 11.0%.
- **Two findings in our own data are disclosed, not buried** — a fault-injection marker in the text
  the models are shown on 8–11% of the planted splits (0% of every test set), and a plain TF-IDF
  bag of words beating the scorer in domain.

**Every interval, baseline, ablation and the integrity audit:
[`docs/RESULTS.md`](docs/RESULTS.md).** `scripts/verify_m4.py` recomputed the headline from the
database and the frozen coefficients, not from the analysis code.

![Cost against accuracy on both test sets](reports/figures/f1_cost_accuracy.png)

## Limits

- **The test sets are small** — 120, 184 and 280 runs. The third dataset's locally fitted rule is
  **not established**: its +2.81 points is below the 3.4-point effect its own pre-specified power
  calculation says 280 runs can detect.
- **The third dataset is one agent with tools, not a team**, so the "which agent" half of
  attribution does not exist there.
- **Planted and real datasets differ in more than the kind of error** — length, agent count,
  framework, task mix and harness move together — so nothing here isolates fault origin.
- **No claim is made about the cause.** The scorer's collapse is the one component failure with a
  number on it, and the diagnosis is labelled post-hoc throughout.

## Interface preview

![Dashboard mock-up: toggles for the kind of errors and for who answers, a flow from the router to 28 kept cheap answers against 252 escalations, and a bar chart of the router beside always-strong, always-cheap and a random pick.](docs/assets/interface_overview.png)

*Interface design prototype. The dashboard is not built yet.*

Specified in [`docs/05b_frontend_spec.md`](docs/05b_frontend_spec.md) and
[`docs/05_dashboard_design.md`](docs/05_dashboard_design.md).

## Current status

| Milestone | Scope | Share done |
|---|---|---|
| M1 | Data, schema, splits, LLM client, ledger, baselines | 100% |
| M2 | Step scorer, prompt iteration, frozen baselines | 100% |
| M3 | Escalation policy and threshold sweep (RQ2) | 100% |
| M4 | Final runs and results | 90% |
| M5 | Paper draft (due 26 March 2027) | 70% |
| M6 | RQ3 and ResearchDesk | 30% |
| M7 | Dashboard | 0% |
| M8 | Final submission | 0% |

**Overall 67.0%; paper track (M1–M5) 91.4%** (DEC-059 rule 3's weights). The third dataset is
**finished**, not in flight: its 280 test labels were opened on 25 December 2026 and all three of
DEC-099's tests are answered. [`docs/PROGRESS.md`](docs/PROGRESS.md) is the authoritative status
file; [`docs/STATUS_HISTORY.md`](docs/STATUS_HISTORY.md) says what each percentage means.

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/); dependencies are pinned. The two keys —
`GROQ_API_KEY`, `ANTHROPIC_API_KEY` — are needed only by the arms that call a model and live only
in `.env`, git-ignored and never read into a log or a report. Nothing here spends money:

```bash
git clone https://github.com/Rehman-ayoub333/Agent-Doctor.git && cd Agent-Doctor
uv sync                      # the pinned environment
cp .env.example .env         # then paste your keys into .env
uv run agentdoctor keys      # set / missing / placeholder, never the value
uv run pytest                # live API tests are skipped by default
uv run ruff check .
uv run agentdoctor freeze    # verify the prompt freeze; non-zero on a violation
uv run agentdoctor budget    # spend so far, by purpose and by model
uv run agentdoctor arms run --arm A1 --set promptdev --dry-run   # project, call nothing
```

Commands that read the database need `agentdoctor data download` and `agentdoctor data build`
first. Every free command: [`docs/METHOD.md`](docs/METHOD.md).

## Cost control

**$20 total**, enforced in code rather than estimated: every call is projected and refused if it
would breach the cap or its per-experiment allowance, through one function that checks the budget,
caches the response and writes a ledger row whether it succeeds or fails. Reported cost is the
list price, dated in `configs/pricing.yaml`.

**Spent so far: $11.8136 of $20 across 8,292 calls**, leaving $8.1864 (`agentdoctor budget`,
26 December 2026), no per-purpose cap breached. Caps and tier measurements:
[`docs/COST.md`](docs/COST.md).

## Repository layout

The package is `src/agentdoctor/` and **ResearchDesk, the RQ3 app, is
`src/agentdoctor/researchdesk/`**; there is no `app/` directory and no dashboard code yet. Every
number quoted anywhere comes from `reports/`. Full layout: [`docs/METHOD.md`](docs/METHOD.md).

## Roadmap

| Date | Milestone |
|---|---|
| **Now** | **Dashboard (M7)** — build the pages in `docs/05b_frontend_spec.md` |
| **On or after 11 January 2027** | RQ3's paid ResearchDesk runs may begin |
| 1 February 2027 | Novelty re-check against new publications |
| 28 February 2027 | **M4 freeze** — results frozen |
| **26 March 2027** | **Paper draft (RQ1, RQ2)** |
| **June 2027** | **Final report and submission** |

## Citation, licence and author

The paper is not yet citable; until it appears, cite the software — GitHub reads
[`CITATION.cff`](CITATION.cff), so *Cite this repository* gives APA or BibTeX. Code is
[MIT](LICENSE); datasets keep their own, listed in [`docs/METHOD.md`](docs/METHOD.md).
**Rehman Ayoub** — BS Computer Science, Government College University Faisalabad (2026–27),
[@Rehman-ayoub333](https://github.com/Rehman-ayoub333).
