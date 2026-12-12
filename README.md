# AgentDoctor

**When is a cheap model enough? Cost-aware escalation for failure attribution in LLM multi-agent systems.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-active%20research-orange.svg)
![Tests](https://img.shields.io/badge/tests-pytest-informational.svg)

AgentDoctor finds **which agent** and **which step** caused a failed multi-agent LLM run, at the lowest cost. A free ML step scorer and a cheap LLM handle the easy runs. A strong LLM is called only when a router decides the run is hard. Every result is reported as a **cost–accuracy curve**.

> Final Year Project, BS Computer Science, Government College University Faisalabad (2026–27) · Author: Rehman Ayoub

## Why this project
- **Failure attribution is hard.** On the Who&When benchmark, the best methods find the exact failing step in only about 22–55% of cases.
- **Cost is ignored.** Recent methods buy accuracy with more LLM calls, and few report what the diagnosis itself costs.
- **The gap.** To our knowledge, no prior work routes between a cheap and a strong model for this task. AgentDoctor studies exactly that.

## Research questions
| | Question |
|---|---|
| **RQ1** | How well can a cheap step scorer, with no LLM calls, narrow down the failing step? |
| **RQ2** (main) | Using the scorer's confidence and the cheap LLM's answer to decide when to escalate, what cost–accuracy trade-off is reachable vs cheap-only, strong-only and fixed top-k filtering? |
| **RQ3** | On a re-runnable test app, do attribution-guided fixes beat plain re-runs? |

**Target:** keep ≥ 90% of the strong model's step accuracy at ≤ 50% of its cost, judged with a pre-registered non-inferiority margin of −5 points.

## How it works
```
failed run log
   │
   ▼
parser ──► step scorer (LightGBM ranker, no LLM) ──► top-k steps + confidence
                                                        │
                                                        ▼
                     router ── easy ──► cheap LLM   (Groq gpt-oss-20b)
                       │                    │ cascade: low confidence?
                       └── hard ──► strong LLM  (Gemini 4 Hydrogen) ◄┘
                                                        │
                                                        ▼
              diagnosis: agent · step · failure family · confidence · $ cost
```
- **Four stored arms** (cheap/strong × full log/filtered view) run once per trace. Every router threshold is then evaluated offline, so the whole curve costs no extra API calls.
- **Two routers:** a *pre-router* decides before any LLM call; a *cascade* asks the cheap model first and escalates when the predicted chance it is right falls below τ. τ is chosen on validation data only, then frozen.

## Data
| Dataset | Size | Role |
|---|---|---|
| [Who&When](https://huggingface.co/datasets/Kevin355/Who_and_When) | 184 failed runs | Test only (headline benchmark) |
| [Who&When Pro](https://huggingface.co/datasets/Leoxx/whowhen_pro) (text) | 6,257 runs | Train / validation / test sample |

Splits are grouped by seed task, so no task appears in two splits. GAIA questions shared with Who&When are removed. Split files are SHA-256 hashed and committed. Raw data is downloaded, never committed.

## Status
**Overall progress: 15%** · paper track (M1–M5): 22%

| Milestone | Status |
|---|---|
| M1 Data foundation + baselines | ✅ done (11 Dec 2026) |
| M2 Step scorer + frozen prompt baselines | 🟡 scorer v1 done, prompts next |
| M3 Router | ⬜ planned |
| M4 Final runs + results | ⬜ planned |
| M5 Paper draft (Mar 2027) | ⬜ planned |
| M6–M8 RQ3, dashboard, final report (Jun 2027) | ⬜ planned |

**First results, step-exact accuracy %.** Full confidence intervals are in `reports/m1_baselines.md`.

| System | Who&When (Test A) | Who&When Pro (Test B) | Prompt-dev |
|---|---|---|---|
| B0 — position prior | 2.7 | 23.3 | 23.3 |
| B0r — random step | 9.7 | 16.2 | 17.9 |
| B1 — rules (tool error / duplicate) | 10.3 | 22.5 | 26.7 |
| A1 — cheap LLM, full log | — | — | **63.3** |

Two things to read from this. First, a position prior learned from injected faults falls **below random** on natural failures — that is the train/test shift this project sets out to measure. Second, the cheap LLM is already far ahead of every free baseline, which is what makes "when is a cheap model enough?" the right question. A1 is reported on prompt-dev only: the test sets stay untouched until the prompt is frozen.

**Step scorer v1, validation split, recall@k** (full tables in `reports/scorer_v1.md`):

| System | recall@1 | recall@3 | MRR |
|---|---|---|---|
| B0r — random order | 20.4 | 59.4 | 0.44 |
| B0 — position prior | 37.1 | 75.8 | 0.59 |
| Logistic regression | 62.9 | 89.6 | 0.77 |
| **LightGBM ranker** | **84.6** | **97.0** | **0.91** |

The ranker clears the pre-registered "good enough" bar: +21 points over the position prior at recall@3, and a top-**2** shortlist already covers 90% of failures. These are **in-domain** numbers; the test sets are deliberately not scored until the router is frozen, because the B0 result above shows how far in-domain performance can overstate the out-of-domain case.

## Quickstart
Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Runs on a laptop CPU: no GPU, no Docker.

```bash
git clone https://github.com/Rehman-ayoub333/Agent-Detector.git
cd Agent-Detector
uv sync
cp .env.example .env          # Windows: copy .env.example .env — then add your API keys
uv run pytest                 # LLM calls are mocked; live tests are skipped
```

```bash
uv run agentdoctor data download   # Who&When + Who&When Pro (text) from Hugging Face
uv run agentdoctor data check      # week-1 data checks → reports/week1_checks.md
uv run agentdoctor data build      # parse and load into SQLite
uv run agentdoctor budget          # API spend so far: paid vs list price
uv run agentdoctor --help          # all commands
```

## Cost control
- **US $20 hard cap** on paid API spend, checked in code before every call.
- Every call is cached and logged: tokens, list-price $, billed $, latency.
- `--dry-run` prints the projected cost of a batch before it runs.
- Reported cost = tokens × public list price, even for free-tier calls.

## Reproducibility
- Fixed seeds, hashed split files, and prompts that are versioned, hashed and frozen before any test run.
- Statistics fixed in advance: bootstrap 95% CIs, exact McNemar tests with Holm correction, non-inferiority margin.
- Every design decision is logged in [`docs/decisions.md`](docs/decisions.md).

## Repository layout
```
src/agentdoctor/   data · llm · baselines · scorer · diagnose · router · eval
configs/           models, pricing, experiment settings
prompts/           versioned diagnosis prompts
tests/             pytest suite + fixtures
data/splits/       committed split files + SHA256SUMS
reports/           generated reports
docs/              specification, decisions, progress log
```

## Tech stack
Python 3.12 · uv · LightGBM · scikit-learn · model2vec · pandas · pydantic · SQLite · Groq API · Gemini API · pytest · ruff · Streamlit (dashboard, planned)

## Documentation
Start with [`docs/PROGRESS.md`](docs/PROGRESS.md), then [`docs/08_spec_freeze.md`](docs/08_spec_freeze.md) for the full specification summary.

## Citation
```bibtex
@misc{ayoub2027agentdoctor,
  title  = {AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems},
  author = {Ayoub, Rehman},
  year   = {2027},
  note   = {Final Year Project, Government College University Faisalabad},
  url    = {https://github.com/Rehman-ayoub333/Agent-Detector}
}
```

## Acknowledgements
Built on the Who&When (MIT) and Who&When Pro (CC BY 4.0) benchmarks. Thanks to their authors.

## License
Code: [MIT](LICENSE). The datasets keep their own licences.
