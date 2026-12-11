# AgentDoctor

**When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems**

BS CS Final Year Project, GCUF — Rehman Ayoub.

AgentDoctor finds **which agent** and **at which step** caused a failed LLM multi-agent run
(failure attribution). A cheap ML step scorer ranks the steps with no LLM calls; a cheap LLM and a
strong LLM diagnose the run; a router decides per run when escalating to the strong model is worth
it. Everything is reported on a cost–accuracy curve.

## Research questions

- **RQ1** — how well can a no-LLM step scorer narrow down the failing step (recall@k vs position and rule baselines)?
- **RQ2 (main)** — using scorer confidence and the cheap LLM's answer to decide when to escalate, what cost–accuracy trade-off is reachable?
- **RQ3 (June report only)** — on a re-runnable app, do attribution-guided fixes repair failures more often than plain re-runs?

## Data

| Role | Dataset | Size |
|---|---|---|
| Test A (headline) | [Who&When](https://huggingface.co/datasets/Kevin355/Who_and_When) (MIT) | 184 runs, **test only** |
| Train / val / Test B | [Who&When Pro](https://huggingface.co/datasets/Leoxx/whowhen_pro), text split (CC BY 4.0) | ~6.3k text traces |
| Test C + RQ3 (June) | ResearchDesk (own HotpotQA app) | ≤ 150 |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv installs it).

```bash
uv sync --all-groups      # create .venv from uv.lock
cp .env.example .env      # then fill in your API keys
uv run pytest             # live tests are skipped by default
uv run ruff check .
```

API keys live **only** in `.env`, which is git-ignored. Never commit a key.

On a slow connection the first `uv sync` can time out on the large wheels (pyarrow, scipy). Set
`UV_HTTP_TIMEOUT=180` and run it again.

## CLI

```bash
uv run agentdoctor --help
uv run agentdoctor data download         # HF datasets -> data/raw/
uv run agentdoctor data check            # -> reports/week1_checks.md
uv run agentdoctor data build --seed 42  # SQLite + data/splits/
uv run agentdoctor budget                # spend so far: paid vs list price
```

`python -m agentdoctor <command>` works the same way.

## Budget

**$20 total paid API spend, enforced in code** (`llm/budget.py`). Every LLM call is logged to the
`llm_calls` table with tokens, list-price $, billed $ and a free-tier flag. Reported cost is always
token counts × list price, whether or not the call was billed (DEC-014). Every batch command
supports `--dry-run`, which prints the projected cost without calling anything.

## Repository layout

```text
configs/        model IDs, pricing, experiment configs
docs/           planning set 00–09 + decisions.md (frozen specs)
prompts/        versioned, hashed prompt files
src/agentdoctor/
  data/         download, parsers, checks, overlap, splits, db
  llm/          client, cache, pricing, budget
  baselines/    position, rules, all-at-once
  scorer/       features, embeddings, train, score      (M2)
  diagnose/     filtered view, diagnoser                (M2/M3)
  router/       signals, escalation, tau sweep          (M3)
  eval/         metrics, stats, tables, figures
app/            Streamlit dashboard                     (May)
tests/          pytest + fixtures
data/           raw/ (ignored), splits/ (committed), agentdoctor.db (ignored)
reports/        week1_checks.md, cost_pilot.md, m1_baselines.md
```

## Project status

See **`docs/PROGRESS.md`** — read it first in any new session. Specs are frozen; all decisions are
in `docs/decisions.md`, where newer entries override older documents.

## Licence

Code: MIT. Datasets keep their own licences (Who&When: MIT; Who&When Pro: CC BY 4.0).
