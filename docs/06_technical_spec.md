# 06 — Technical Specification (Phase 6)

**Date:** 6 Nov 2026 · **Status:** Decided
Versions were checked on 6 Nov 2026 with `pip index versions` (PyPI) and the official pages linked below. They are **target pins**. Milestone 1 resolves them into a lockfile (`uv.lock`). If two targets conflict, take the newest compatible version and log it in `decisions.md`.

---

## 1. Tech stack: proposal vs final

| Layer | Proposal v1 | **Final** | Version | Why (and what was rejected) |
|---|---|---|---|---|
| Language | Python 3.11 | **Python 3.12** | 3.12.x | Supported by every library below. A LightGBM 4.7.0 Windows wheel exists for 3.12 (checked) |
| Env / packaging | — | **uv** (`pyproject.toml` + `uv.lock`) | 0.7.13 (corrected 11 Dec; "0.13.7" was a typo) | One tool for venv, pinning and lockfile; fast on Windows; no Docker |
| Agent framework | LangGraph | **None (plain Python)** | — | The Diagnoser is one call. ResearchDesk (June) is a fixed 3-agent loop of about 150 lines. LangGraph adds a dependency and learning time with no RQ benefit (DEC-015) |
| Cheap LLM | "Llama via Groq" | **Groq `openai/gpt-oss-20b`** | SDK `groq` 1.7.0 | Production model: $0.075 / $0.30 per 1M tokens, 131k context, strict JSON-schema output ([models](https://console.groq.com/docs/models), [structured outputs](https://console.groq.com/docs/structured-outputs)). Free plan: 30 RPM / 1K RPD ([rate limits](https://console.groq.com/docs/rate-limits)). Llama 3.x is still listed but shows "contact sales" pricing, so it was rejected |
| Strong LLM | "Gemini Pro-tier" | **`claude-sonnet-5-5` on the Anthropic Message Batches API** (DEC-064), adaptive thinking at `effort: low`. Fallback: the same model on the standard API, for items a batch fails, expires or returns unusable JSON on | SDK `anthropic` 2.20.0 | **$2.00 / $10.00** standard, **$1.00 / $5.00 batch** (docs.claude.com, 12 Dec 2026). ~~Gemini~~ was dropped by **DEC-064**: its free tier is 20 requests/day (its own error text) and paid needs a $30 prepay, over the whole budget. **There is no Anthropic free tier**, so every strong call is paid — but the Batch API halves the price *and* removes the throughput problem, because the queue is server-side and there is nothing to pace. Verified against the Models API before switching: batch supported, 1M context, and **thinking cannot be disabled on this model**, so `effort: low` is the closest setting to DEC-013's "thinking low". `temperature` is recorded in `configs/models.yaml` but **not sent** (this model 400s on a non-default sampling parameter). Thinking tokens arrive inside `usage.output_tokens` |
| Embeddings | sentence-transformers | **model2vec + `minishlab/potion-base-8M`** | 0.10.0 | No PyTorch (checked: no torch dependency in core), ~7.6M parameters, MIT licence, about 92% of all-MiniLM-L6-v2's MTEB score ([model card](https://huggingface.co/minishlab/potion-base-8M)). Runs well on 8 GB RAM and on Streamlit Cloud |
| ML | scikit-learn / LightGBM | **same** | scikit-learn 1.9.1, LightGBM 4.7.0 | LogReg baseline + LGBMRanker |
| Stats | — | **SciPy + statsmodels** | 1.18.1 / 0.15.0 | Exact McNemar (`statsmodels`), bootstrap with numpy |
| Data | — | **pandas + pyarrow + huggingface-hub** | 3.1.1 / 26.0.1 / 2.4.0 | Read the HF Parquet files directly. The `datasets` library is not needed, which is one less heavy dependency |
| Validation | — | **pydantic** | 2.14.3 | Step schema + LLM JSON output validation |
| Trace logging | Langfuse | **Own JSONL + SQLite** | — | We parse existing datasets and log our own calls. Langfuse self-host needs Docker; cloud adds an account and data sharing; neither helps an RQ (DEC-018) |
| Experiment tracking | MLflow | **YAML config + git hash + results Parquet** | PyYAML (via uv) | Enough for reproducibility. MLflow's UI and server are not needed (DEC-019) |
| API | FastAPI | **None for MVP** (Could C3) | (FastAPI 0.162.0 if added) | The dashboard imports the Python package directly. The CLI is the experiment interface (DEC-017) |
| Database | Supabase Postgres | **SQLite** (stdlib `sqlite3`) | — | Single user, small data, zero ops, file is versionable. Supabase adds an account, network and secrets (DEC-020) |
| Frontend | Next.js + Tailwind | **Streamlit** (+ Plotly charts) | 1.67.0 / 7.1.0 | A simple UI is enough (GCUF). Python-only saves an estimated 2–3 weeks and a second deployment (DEC-016) |
| Testing | pytest | **pytest + pytest-cov**, `ruff` lint | 9.2.0 / 7.1.0 / 0.17.4 | — |
| Hosting | Render + Vercel | **Streamlit Community Cloud** (dashboard only) | — | Free. Resource limits per the Streamlit FAQ (2024): about 2.7 GB memory max ([FAQ](https://discuss.streamlit.io/t/faq-this-app-has-gone-over-its-resource-limits/62973)); limits may change, re-check in May. No backend to host |
| Config / secrets | — | **python-dotenv** (`.env`), Streamlit secrets when deployed | 1.2.4 | — |
| June only | — | **rank-bm25** (ResearchDesk search) | 0.2.2 | Local BM25 over 10 paragraphs |
| Version control | Git + GitHub | same | — | Daily commits, real timestamps |

**Rejected cost and model alternatives** (details in DEC-012):
- ~~Strong = Gemini 3.5 Flash ($1.50 / $9): paid only.~~ **Moot since DEC-064: every Gemini model is `forbidden`.** The alternatives actually weighed in DEC-064 were Gemini paid Tier 1 ($30 prepay, over budget), the DEC-046 fallback `gemini-3.5-flash-lite` (a weaker model on the same throttled account, which would shrink the gap RQ2 measures), and `claude-sonnet-5-5` on the standard API (works, but twice the price for no benefit on an offline study).
- Strong = gpt-oss-120b: too close to the cheap model, so the routing gap would be small.

---

## 2. Programming languages

**Recommendation: Python only. Drop TypeScript.**
- Python covers data, ML, LLM calls, statistics and the Streamlit UI.
- A TypeScript frontend would mean a second language, a second build, a REST API to connect the two, and a second deployment, for a UI that GCUF says can be simple.
- For your AI-Engineer CV, a clean, tested Python package, a reproducible experiment pipeline and a live demo count for far more than a React frontend.

**Revisit if** your supervisor explicitly requires a web framework UI. In that case add FastAPI (C3) plus a small Next.js app in May.

---

## 3. Architecture

```mermaid
flowchart LR
  subgraph Data["Data layer (offline)"]
    WW[(Who&When<br/>HF parquet)] --> P[Parser → Step schema]
    WWP[(Who&When Pro<br/>HF parquet)] --> P
    RD[(ResearchDesk traces<br/>June)] --> P
    P --> CHK[Week-1 checks<br/>overlap removal<br/>grouped splits + hash]
    CHK --> DB[(SQLite: runs, steps,<br/>labels, splits)]
  end

  subgraph ML["Scorer"]
    DB --> FE[Features + model2vec]
    FE --> SC[LGBMRanker]
    SC --> SCORES[(step_scores)]
  end

  subgraph LLM["Diagnosis arms (stored once)"]
    SCORES --> VIEW[Filtered view builder]
    DB --> VIEW
    VIEW --> CL[LLM client<br/>cache + cost ledger + $20 guard]
    CL --> GQ[Groq gpt-oss-20b]
    CL --> GM[claude-sonnet-5-5<br/>Batch API, DEC-064]
    CL --> PRED[(predictions A1–A4)]
  end

  subgraph Route["Router (offline)"]
    PRED --> RT[Escalation model<br/>pre-router / cascade]
    SCORES --> RT
    RT --> SWEEP[τ sweep + frozen τ]
  end

  subgraph Eval["Evaluation"]
    SWEEP --> EV[Metrics, bootstrap,<br/>McNemar+Holm]
    PRED --> EV
    EV --> RES[(results/*.parquet<br/>tables T1–T6, figures)]
  end

  subgraph June["June add-ons"]
    RD -.-> FX[Fixer] -.-> VER[Re-run verifier<br/>fix vs resample]
    VER -.-> RES
  end

  RES --> UI[Streamlit dashboard]
  DB --> UI
  UI -- upload: cheap path --> CL
```

**Data flow in one paragraph:**
1. Raw datasets are parsed into one step schema and checked.
2. They are split by group and stored in SQLite.
3. The scorer scores every step.
4. The four diagnosis arms are run once per trace through a single LLM client. The client caches every response, logs tokens and list-price cost, and refuses calls past the budget.
5. Routers and τ sweeps are computed offline from the stored predictions.
6. The evaluation module writes the results tables.
7. The dashboard reads everything; its only live call is the cheap Diagnoser on uploads.

---

## 4. Database schema (SQLite, file `data/agentdoctor.db`)

```text
runs            (run_id TEXT PK, source TEXT, subset TEXT, framework TEXT, benchmark TEXT,
                 group_id TEXT, task_question TEXT, reference_answer TEXT,
                 n_steps INT, n_agents INT, is_multi_agent INT, split TEXT,      -- train/val/test/routerfit/promptdev/excluded
                 excluded_reason TEXT, raw_hash TEXT)
steps           (run_id TEXT FK→runs, idx INT, agent TEXT, kind TEXT, content TEXT,
                 tool_name TEXT, tool_args TEXT, reasoning TEXT,
                 PRIMARY KEY(run_id, idx))
labels          (run_id TEXT PK FK→runs, agent TEXT, step INT, mode TEXT, family TEXT)
step_scores     (run_id TEXT, idx INT, scorer_version TEXT, score REAL, rank INT,
                 PRIMARY KEY(run_id, idx, scorer_version))
llm_calls       (call_id TEXT PK, cache_key TEXT UNIQUE,      -- sha256(model|prompt|params|seed)
                 provider TEXT, model TEXT, purpose TEXT,     -- arm/diagnoser/fixer/injector/pilot
                 run_id TEXT, seed INT, input_tokens INT, output_tokens INT, thinking_tokens INT,
                 list_price_usd REAL, billed_usd REAL,        -- billed = 0 only where free_tier=1;
                                                              -- DEC-063/064 set both providers to
                                                              -- false, so billed = list today
                 free_tier INT, latency_ms INT, status TEXT, created_at TEXT, response_json TEXT)
predictions     (pred_id TEXT PK, run_id TEXT FK, system TEXT,   -- B0,B1,A1..A4,AD-pre,AD-cascade,...
                 seed INT, agent TEXT, step INT, family TEXT, confidence REAL, abstain INT,
                 call_ids TEXT,                                -- JSON list → llm_calls
                 cost_usd REAL, latency_ms INT, config_hash TEXT)
router_points   (router TEXT, view TEXT, dataset TEXT, tau REAL, step_acc REAL, agent_acc REAL,
                 cost_per_run REAL, escalation_rate REAL, is_frozen INT)
experiments     (exp_id TEXT PK, config_yaml TEXT, git_commit TEXT, started_at TEXT,
                 finished_at TEXT, paid_usd REAL, notes TEXT)
-- June
fixes           (fix_id TEXT PK, run_id TEXT FK, target TEXT, agent TEXT, patch_text TEXT,
                 call_id TEXT FK→llm_calls)
fix_trials      (fix_id TEXT FK, arm TEXT,                   -- fix | control | regression
                 trial INT, passed INT, final_answer TEXT, call_ids TEXT)
```

**Relationships:**
- runs 1–n steps;
- runs 1–1 labels;
- runs 1–n step_scores, predictions;
- predictions n–n llm_calls (through `call_ids`);
- runs 1–n fixes 1–n fix_trials.

**The budget ledger** = `SUM(billed_usd) FROM llm_calls`. The guard checks it before every call.

---

## 5. Interfaces ("API endpoints")

With no FastAPI in the MVP, the stable interface is a **CLI** (for experiments) plus a **Python service API** (for the dashboard). The REST mapping is specified so that C3 can be added in a day if needed.

### 5.1 CLI (`python -m agentdoctor <command>`)

| Command | Input | Output |
|---|---|---|
| `data download` | — | raw Parquet files in `data/raw/` |
| `data check` | — | `reports/week1_checks.md` (multi-agent count, fields, overlap, token pilot) |
| `data build` | `--seed 42` | SQLite tables `runs/steps/labels`, `data/splits/*.txt`, `splits.sha256` |
| `scorer train` | `--config configs/scorer.yaml` | `models/scorer_<ver>.txt`, val metrics |
| `scorer score` | `--split all` | `step_scores` rows |
| `arms run` | `--arm A1 --set routerfit --seeds 0,1,2 [--dry-run]` | `predictions`, `llm_calls`. `--dry-run` prints the projected cost only |
| `router fit` | `--set routerfit` | escalation models + frozen τ (`configs/frozen.yaml`) |
| `eval` | `--sets testA,testB` | `results/*.parquet`, `results/tables/*.md`, `results/figures/*.png` |
| `budget` | — | spend so far: paid vs list-price, by purpose |
| `rd …` (June) | `seeds / inject / fix / verify` | ResearchDesk traces and RQ3 results |

### 5.2 Python service API (used by Streamlit)

```python
parse_trace(file_bytes: bytes, fmt: Literal["who_when","wwp","agentdoctor"]) -> Run
score_run(run: Run) -> list[StepScore]
diagnose(run: Run, mode: Literal["cheap","routed"]) -> Diagnosis   # Diagnosis = schema in 04 §4.1 + routing + cost
list_runs(filters: RunFilter) -> DataFrame
get_run(run_id: str) -> RunDetail
router_curve(dataset: str, router: str, view: str) -> DataFrame
results_table(name: Literal["T2","T3","T4","T5","T8"]) -> DataFrame
```

### 5.3 REST mapping (Could C3: only if a web frontend is ever required)

| Method | Path | Request | Response |
|---|---|---|---|
| POST | `/v1/traces` | multipart file + `format` | `{run_id, n_steps, n_agents}` |
| POST | `/v1/runs/{run_id}/diagnose` | `{mode: "cheap"\|"routed"}` | Diagnosis JSON (04 §4.1) + `{routed_to, p_hat, tau, cost_usd}` |
| GET | `/v1/runs/{run_id}` | — | run + steps + scores + predictions |
| GET | `/v1/results/{table}` | `?dataset=` | table rows JSON |

---

## 6. Repo structure

```text
agentdoctor/                      # repo root (F:\PIAIC_6_PROJECTS\Agent_Detector)
├─ README.md
├─ pyproject.toml                 # pinned deps, [project.scripts], ruff + pytest config
├─ uv.lock
├─ .python-version                # 3.12
├─ .env.example                   # GROQ_API_KEY=, ANTHROPIC_API_KEY=, BUDGET_USD=20  (DEC-064)
├─ .gitignore                     # .env, data/raw, data/*.db, .venv, _git_sync/, models/*.bin
├─ docs/                          # 00–09 + decisions.md (this planning set)
├─ configs/
│  ├─ data.yaml  scorer.yaml  arms.yaml  router.yaml
│  └─ frozen.yaml                 # written at Freeze gate (prompts hash, k, τ, model IDs)
├─ prompts/
│  ├─ diagnoser_v1.md             # versioned, hashed; never edited after freeze
│  └─ fewshot_wwp_train.json
├─ src/agentdoctor/
│  ├─ __init__.py  __main__.py  cli.py
│  ├─ schema.py                   # pydantic: Run, Step, Label, Diagnosis
│  ├─ data/      download.py  parse_who_when.py  parse_wwp.py  checks.py  overlap.py  splits.py  db.py
│  ├─ llm/       client.py  providers.py  batch.py  schema_convert.py  cache.py  pricing.py  budget.py
│  ──             (as built: one `providers.py` holds Groq and Anthropic; the Gemini provider is dead code
│  ──              behind DEC-064's `forbidden` list. `batch.py` is the Message Batches transport)
│  ├─ baselines/ position.py  rules.py  all_at_once.py
│  ├─ scorer/    features.py  embed.py  train.py  score.py
│  ├─ diagnose/  view.py  diagnoser.py
│  ├─ router/    signals.py  escalation.py  sweep.py  references.py
│  ├─ eval/      metrics.py  stats.py  tables.py  figures.py
│  └─ researchdesk/               # June only: app.py tools.py inject.py admissibility.py fixer.py verify.py
├─ app/                           # Streamlit (May)
│  ├─ Home.py
│  └─ pages/ 1_Runs.py 2_Run_detail.py 3_Upload.py 4_Fix_verify.py 5_Results.py
├─ tests/
│  ├─ fixtures/                   # 3 tiny hand-made traces per format (no real API data)
│  └─ test_*.py
├─ data/                          # git-ignored except splits/
│  ├─ raw/  splits/  agentdoctor.db
├─ models/                        # scorer files (small, committed only at freeze)
├─ results/                       # tables/figures committed; big parquet ignored
└─ reports/                       # week1_checks.md, early_results_note.md, paper/ (later)
```

---

## 7. Non-functional requirements

### 7.1 Cost caps (hard)
- **Total paid spend ≤ $20** (DEC-004). Enforced in `llm/budget.py`: before every call it projects cost = (input tokens + max output tokens) × list price; if ledger + projection > cap, it **raises** `BudgetExceeded`.
- **Per-experiment caps** in config (`max_paid_usd`): token pilot $0.50; router-fit arms $3; Test A + B arms $8; ResearchDesk total $4; reserve $4.5. These sum to exactly $20.
- **`--dry-run` is required before every paid batch.** It prints the projected list-price cost, the paid cost (after the free tier) and the number of calls.
- **Cache first:** identical requests are never paid twice.
- **Free tier first — corrected by DEC-064 and DEC-070.** The *strong* arm has no free tier to run on: Anthropic offers none, so every strong call is paid at the batch price and `free_tier=0` on the record. The *cheap* arm is the one that runs free, on Groq's free tier: **200,000 tokens/day, 1,000 requests/day, 8,000 tokens/minute** (`configs/models.yaml: daily_limits`, measured). `python -m agentdoctor.run_a1_daily` spends one day's quota and stops, which is how DEC-033's three seeds are afforded at all (DEC-070).
- **Pacing is per-provider and token-aware (DEC-066):** Groq is held to 8,000 **tokens** per minute — the quantity it actually meters — not to a fixed gap between calls. Anthropic needs no pacing: the Batches API queues server-side.
- **One prompt cap for both arms (DEC-065):** 7,500 metered tokens, which is Groq's per-minute limit minus a 500-token margin. The *same* capped prompt goes to the strong arm too, so RQ2 compares models rather than prompts.

### 7.2 Latency targets
| Operation | Target |
|---|---|
| Parse + score one trace | < 1 s (p90), laptop CPU |
| Cheap diagnosis (upload page) | < 20 s (p90) |
| Routed diagnosis when escalated | < 90 s (p90) |
| Dashboard page load from stored data | < 3 s |
| Full offline τ sweep for one dataset | < 10 s |

These are engineering targets, not research claims. Measured latency is reported in T3.

### 7.3 Logging
- Python `logging` to console + `logs/agentdoctor.jsonl` (one JSON per line: time, level, module, run_id, call_id, event).
- Every LLM call is recorded in `llm_calls`, including failures (status = `error_429`, `invalid_json`, …).
- Every experiment writes an `experiments` row: config + git commit + paid $.

### 7.4 Testing strategy
- **Unit tests (pytest):** parsers (on fixture traces), step schema validation, overlap detector, group-split invariants (no group in two splits; the hash is stable), features (known values on a toy trace), metrics (hand-computed cases), bootstrap/McNemar (against SciPy/statsmodels on toy data), pricing math, the **budget guard** (it refuses at the cap), cache hit/miss, the filtered-view builder (indices kept), and router τ-sweep monotonicity.
- **LLM calls are mocked** in all default tests. Live smoke tests are marked `@pytest.mark.live`, skipped by default, run manually and cost under $0.01.
- **Golden files:** the parsed output of 3 fixture traces is saved and compared, to catch parser drift.
- **Coverage target:** ≥ 70% on `src/agentdoctor` excluding `researchdesk/` and `app/`.
- **Secret scan test:** fails if any tracked file contains `gsk_`, `AIza` or `.env` content.

### 7.5 Security of API keys
- Keys live **only** in `.env` (local) and Streamlit **secrets** (deployed). `.env` is in `.gitignore` from the first commit; `.env.example` holds placeholders only.
- Keys are never logged or printed; the client redacts headers.
- The hosted dashboard has **no Anthropic key** (DEC-064; was "no Gemini key") unless `ALLOW_STRONG=1`. The Groq key is set with a provider-side spend limit if the console offers one (to check in M1).
- The free tier in use is now **Groq's**, for the cheap arm (DEC-064 dropped Gemini; DEC-070 keeps Groq free). The rule is unchanged and still applies: **only public benchmark data is sent on a free tier**, never private traces.

### 7.6 Reproducibility
- Fixed seeds; split files + SHA-256 committed.
- Prompt files are hashed; `configs/frozen.yaml` records the model IDs, prompt hashes, k and τ.
- The model-deprecation risk is handled by running **all frozen final runs within 1–14 Feb 2027**.
