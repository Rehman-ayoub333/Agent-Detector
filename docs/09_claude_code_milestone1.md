# 09 — Claude Code Prompt: Milestone 1

**Version:** 3 · 11 Dec 2026 — re-dated (DEC-045), fast-track (DEC-049), one-writer + HANDOFF loop (DEC-050). Replaces earlier versions.

Paste everything below the line into Claude Code, opened in `F:\PIAIC_6_PROJECTS\Agent_Detector`.

---

You are my implementation engineer for **AgentDoctor**, my BS CS final year project. Planning is finished and frozen. Your job now is to build **Milestone 1 only**, exactly as specified. Talk to me in short, plain, simple English.

## 0. Context (read first)

**Step 0 — read `docs/PROGRESS.md` first, before anything else.** It says what is done, what is next, and how much budget is spent. If it says some M1 tasks are already done, continue from its "Next step" instead of starting again.

**What the project is, in five lines:**
1. AgentDoctor finds which agent, and at which step, caused a failed LLM multi-agent run ("failure attribution").
2. A cheap ML step scorer ranks the steps without calling any LLM.
3. A cheap LLM (Groq `openai/gpt-oss-20b`) and a strong LLM diagnose the run. **The strong model is `gemini-4-hydrogen`** (DEC-046, approved; fallback `gemini-3.5-flash-lite`), because `gemini-2.5-pro` is retired for new users.
4. A router decides when to escalate to the strong model, and we report cost-vs-accuracy curves.
5. Data: Who&When (184 runs, test only) and Who&When Pro (text traces: train, validation and test sample). Paid API spend has a $20 hard cap.

**Then read these files fully before writing any code, in this order:**
1. `docs/08_spec_freeze.md` — summary, stack, prices, gates, readiness checklist
2. `docs/decisions.md` — every locked decision (DEC-xxx, ADRs). **Newer entries override older text everywhere.** In particular DEC-045 (dates), DEC-046 (strong model), DEC-047 (Groq price) and DEC-048 (branch name) override any older dates, model names and prices you see in `03`, `04`, `06` or `07`.
3. `docs/03_data_spec.md` — data, splits, leakage rules; **§8 overrides earlier sections**
4. `docs/06_technical_spec.md` — stack, DB schema, CLI, repo layout, NFRs
5. `docs/04_system_spec.md` §1, §2.2, §4.1 and §6.1 — the parts M1 touches

Then reply with a short summary of what you understood and your plan for Task 1. Wait for my "go" only for that first summary. After that, work through the tasks without stopping, except where the rules below say to stop.

## 1. Goal of Milestone 1 (11–24 Dec 2026) — ⚡ FAST TRACK (DEC-049)

We are about a month late and I now work on this full time. **Targets:** Tasks 1–6 by **Mon 14 Dec**, Tasks 7–9 by **Wed 16 Dec**. 24 Dec is only the deadline. Fast-track rules:
- **Keep moving.** After the first "go", do not wait for me between tasks. When you show me something (e.g. the multi-agent count), show it and **carry on**. Only the stop rules in §2 rule 9 stop you.
- **Do the smallest thing that meets each task's "Accept when".** No extra features, no polishing, no refactors outside the task.
- **Never trade correctness for speed.** Tests, leakage rules, split hashes, the budget guard and the commit rules are not optional.
- **Never sit idle on a blocker.** If something blocks one task (e.g. API keys for Task 7–8), note it, and do the next task that isn't blocked. Prepare the blocked task as far as possible (code + mocked tests) so it only needs the key.
- **Short chat.** One short status line per task in chat; details go in the reports and PROGRESS.

Build a clean, tested data foundation and the first cheap baseline:
- environment;
- data download;
- **week-1 data checks, starting with the multi-agent count**;
- parsers into the common step schema;
- GAIA-overlap removal;
- grouped train/val/test splits with a hash;
- an LLM client with cache, cost ledger and $20 guard;
- a token/cost pilot;
- baselines B0, B0r and B1 on all sets;
- the cheap all-at-once LLM baseline (A1), run **only on the 30-trace prompt-dev sample**.

**Out of scope for M1 — do not build these:**
- the step scorer and its features;
- the filtered view, router or Fixer;
- the dashboard;
- ResearchDesk / HotpotQA;
- FastAPI;
- any LLM call on **Who&When** or on **Test B / router-fit** traces;
- prompt freezing;
- paper writing.

If you think something out of scope is needed, stop and ask me.

## 2. Working rules

1. **Follow the spec freeze.** No architecture, stack, schema or scope changes without asking me first. If a spec detail turns out wrong (e.g. a field name differs from the docs), do the smallest fix and record it as a new `DEC-0xx` entry in `docs/decisions.md` that cites the decision it changes.
2. **Plan before coding each task.** Before each task, write a 3–8 line plan in the chat: files, functions, tests. Then implement it.
3. **Pinned dependencies.** Use uv with `pyproject.toml` and commit `uv.lock`. Use the target versions in `docs/08_spec_freeze.md` §3. If a pin can't resolve, use the newest compatible version and log it in `decisions.md`.
4. **API keys only in `.env`** (git-ignored from the first commit). `.env.example` has placeholders only. Never print or log keys. Never commit `.env`.
5. **Budget:**
   - $20 total hard cap, and **$0.50 maximum for all of M1**.
   - Every LLM call goes through the single client, which logs it to `llm_calls` (tokens, list-price $, billed $, free-tier flag).
   - Before any batch of calls, run it with `--dry-run` and show me the projected cost. **If a batch projects more than $0.10 paid, stop and ask me.**
6. **Mock all LLM calls in tests.** Live tests are marked `@pytest.mark.live`, skipped by default, and must cost under $0.01.
7. **Windows-friendly.** I'm on Windows with 8 GB RAM, no GPU and no Docker. Use `pathlib`, no shell-specific scripts, and keep memory use modest (read Parquet columns selectively).
8. **Never touch test labels for tuning.** Who&When is test-only (DEC-002). The only LLM runs allowed in M1 are on the prompt-dev sample (30 WWP val traces), plus a few smoke calls.
9. **Stop and ask me** only if:
   - a task is impossible as specified;
   - a decision isn't covered by the docs;
   - a paid batch exceeds $0.10;
   - you hit something that changes the RQs.

   Collect non-urgent questions and ask them together at the end.
10. **Update `docs/PROGRESS.md` after every task** (and at the end of every session, even if a task is unfinished). Update:
    - §3 "Current status" — what is now done, with the task number;
    - §4 "Next step" — the exact next task and anything blocking it;
    - §5 milestone table — M1 status;
    - §6 "Budget ledger summary" — paid $ and list-price $ so far, copied from `agentdoctor budget` (write "$0.00 — no API calls yet" before Task 7);
    - §7 open questions for me, if any;
    - §8 session log — add **one line**, newest first: `YYYY-MM-DD — Claude Code: Task N done (…). Next: …`;
    - any new `DEC-0xx` you added (also in `docs/decisions.md`).

    Then **commit it right away** as its own commit: `docs: update progress (task N)`. Never batch several tasks into one PROGRESS update.
11. **Models (DEC-046, approved).** Strong = `gemini-4-hydrogen`, fallback = `gemini-3.5-flash-lite`, cheap = `openai/gpt-oss-20b`. Do **not** call `gemini-2.5-pro` or `gemini-2.5-flash`: they are retired for new users. Keep model IDs in `configs/` only, never hard-coded in Python.
12. **You are the only writer of this repo (DEC-050).** My planning advisor no longer edits files here. When I paste "advisor instructions" that change docs, apply them exactly and commit them (`docs: …`).
13. **HANDOFF block.** End **every** working session (and every stop to ask me something) with this block, so I can paste it to my advisor:
    ```
    ## HANDOFF — <date time>
    Done: <tasks finished, one line each, with "Accept when" met: yes/no>
    Commits: <git log --oneline since last HANDOFF>
    Key numbers: <M, DEC-021 case, split sizes, costs, baseline results — whatever exists so far>
    Budget: paid $X / list $Y of $20
    New DECs / spec mismatches: <ids + one line each>
    Blockers: <what, and what you need from me>
    Questions for advisor: <numbered>
    Next: <exact next task>
    ```

## 3. Git rules (strict)

- Before the first commit, check the repo:
  - If `.git` is missing, run:
    ```
    git init
    git fetch _git_sync/agentdoctor.bundle main
    git reset --hard FETCH_HEAD
    ```
    This restores the planning history.
  - If `.git` exists, run `git status` and `git log --oneline -5`. The newest commits must include the 11 Dec re-dating commits (`docs: re-date plan…`, `docs: add DEC-045…`, `docs: update progress…`). If they are missing, **ask me first**, then run `git fetch _git_sync/agentdoctor.bundle main` and `git reset --hard FETCH_HEAD`. Never run `reset --hard` while there are uncommitted changes you didn't make.
  - If the current branch is `master`, rename it: `git branch -m master main` (DEC-048).
- Set the identity locally: `git config user.name "Rehman Ayoub"` and `git config user.email "ranarehman333x@gmail.com"`.
- **Commit locally after each task or logical unit, as the work happens.** Several commits per day is fine. Use clear messages: `feat:`, `fix:`, `test:`, `docs:`, `chore:` (e.g. `feat(data): Who&When parser to step schema`).
- **Keep real timestamps.** Never use `--date`, never change `GIT_AUTHOR_DATE` / `GIT_COMMITTER_DATE`, never backdate.
- **Never squash, rebase, amend pushed commits, or force-push.** Don't push unless I ask.
- Never commit `.env`, `data/raw/`, `data/*.db`, `.venv/` or `_git_sync/`.
- Every task ends with **two commits**: the task's own commit(s), then `docs: update progress (task N)` (rule 10).

## 4. Tasks, in order

### Task 1 — Repo and environment
**Do:**
- Create `pyproject.toml` (Python 3.12, src layout, package `agentdoctor`, console entry `agentdoctor = agentdoctor.cli:main`, plus `python -m agentdoctor`), `.python-version`, `uv.lock`, `.gitignore`, `.env.example` (`GROQ_API_KEY=`, `GEMINI_API_KEY=`, `BUDGET_USD=20`), a README skeleton, the folder layout from `docs/06_technical_spec.md` §6, ruff and pytest config, and `logs/` with a JSONL logger.
- M1 dependencies: groq, google-genai, pandas, pyarrow, huggingface-hub, pydantic, python-dotenv, pyyaml, numpy, scipy, statsmodels, model2vec, tiktoken, pytest, pytest-cov, ruff. LightGBM/scikit-learn can wait until M2, but you may add them now.

**Tests:**
- `tests/test_smoke.py`: the package imports, and the CLI `--help` works.
- `tests/test_secrets.py`: fails if any git-tracked file contains `gsk_`, `AIza`, or a line `GROQ_API_KEY=`/`GEMINI_API_KEY=` followed by a non-empty value.

**Accept when:** `uv sync` works on a clean clone; `uv run pytest` passes; `uv run ruff check .` is clean; first commit made.

### Task 2 — Data download
**Do:**
- `agentdoctor data download` uses `huggingface_hub` to download:
  - `Kevin355/Who_and_When` (all files);
  - `Leoxx/whowhen_pro` — **only the text-split files**. List the repo files first and use `allow_patterns`; skip image and video.
- Save to `data/raw/`. Record each dataset's **HF commit hash**, file list, sizes and download date in `data/raw/MANIFEST.json`, which is committed.

**Tests:** manifest writer unit test (mock the hub).

**Accept when:** the files exist locally; `MANIFEST.json` is committed; no raw data is committed.

### Task 3 — Week-1 data checks (the multi-agent count is FIRST)
**Do:** `agentdoctor data check` writes `reports/week1_checks.md`, in this order:
1. **Who&When Pro text split:**
   - total rows;
   - rows with `ground_truth.agent` not null (= **M**), broken down by `framework` and `benchmark`;
   - the full lists of frameworks, benchmarks and `mode` codes, with counts;
   - which field identifies the **seed task** (for `group_id`), with evidence;
   - the steps-per-trace distribution;
   - the licence text from the dataset card.
2. **Apply the DEC-021 rule** (03 §8.2: M ≥ 1000 / 300–999 / < 300) and state which case applies. Do **not** count the GAIA-overlap removal yet; recompute M after Task 5 and report both numbers.
3. **Who&When:**
   - row counts per subset;
   - the exact keys inside `history` messages;
   - whether Hand-Crafted has extra fields;
   - whether `mistake_step` is 0- or 1-based, with evidence (compare a few rows with the `mistake_reason` text and the original repo's convention);
   - the distribution of `mistake_step` relative to run length.
4. **Token estimates (no API calls):** using `tiktoken` (`o200k_base`) as an approximation, the median and p90 tokens per trace for Who&When-AG, Who&When-HC and WWP text.

**Tests:** check functions on tiny fixture data in `tests/fixtures/`.

**Accept when:** the report exists with every item answered or explicitly marked "could not determine — reason"; M and the DEC-021 case are stated. **Show me the multi-agent section as soon as it's computed.**

### Task 4 — Common step schema, parsers and SQLite
**Do:**
- Pydantic models `Run`, `Step`, `Label` exactly as in `docs/03_data_spec.md` §3.7.
- `parse_who_when.py` and `parse_wwp.py` → the schema (step `idx` from 1; keep `reasoning` and `tool_args`; cast `mistake_step` to int with the convention from Task 3).
- `db.py` creates the tables from `docs/06_technical_spec.md` §4 (M1 needs `runs`, `steps`, `labels`, `llm_calls`, `predictions`, `experiments`).
- `agentdoctor data build` loads everything.

**Tests:**
- Golden-file tests: 3 hand-made fixture traces per format → expected JSON.
- Every label step is within 1..n.
- Agent labels exist in the run's agent list (or are null for single-agent).
- Round-trip DB write/read.

**Accept when:** all 184 Who&When runs and all WWP text runs load; parse failures are listed in the report (target 0; anything over 1% must be explained).

### Task 5 — GAIA-overlap removal (DEC-023)
**Do:**
- Compare every WWP text question with all Who&When questions:
  1. exact match after normalisation (lowercase, whitespace, punctuation) → **remove**;
  2. model2vec `minishlab/potion-base-8M` cosine ≥ 0.95 → **remove**;
  3. 0.90 ≤ cosine < 0.95 → **exclude for now** and write to `reports/overlap_review.csv` (both questions side by side) for my manual review.
- Mark removed runs with `split='excluded'` and an `excluded_reason`. Report counts by benchmark, and recompute M.

**Tests:** a toy overlap test with known pairs.

**Accept when:** counts are in `week1_checks.md`; the review CSV exists, even if empty.

### Task 6 — Grouped splits (DEC-022, DEC-006, DEC-021)
**Do:**
- Split WWP text runs (not excluded) **by `group_id`** into 70/15/15 train/val/test with seed 42, stratified by benchmark where possible.
- From **val**, carve two **disjoint** samples: `routerfit` (100) and `promptdev` (30), preferring multi-agent traces.
- From **test**, draw **Test B (120)** following the DEC-021 case.
- Who&When = `testA` (all 184).
- Write `data/splits/<name>.txt` (sorted run_ids) and `data/splits/SHA256SUMS`, and commit both.

**Tests:**
- No `group_id` appears in two splits.
- The samples are disjoint subsets of val/test.
- Sizes are as specified, or the shortfall is explained.
- Re-running gives identical hashes.

**Accept when:** the invariant tests pass; the hashes are committed; split sizes are in the report.

### Task 7 — LLM client, cache, pricing, ledger, budget guard
**Do:**
- `configs/models.yaml`: cheap = `openai/gpt-oss-20b`; strong = `gemini-4-hydrogen`; fallback = `gemini-3.5-flash-lite` (DEC-046). Nothing else may hard-code a model ID.
- `configs/pricing.yaml` with list prices, each with a source URL, a check date and an **effective-from date** (DEC-047), so each call is costed at the price on its run date. Values as of 11 Dec 2026 (USD per 1M tokens, input / output):
  - `openai/gpt-oss-20b`: $0.17 / $0.36 from 2026-12-01 (was $0.075 / $0.30 before);
  - `gemini-4-hydrogen`: $1.50 / $7.50 (strong);
  - `gemini-3.5-flash-lite`: $0.30 / $2.50 (fallback).

  **Re-check these prices on the official pages (Groq models page, Gemini pricing page); if they changed, update them and tell me.**
- `llm/client.py` — one interface: `complete(model, messages, schema, seed, purpose, run_id) -> (parsed_json, CallRecord)`.
  - Groq: JSON-schema structured output in strict mode for `openai/gpt-oss-20b`.
  - Gemini: `response_schema`, thinking level `low` (DEC-013). If the approved strong model rejects `low`, stop and ask me.
  - Retries: 1 JSON-repair retry, then abstain (DEC-034); backoff on 429/5xx honouring `retry-after`, max 5 tries.
- **SQLite cache** keyed by `sha256(model|messages|schema|params|seed)`.
- `budget.py`:
  - projects cost before each call;
  - raises `BudgetExceeded` if ledger + projection > `BUDGET_USD`;
  - takes per-experiment caps from config;
  - supports a free-tier flag that sets billed $ to 0 while still recording list-price $.
- CLI: `agentdoctor budget` (spend by purpose: paid vs list price), and `--dry-run` on batch commands.

**Tests (all mocked):**
- Pricing math.
- Cache hit means no second call and no second charge.
- The guard refuses at the cap.
- Retry/abstain path.
- Invalid step index → invalid.
- 429 backoff.

Add one `@pytest.mark.live` smoke test per provider, which I'll run manually.

**Accept when:** all tests pass; a live smoke call per provider works when I run it (I'll create the keys); `agentdoctor budget` shows the calls.

### Task 8 — Token/cost pilot and Gemini quota check
**Do:**
1. **Cheap pilot:** run **A1** (cheap, full log, all-at-once prompt v0 from `prompts/diagnoser_v0.md`; the output schema is `docs/04_system_spec.md` §4.1) on the **30 prompt-dev traces**, seed 0. Dry-run first.
2. **Strong pilot:** run **A2** (`gemini-4-hydrogen`, thinking `low`) on **10** prompt-dev traces. Record input, output and thinking tokens, and latency.
3. Check the Gemini **free-tier quota** for the approved strong model and its fallback (AI Studio rate-limit page or the API's rate-limit errors and headers). Report what you can verify; **ask me to read the AI Studio page if you can't access it**.
4. Write `reports/cost_pilot.md`:
   - the measured tokens per call by dataset and arm;
   - the **projected list-price and paid cost for the whole plan** (arms A1–A4 × sets in `docs/03_data_spec.md` §8.5, cheap 3 seeds, strong 1), using the **new** Groq price (DEC-047). If it projects more than $20 paid, say so clearly and list the R14 options from `docs/07_plan_risks.md`;
   - a recommendation for **DEC-012**, i.e. keep the approved strong model or switch to its fallback (DEC-046), using the rule in `decisions.md`.

   **Do not change DEC-012 yourself; report the recommendation.**

**Tests:** the projection function is unit-tested with fixed token numbers.

**Accept when:** the pilot report exists, and total M1 paid spend is ≤ $0.50.

### Task 9 — Baselines B0, B0r, B1 and the A1 prompt-dev result
**Do:**
- `baselines/position.py`:
  - **B0** = predict the step at the most common relative position in the **train** split, mapped to each run's length;
  - **B0r** = uniform random step, seed 42, averaged over 100 draws for the metric.
- `baselines/rules.py`: **B1** = first step with a tool-error pattern; else the first exact-duplicate step; else B0. Agent = that step's agent.
- `eval/metrics.py`:
  - agent accuracy (multi-agent runs only);
  - step-exact, ±1 and ±3 accuracy;
  - abstain/invalid rate;
  - **bootstrap 95% CI** (10,000 resamples, seed 42).
- Store predictions in `predictions`. Run B0/B0r/B1 on **testA, Test B, val, promptdev** (no LLM, $0). Report A1's prompt-dev numbers from Task 8.
- Write `reports/m1_baselines.md` with one table: rows = systems, columns = sets, cells = step acc [CI], agent acc [CI].

**Tests:** metrics on hand-computed cases; bootstrap CI on a toy example (it contains the point estimate; it is deterministic with the seed); B1 rules on fixture traces.

**Accept when:** the report is generated by one command and its numbers can be reproduced from the DB.

## 5. Definition of done for Milestone 1

- [ ] Tasks 1–9 accepted.
- [ ] `uv run pytest` green (live tests skipped); `ruff` clean.
- [ ] `reports/week1_checks.md`, `reports/cost_pilot.md` and `reports/m1_baselines.md` committed.
- [ ] Splits + SHA256SUMS committed; no raw data or secrets committed.
- [ ] Total paid spend ≤ $0.50 (from `agentdoctor budget`).
- [ ] A clean commit history with real timestamps.
- [ ] `docs/PROGRESS.md` updated after every task and committed; it shows M1 done and points to M2 (fast-track: prompt iteration + scorer v1 from 17 Dec).

## 6. What to report back to me when M1 is done

Send one message (ending with the HANDOFF block) with:
1. **Week-1 check outcomes:**
   - M (multi-agent WWP text traces) before and after overlap removal;
   - the DEC-021 case and what it means for the title;
   - the frameworks/benchmarks found;
   - the seed-task field;
   - the mode-code list and family mapping;
   - the Who&When step-index convention and history keys;
   - the overlap counts, and how many pairs need my review.
2. **Splits:** final sizes of train / val / routerfit / promptdev / testA / Test B, plus the hash file.
3. **Results:** the `m1_baselines.md` table (B0, B0r, B1 on all sets; A1 on prompt-dev) with CIs.
4. **Costs:** paid $ and list-price $ so far by purpose; the projected cost of the full plan; your DEC-012 recommendation.
5. **Decisions to revisit:** any new DEC entries you added, any spec mismatch you found, and anything that threatens the **8 Jan prompt freeze**, the **7 Feb freeze** or the **26 Mar paper gate**.
6. **Open questions** for me, collected in one list.
7. **The git log** for M1 (`git log --oneline --since="2026-12-11"`).
