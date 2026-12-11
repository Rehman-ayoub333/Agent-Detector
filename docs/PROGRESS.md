# AgentDoctor — PROGRESS (read this first)

> **RULE FOR EVERY NEW CHAT AND EVERY CLAUDE CODE SESSION**
> 1. Read this file **first**, before doing anything else.
> 2. Then read only the docs that the "Next step" section points to.
> 3. At the end of the session, or after each finished task, **update this file**:
>    - update "Current status" and "Next step";
>    - add one line to the session log;
>    - list any new decisions (and add them to `docs/decisions.md`).
> 4. Commit the update: `docs: update progress`. Use real timestamps; never squash or rebase.
> 5. **Advisor loop (DEC-050):** Claude Code is the only one that commits here. It ends each session with a HANDOFF block; Rehman pastes it to the planning chat (advisor), which sends back doc changes + the next prompt.

**Last updated:** 11 Dec 2026 · by: Claude Code (advisor parts A–C: decisions, .env, GitHub)

---

## 1. Project in 5 lines
- **Title:** AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems
- **Problem:** finding which agent, and at which step, caused a failed multi-agent LLM run. Strong LLMs do this only moderately well, and at high cost.
- **Approach:** a cheap ML step scorer (LightGBM, no LLM) feeds a router, which decides per run whether to trust a cheap LLM (Groq `openai/gpt-oss-20b`) or escalate to a strong LLM (`gemini-4-hydrogen`, DEC-046; replaces the retired `gemini-2.5-pro`). Results are reported as a cost–accuracy curve.
- **RQs:** RQ1 = scorer recall@k · RQ2 (main) = routing cost–accuracy trade-off · RQ3 (June only) = do fixes beat plain re-runs.
- **Data:**
  - Who&When (184 runs) = test only.
  - Who&When Pro text = train / val / test sample.
  - ResearchDesk (own HotpotQA app) = June only.
- **Hard limits:** $20 total paid API (enforced in code) · no Docker · no GPU · 8 GB RAM · Windows · Python only + Streamlit.

## 2. Where everything is
- Repo: `F:\PIAIC_6_PROJECTS\Agent_Detector`, branch **`main`** (DEC-048). History repaired from the bundle on 11 Dec at `a5cae4d`; **the bundle is now retired** (DEC-050) and Claude Code is the only writer.
- Also saved in the claude.ai project "Agent Detector": `agentdoctor/PROGRESS.md`, `agentdoctor/08_spec_freeze.md`, `agentdoctor/decisions.md`, `agentdoctor/09_claude_code_milestone1.md`.

| Doc | What it is |
|---|---|
| `docs/08_spec_freeze.md` | **Master summary**: frozen scope, stack + versions, gates, ready-to-code checklist |
| `docs/decisions.md` | All decisions (DEC-001…050, ADR-1…8). Newer entries override older docs. Changing one needs Rehman's OK |
| `docs/03_data_spec.md` | Data, splits, leakage rules, statistics (**§8 overrides earlier sections**) |
| `docs/04_system_spec.md` | Scorer, router, Diagnoser/Fixer schemas, taxonomy, evaluation tables |
| `docs/05_dashboard_design.md` | Streamlit pages + wireframes (May) |
| `docs/06_technical_spec.md` | Stack, architecture, DB schema, CLI, repo layout, NFRs |
| `docs/07_plan_risks.md` | Week-by-week plan (deadlines) + **⚡ fast-track targets at the top**, risks, definition of done |
| `docs/09_claude_code_milestone1.md` | **Claude Code prompt for Milestone 1, v3 (fast-track)** |
| `docs/00_proposal_v2.md` + `AgentDoctor_FYP_Proposal_v2.pdf` | Revised proposal for the supervisor |
| `docs/01`, `02`, `02a` | Background: understanding, validation, novelty/overlap check |

> Dates, model names and prices inside `03`, `04`, `06` are from 6 Nov. Where they differ, `decisions.md` (DEC-045…050) wins.

## 3. Current status (11 Dec 2026)
- ✅ Planning done and frozen (6 Nov); re-dated (DEC-045); **⚡ fast-track mode on (DEC-049)** — DEC-045 dates are deadlines, earlier targets in `07`.
- ✅ **DEC-046 approved:** strong = `gemini-4-hydrogen`, fallback = `gemini-3.5-flash-lite`.
- ✅ **Supervisor said start building.** He also wants a **methodology + technical document** → being written by the advisor chat (Docs artifact, exportable to Word/PDF).
- ✅ 5 Jan note: skipped. Semester ends mid/late Jan; Rehman full time.
- ⚠️ Groq price up (DEC-047); the M1 cost pilot re-checks the $20 plan.
- ✅ **Published to GitHub (DEC-055):** <https://github.com/Rehman-ayoub333/Agent-Detector>, branch `main`, **45 commits pushed**, in sync at `984d6b7`. GitHub's auto-created initial commit was merged once with `--allow-unrelated-histories`. Professional README + MIT `LICENSE` added. **From now on: push right after every commit.** The first push needed `http.postBuffer` raised and HTTP/1.1 after an HTTP 408 timeout; it then succeeded.
- ✅ **`.env` created and proven git-ignored** (`git check-ignore` → `.gitignore:2:.env`, absent from `git status`). `.env.example` is the agreed template with placeholders only.
- ⛔ **M1 held before any paid call — two key problems (11 Dec).** Both keys are present in `.env` and have the right shape for Groq (correct prefix, 56 chars) but the wrong shape for Gemini (prefix `AQ.`, 53 chars).
  1. **Both keys must be rotated.** Claude Code printed the file contents once while checking it, so both values entered the session transcript. No key was ever committed — `.env` is untracked and ignored — but a value in a log is a value to replace. Revoke and regenerate both, then paste the new ones.
  2. **The Gemini value does not look like an API key.** A Generative Language API key uses the documented Google prefix shown in `.env.example` and is about 39 characters; this one starts `AQ.` and is 53, which matches an AI Studio **ephemeral / Live-API token**. It would almost certainly fail authentication for `generateContent`. Take the key from AI Studio → **"Get API key"**, not from the Live-API or ephemeral-token panel.
  Nothing was spent: paid total is still **$0.00**.
- ✅ **DEC-055…058 recorded.** Push-after-commit; family mapping by code prefix (so `V.1` → verification); the 11 borderline overlap pairs stay excluded; Gemini tier = try free tier first and **stop and ask** if Hydrogen is refused, never auto-switch to the fallback.
- ✅ **Git repaired:** branch renamed `master` → `main`, history fast-forwarded to `a5cae4d`, identity set. Bundle retired (DEC-050).
- ⏳ **M1 Task 8 built, not run — blocked on keys + one approval.** Diagnoser, full-log view, prompt v0 (hashed, **not** frozen), 2 train-only few-shot examples, `arms run --dry-run`, the plan projection and `reports/cost_pilot.md` all exist. **Dry run:** A1 on 30 prompt-dev traces = **$0.0282 paid** (fine); A2 on 10 traces = **$0.1270 paid**, which is over the $0.10 that rule 5 lets me spend without asking → see §7 Q1. **Full plan A1–A4 over routerfit/testA/testB = $10.62 paid, which FITS the $20 cap** (A1 $1.14, A2 $5.13, A3 $0.71, A4 $3.64; 3232 calls).
- ✅ **M1 Task 9 done (no-LLM part) — B0, B0r, B1 + metrics with bootstrap CIs.** Step-exact: testA **B0 2.7 / B0r 9.7 / B1 10.3**; testB 23.3 / 16.2 / 22.5; val 36.9 / 19.0 / 37.9; promptdev 23.3 / 17.9 / 26.7. **Finding: B0 is worse than random on Who&When** (the WWP prior sits at relative position 0.975, i.e. the last step) — that is 03 §8.3's train/test shift, measured. 3747 predictions stored, $0.00 spent. A1's prompt-dev row is still to come from Task 8.
- ✅ **M1 Task 7 done (code + mocked tests) — LLM client, cache, pricing, ledger, $20 guard.** `configs/models.yaml` (DEC-046 models, thinking `low`) and `configs/pricing.yaml` (dated prices with source + check date, DEC-047). One `complete()` entry point with SQLite cache, 1 JSON-repair retry then abstain (DEC-034), 429/5xx backoff honouring `retry-after` (max 5), every call logged. `agentdoctor budget` works ($0.00 so far). **Prices re-checked on the official pages: unchanged — Groq $0.17/$0.36, Hydrogen $1.50/$7.50, Flash-Lite $0.30/$2.50.** ⏳ Only the 2 `@pytest.mark.live` smoke tests remain, and they need your keys.
- ✅ **M1 Task 6 done — grouped splits (seed 42), hashes committed.** `train 4376 · val 915 · test 943 · routerfit 100 · promptdev 30 · testB 120 · testA 184`. Split **by `group_id`** (1816/391/388 groups), stratified by benchmark — all 16 benchmarks reach all 3 splits. Test B = 120 multi-agent (DEC-021 "enough" case). Files written with LF and `data/splits/SHA256SUMS` committed; **a full re-run reproduced the hashes byte-identically**.
- ✅ **M1 Task 5 done — GAIA-overlap removal (DEC-023).** 6257 WWP questions × 184 Who&When questions. **23 runs excluded** (0 exact, 12 at cosine ≥ 0.95, 11 in the 0.90–0.95 review band), all of them `gaia` + `magentic-one`. **M: 2073 → 2050**, still the "enough" case, so the title and Test B are unchanged. `reports/overlap_review.csv` has the **11 pairs for Rehman** — they look like genuine GAIA duplicates to me; they stay excluded until reviewed.
- ✅ **M1 Task 4 done — step schema, parsers, SQLite.** `agentdoctor data build` loads **all 184 Who&When runs (4092 steps) and all 6257 WWP text runs (44212 steps) with 0 parse failures**. Pydantic `Run`/`Step`/`Label` per 03 §3.7 with the invariants enforced; `db.py` has the six M1 tables from 06 §4; report gained §5. Fixed a parser bug that had counted 2464 multi-agent WWP runs instead of 2073 (it fell back to `ground_truth.agents`; DEC-021 keys M on `agent`) — the two numbers now agree. 7 golden-file tests.
- ✅ **M1 Task 3 done — week-1 data checks** → `reports/week1_checks.md`. **Headline: M = 2073 of 6257 WWP text traces are multi-agent (33.1%), so DEC-021 is the "M ≥ 1000 (enough)" case → the title keeps "Multi-Agent Systems"** and Test B = 120 multi-agent traces from the test split. DEC-021 marked closed (to be re-confirmed after task 5). Other answers: 8 frameworks / 16 benchmarks; only `mathchat`, `magentic-one`, `macnet`, `metagpt` ever set an agent; **seed task = `task.query`** → 2599 groups from 6257 traces, so a row split would leak; **Who&When `mistake_step` is 0-based in both subsets**; Hand-Crafted has no `name` field and 3 out-of-range labels; label-step resolution 6253/6257 = 99.94%; WWP licence **cc-by-4.0** confirmed on the card. New entries **DEC-051/052/053** record the spec mismatches found.
- ✅ **M1 Task 2 done — data download.** `agentdoctor data download` → `data/raw/`. Who&When: all 188 files (2 parquet configs + 184 raw JSONs), 8.68 MB, HF commit `59b9fcba1aae`. Who&When Pro: `data/text.jsonl` only (75.6 MB) + `README.md` (licence **cc-by-4.0**, confirmed on the card) + `taxonomy.yaml` (error-mode codes), HF commit `0bd196c8a040`. The other WWP splits are 6.8 GB / 11.2 GB / 21 MB, so `allow_patterns` was essential. `data/raw/MANIFEST.json` committed with per-file size + sha256; raw data not committed.
- ✅ **M1 Task 1 done — repo and environment.** `pyproject.toml` (Python 3.12, src layout, console entry `agentdoctor`), `uv.lock`, `.gitignore`, `.gitattributes`, `.env.example`, README, the `06 §6` folder layout, ruff + pytest config (`live` marker), JSONL logger, CLI skeleton. **Every target pin in `08 §3` resolved exactly — no relaxations.** `uv run pytest`: 25 passed, 3 skipped. `uv run ruff check .`: clean.
- ❌ Groq and Gemini API keys: not yet created (needed for Task 7–8, target 15 Dec).

## 4. Next step (do these in order)

**Everything that can be done without an API key is done.** M1 is blocked on exactly one thing: the keys.

1. **Rehman: rotate both keys and fix the Gemini one** (see §3). Revoke the current Groq key at <https://console.groq.com/keys> and create a new one; in AI Studio use **"Get API key"** to create a proper API key (the prefix is documented in `.env.example`), not the `AQ.` ephemeral token that is in `.env` now. Paste both into `.env` (open in VS Code) and say "keys added".
2. **Claude Code, then, in one pass:** check the keys without printing them → `uv run pytest -m live -v` (2 smoke calls, < $0.01) → `agentdoctor pilot --dry-run` → `agentdoctor pilot --approve` (A2 approved to $0.127 by DEC-054; all of M1 stays ≤ $0.50) → finish `reports/cost_pilot.md` with the free-tier result and add A1's prompt-dev row to `reports/m1_baselines.md`. That closes Tasks 7, 8, 9 and all of M1.
3. If Gemini refuses `gemini-4-hydrogen` on the free tier, **DEC-058 says stop and ask Rehman** — do not switch to `gemini-3.5-flash-lite` unilaterally.
4. Then M2 (scorer v1 + frozen all-at-once baselines; ⚡ target 28 Dec, prompt freeze 8 Jan).

## 5. Milestones (re-dated 11 Dec, DEC-045)
| Milestone | Dates | Status |
|---|---|---|
| M1 Data foundation + first baseline | 11–24 Dec 2026 (⚡ target 16 Dec) | ⏳ tasks 1–6 + 9 done, 7–8 built but **blocked on API keys + §7 Q1** |
| Slack | 25–27 Dec | — |
| M2 Scorer v1 + frozen all-at-once baselines (🔒 prompt freeze 8 Jan; ⚡ target 28 Dec) | 28 Dec–17 Jan (⚡ target 17 Dec–3 Jan) | — |
| M3 Router (🔒 freeze 7 Feb; ⚡ target 17 Jan) | 18 Jan–7 Feb (⚡ target 4–17 Jan) | — |
| M4 Final runs + results (🔒 novelty re-check 1 Feb; 🔒 frozen 28 Feb; ⚡ target 7 Feb) | 8–28 Feb (⚡ target 18 Jan–7 Feb) | — |
| M5 Paper draft (🔒 26 Mar 2027, fixed; ⚡ v1 to supervisor 28 Feb) | 1–26 Mar (⚡ from 8 Feb) | — |
| M6 RQ3 / ResearchDesk | 5 Apr–2 May | — |
| M7 Dashboard | 3–30 May | — |
| M8 Final submission | 31 May–27 Jun | — |

## 5a. % complete (DEC-059 rule 3)

**Overall: 9%** · **Paper track (M1–M5): 13%**

Weights: M1 10 · M2 15 · M3 15 · M4 15 · M5 15 · M6 10 · M7 10 · M8 10 = 100.
Overall % = Σ(weight × that milestone's share done). Paper track = M1–M5 out of 70.

| Milestone | Weight | Share done | Contribution |
|---|---:|---:|---:|
| M1 Data foundation + baselines | 10 | 90% | 9.0 |
| M2 Scorer + frozen baselines | 15 | 0% | 0.0 |
| M3 Router | 15 | 0% | 0.0 |
| M4 Final runs + results | 15 | 0% | 0.0 |
| M5 Paper draft | 15 | 0% | 0.0 |
| M6 RQ3 / ResearchDesk | 10 | 0% | 0.0 |
| M7 Dashboard | 10 | 0% | 0.0 |
| M8 Final submission | 10 | 0% | 0.0 |
| **total** | **100** | | **9.0** |

M1 is at 90% because Tasks 1–6 and 9's no-LLM part are accepted and Tasks 7–8 are built and
tested; only the live smoke calls and the pilot run remain.

## 6. Budget ledger summary
- Paid API spend so far: **$0.00 — no API calls yet** (of $20). List-price $0.00.
- M1 cap: $0.50. First calls happen in Task 8 (cost pilot), and only on the 30 prompt-dev traces.

## 7. Open questions for Rehman

**Still open (none of them blocks M1):**

1. Exact semester exam dates (mid/late Jan) — to move that week's targets.
2. Supervisor's preferred format for the methodology document (Word or PDF) and any GCUF template.
3. Free disk space on your PC (optional; the bundle route is retired anyway).
4. **For the record, not a blocker:** which Gemini tier your key lands on. DEC-058 now tells me how to act either way — try the free tier, and stop and ask if Hydrogen is refused — so this is only useful context. The full plan projects **$10.62 paid**, which fits $20 even with no free tier at all.

**Answered 11 Dec:** DEC-046 approved · supervisor said start building + wants a methodology document · 5 Jan note skipped · semester ends mid/late Jan · full time (~10–12 focused h/day) · **DEC-054** A2 pilot approved at $0.127 · **DEC-055** push after every commit · **DEC-056** families map by code prefix, so `V.1` → verification · **DEC-057** the 11 borderline overlap pairs stay excluded · **DEC-058** Gemini tier rule · `03` amended with a pointer to DEC-051…053 instead of a rewrite · `08 §3` and `06 §1` uv version corrected to the installed **0.7.13**.

## 8. Session log (newest first, one line each)
- **2026-12-11** — Claude Code: advisor parts A–C done. **DEC-055…058** recorded; `03` pointer line + uv version corrected in `08`/`06`; `.env` created and proven ignored; **repo published to GitHub with README + MIT licence, 45 commits pushed, in sync at `984d6b7`**. Fixed `uv sync` not installing pytest (the README's quickstart would have failed) and tightened the secret scan instead of loosening it for the new `.env.example`. Next: Rehman pastes the keys, then I finish M1 in one pass.
- **2026-12-11** — Claude Code: Task 9 no-LLM part done (B0/B0r/B1 + bootstrap CIs; **B0 2.7 / B0r 9.7 / B1 10.3 step-exact on testA**; B0 below random there = the 03 §8.3 shift measured) and Task 8 fully built but not run (**full plan projects $10.62 paid, fits $20**; A2's 10-trace batch projects $0.127 so it needs approval). 379 tests green, $0.00 spent. **Blocked on: API keys + §7 Q1/Q2.**
- **2026-12-11** — Claude Code: Task 7 code done (LLM client + cache + dated pricing + $20 guard, 69 mocked tests; prices re-checked and unchanged; found the Gemini free-tier contradiction between Google's two pages). Next: Task 9's no-LLM baselines while waiting for keys.
- **2026-12-11** — Claude Code: Task 6 done (grouped splits seed 42: **train 4376 / val 915 / test 943 / routerfit 100 / promptdev 30 / testB 120 / testA 184**; SHA256SUMS committed and reproduced byte-identically). **Tasks 1–6 done, so the data foundation is complete, 3 days ahead of the 14 Dec target.** Next: Task 7 LLM client (needs no key until the live smoke tests).
- **2026-12-11** — Claude Code: Task 5 done (GAIA-overlap removal; 23 runs excluded, all gaia/magentic-one; **M 2073 → 2050**, case unchanged; 11 pairs in `reports/overlap_review.csv` for Rehman). Next: Task 6 grouped splits.
- **2026-12-11** — Claude Code: Task 4 done (schema + both parsers + SQLite; **184 + 6257 runs, 48304 steps, 0 parse failures**; fixed the multi-agent count to agree with M = 2073). Next: Task 5 GAIA-overlap removal.
- **2026-12-11** — Claude Code: Task 3 done (week-1 checks; **M = 2073 → DEC-021 "enough" case, title keeps "Multi-Agent Systems"**; seed task = `task.query`, 2599 groups; Who&When steps **0-based**; label resolution 99.94%; DEC-051/052/053 added). Next: Task 4 schema + parsers + SQLite.
- **2026-12-11** — Claude Code: Task 2 done (data download; Who&When 188 files / 8.68 MB, WWP text 75.6 MB + taxonomy.yaml; MANIFEST.json with HF shas + sha256 committed; WWP licence cc-by-4.0 confirmed). Next: Task 3 week-1 checks.
- **2026-12-11** — Claude Code: git repaired (→ `main` @ `a5cae4d`, bundle retired); Task 1 done (uv env with all `08 §3` pins exact, repo layout, CLI skeleton, JSONL logger, smoke + secret-scan tests green, ruff clean). Next: Task 2 data download.
- **2026-12-11** — Advisor: DEC-046 approved; fast-track mode (DEC-049); one writer + HANDOFF loop (DEC-050); M1 prompt v3. Next: Claude Code git repair + Tasks 1–6.
- **2026-12-11** — Planning chat: re-dated the plan (DEC-045); found `gemini-2.5-pro` retired (DEC-046 proposed) and new Groq price (DEC-047); branch rule (DEC-048); wrote M1 prompt v2. Next: Rehman answers §7, then runs M1 in Claude Code.
- **2026-12-11** — Planning chat: created this PROGRESS file and the new-chat handoff. Next: re-date the plan, then the M1 Claude Code prompt.
- **2026-11-06** — Planning chat: Phases 1–7 done; decisions log; spec freeze; M1 prompt; proposal v2 + PDF. Planning frozen.
