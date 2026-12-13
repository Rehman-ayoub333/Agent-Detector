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

**Last updated:** 12 Dec 2026 · by: Claude Code (M2 parts 1–5; ⛔ blocked on §7 Q-A)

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
| `docs/decisions.md` | All decisions (DEC-001…069, ADR-1…8). Newer entries override older docs. Changing one needs Rehman's OK |
| `docs/03_data_spec.md` | Data, splits, leakage rules, statistics (**§8 overrides earlier sections**) |
| `docs/04_system_spec.md` | Scorer, router, Diagnoser/Fixer schemas, taxonomy, evaluation tables |
| `docs/05_dashboard_design.md` | Streamlit pages + wireframes (May) |
| `docs/06_technical_spec.md` | Stack, architecture, DB schema, CLI, repo layout, NFRs |
| `docs/07_plan_risks.md` | Week-by-week plan (deadlines) + **⚡ fast-track targets at the top**, risks, definition of done |
| `docs/09_claude_code_milestone1.md` | **Claude Code prompt for Milestone 1, v3 (fast-track)** |
| `docs/00_proposal_v2.md` + `AgentDoctor_FYP_Proposal_v2.pdf` | Revised proposal for the supervisor |
| `docs/01`, `02`, `02a` | Background: understanding, validation, novelty/overlap check |

**Files that bind rather than describe** — code reads these, so a change to one changes results:

| File | What it binds |
|---|---|
| `configs/frozen.yaml` | **The prompt freeze (DEC-069).** sha256 of every prompt file, plus the budgets, pacing, prompt cap and filter width a frozen result was produced under. `src/agentdoctor/freeze.py` enforces it: `run_arm` refuses to spend if anything drifted, and `tests/test_freeze.py` fails if a frozen file is edited. Verify any time with `agentdoctor freeze` |
| `configs/models.yaml` | Model ids, roles and per-experiment caps. The **only** place a model id may come from (09 rule 11) |
| `configs/pricing.yaml` | Dated list prices with their source URL and check date, standard and batch (DEC-014, DEC-047, DEC-064) |
| `prompts/diagnoser_v0.md`, `prompts/fewshot_wwp_train.json` | The frozen prompt and its train-split examples. **Do not edit**: a change needs a new version, a new DEC and a new freeze |
| `results/arm_runs.md` | One row per finished arm run — cost, trimmed count, batch id, turnaround. Carries **no accuracy column** on purpose (DEC-060). The database holds the predictions but is not committed |

> Dates, model names and prices inside `03`, `04`, `06` are from 6 Nov. Where they differ, `decisions.md` wins (DEC-045…069).

## 3. Current status (12 Dec 2026)
- ✅ **UNBLOCKED — Rehman's decision of 12 Dec (DEC-064): the strong model is `claude-sonnet-5-5` on the Anthropic Message Batches API, and Gemini is dropped.** The Gemini free tier is 20 requests/day (its own error text) and paid needs a $30 prepay, over the whole project budget. The Batches API removes the throughput problem outright — the queue is server-side, so there is nothing to pace — at **half** the token price. **Verified against the API before switching, not assumed:** the Models API reports `claude-sonnet-5-5` (created 2026-09-28, batch supported, 1M context) and reports `thinking.types.disabled.supported = false`, so **thinking cannot be turned off on this model**; the closest setting to DEC-013's "low" is adaptive thinking at `effort: low`, which is what runs. `temperature` is kept in `models.yaml` as specified but **not sent**, because this model 400s on a non-default sampling parameter. Prices from docs.claude.com, checked 12 Dec: **$2/$10 standard, $1/$5 batch**.
- 🎉 **BOTH ARMS NOW PASS DEC-034's 5% INVALID CEILING — at 0%.** On all 30 prompt-dev traces (`reports/prompt_dev.md`): **A1 step-exact 66.7% [50.0, 83.3]**, agent 73.3% [56.7, 90.0]; **A2 step-exact 80.0% [63.3, 93.3]**, agent 86.7% [73.3, 96.7]. A1 came 20% → 7% → **0%** invalid and A2 50% → **0%**. The baselines on the same traces are B0 23.3%, B0r 10.0%, B1 26.7%, so both arms are well clear of them. A2's batch returned in **199 s** for 30 requests with **0** fallbacks to the standard API. Cost: A1 $0.0251, A2 $0.2040, **$0.2291 of promptdev's $1.00 cap**.
- ✅ **The 18% of Test A that was unservable is now servable (DEC-065).** Groq's 8,000 TPM limit is now measured rather than guessed: on all 28 successful calls its own `prompt_tokens` = our local `o200k` estimate **+ 276 exactly, zero variance**, and on both stored 413s the error's `Requested` = that estimate **+ 761**. Since `max_output_tokens` was 2,000 at the time, **"Requested" is not input + output budget** — so the cap is `8,000 - 500 = 7,500` metered tokens (7,224 as we estimate it), and the 500 margin is exactly what covers the measured 485-token allowance. After trimming (top-k steps protected, farthest-from-top-k dropped first, `[trimmed N steps]` markers in place, original step numbers kept): **0 prompts over the cap on Test A and val**, 37 of 184 Test A prompts trimmed (20%). **The same capped prompt goes to both arms**, so RQ2 still compares models and not prompts. The two traces that had been permanently unservable now answer correctly.
- ✅ **Groq pacing is token-aware (DEC-066).** The pacer waits until (tokens requested in the last 60 s + this request) ≤ 8,000, which is the quantity Groq actually meters. The old fixed 2.0 s gap allowed roughly **ten times** the permitted rate; the M1 run only stayed legal because the model's own ~25 s latency paced it by accident.
- ✅ **The filter width is relative now (DEC-067): `k = max(2, ceil(0.10 × n_steps))`.** Provenance checked as asked — **no DEC ever set `k = 2`**; DEC-011 fixes the view's shape and leaves `k` open, and 2 was a *measurement* on the 6-step validation median. On validation the adopted width gives **recall@k_rel 94.7% [93.2, 96.2]** keeping **38.6%** of a trace (median k = 2, mean 2.11). It gives **k = 4** at Who&When Hand-Crafted's median (32 steps) and **k = 13** at its p90 (123), lifting what is kept on Hand-Crafted from 8.3% to 13.3%. No test metric computed (DEC-060).
- ⚠️ **The length-only baseline is now a mandatory row in every scorer report (DEC-068) — and at the production width the gap is *bigger* than S1 suggested.** Length-only reaches **81.7%** at `k_rel` against the ranker's **94.7%**, a **13.0-point** gap, where at fixed k = 3 it was only 8.5 points (88.5% vs 97.0%). So the semantic features earn more at the width we will actually use. The S1 warning still stands as an upper-bound caution, but it reads less damningly than it did.
- ✅ **M2 Part 2 done (A1) — `reports/prompt_dev.md`.** DEC-061's bigger output budget **worked**: A1's invalid/abstain rate fell from **20% → 7%**, and all four `error_400` (empty-generation) failures are gone. A1 on 30 traces: step-exact **63.3% [46.7, 80.0]**, agent **70.0% [53.3, 86.7]** (up from 63.3%). Note the honest reading: step accuracy did not move, because the four recovered traces were answered *wrongly* — only agent accuracy improved. The remaining 2 invalids are the oversized prompts, which cannot be fixed by budget (see below). ⚠️ A2's re-run never stored anything: the daily quota stopped it, so its row is pilot-era and **not comparable**.
- 🔴 **Groq's 413 is a tokens-per-minute limit, not a payload limit** — the stored error says *"tokens per minute (TPM): Limit 8000, Requested 8809"*. Two consequences: **(1)** any single prompt above 8,000 tokens is **permanently unservable** on the free tier, which is **33 of 184 Test A runs (18%)**; **(2)** `pacing_seconds.groq = 2.0` is far too fast for 8,000 TPM — about 23 s would be needed at ~3,000 tokens/prompt. This run only survived because the model's own ~25 s latency paced it by accident. Flagged, not changed, because 2.0 came from DEC-061.
- ⚠️ **M2 Part 5 — the shift checks found a warning sign.** **S1: three length features alone reach recall@3 88.5%, only 8.5 points behind the full model's 97.0%.** So most of what the scorer knows is step length — exactly the regularity fault injection creates. This **overrides** the more optimistic reading from feature-importance gain in the earlier report: ranking high by gain is not the same as being necessary, and the length-only model shows the semantic features add little. **Treat the 97% as an upper bound.** **S2:** smallest relative window is **r = 0.10** at 94.7% recall (k = 2 on the 6-step val median, but k = 6 on a 60-step Who&When trace). **S3:** Who&When Hand-Crafted has a median of 32 steps and a p90 of 123, so a fixed k = 2 keeps only **8.3%** of a trace against **38.2%** on WWP val — the filter width was tuned on traces an order of magnitude shorter than the ones it will be used on.
- ✅ **M2 Part 1 done — step scorer v1** (`reports/scorer_v1.md`, no API calls, $0). **The 04 §2.6 "good enough" gate PASSES.** On validation, the LGBMRanker reaches **recall@1 84.6% [82.2, 86.9]** and **recall@3 97.0% [95.8, 98.1]**, against B0's 37.1% / 75.8% and B0r's 20.4% / 59.4%; LogReg lands between at 62.9% / 89.6%. Margin over B0 at recall@3 is **+21.2 points** (needs +10), and the **smallest k reaching 90% recall is k = 2** against a budget of 2.4 steps (40% of the 6-step median). 44 features per step with **PCA and scaler fit on train only**; grid of 8 settings, best = 31 leaves / lr 0.05 / min_child 30, stopping at iteration 178. Scores for every split plus Who&When are in `step_scores` (`scorer_version = v1`). **Caveat stated in the report: these are in-domain numbers.** M1 already measured B0 collapsing from 36.9% on val to 2.7% on Who&When, so the out-of-domain figure will be far lower — which is exactly why DEC-060 holds the test numbers back until after the router freeze.
- ✅ Planning done and frozen (6 Nov); re-dated (DEC-045); **⚡ fast-track mode on (DEC-049)** — DEC-045 dates are deadlines, earlier targets in `07`.
- ✅ **DEC-046 approved:** strong = `gemini-4-hydrogen`, fallback = `gemini-3.5-flash-lite`.
- ✅ **Supervisor said start building.** He also wants a **methodology + technical document** → being written by the advisor chat (Docs artifact, exportable to Word/PDF).
- ✅ 5 Jan note: skipped. Semester ends mid/late Jan; Rehman full time.
- ⚠️ Groq price up (DEC-047); the M1 cost pilot re-checks the $20 plan.
- ✅ **Published to GitHub (DEC-055):** <https://github.com/Rehman-ayoub333/Agent-Detector>, branch `main`, **45 commits pushed**, in sync at `984d6b7`. GitHub's auto-created initial commit was merged once with `--allow-unrelated-histories`. Professional README + MIT `LICENSE` added. **From now on: push right after every commit.** The first push needed `http.postBuffer` raised and HTTP/1.1 after an HTTP 408 timeout; it then succeeded.
- ✅ **`.env` created and proven git-ignored** (`git check-ignore` → `.gitignore:2:.env`, absent from `git status`). `.env.example` is the agreed template with placeholders only.
- ✅ **M1 Task 7 fully accepted — both live smoke tests pass.** Groq and Gemini each identified the planted error in the toy trace. Three real defects were found that no mocked test could catch, all fixed: Gemini's `response_schema` rejects JSON Schema's `["string","null"]` union (new `llm/schema_convert.py`, which raises rather than silently dropping a keyword); `gpt-oss-20b` needs far more than a 300-token output budget because reasoning is billed as completion tokens; and the live tests wrote to a throwaway DB so real spend never reached the ledger the $20 cap guards. The key-shape checker also wrongly flagged a valid `AQ.`-prefixed Gemini key — false alarm, fixed.
- ✅ **M1 Task 8 done — `reports/cost_pilot.md`.** A1 ran on all 30 prompt-dev traces, A2 on 10. **Measured:** Groq 3732 in / 358 out per call, ~25 s; Gemini 4949 in / 106 out / 494 thinking, ~11 s per successful call. **Full-plan projection with measured tokens: $9.41 paid of $20** (down from the $10.62 estimate). The report can now be rebuilt from the ledger with `agentdoctor pilot --report-only`, which costs nothing — needed because the first run was killed by a shell timeout *after* both arms had stored their answers.
- ⚠️ **Two call-level failures the pilot exposed, both to fix before the 8 Jan freeze.** (1) **A1: 6 of 30 traces produced no answer** — 4× `error_400` (Groq strict-schema `json_validate_failed` with an empty generation, because reasoning consumed the 800-token cap) and 2× `error_413` (request too large). (2) **A2: 8× `error_429`** — the key reaches `gemini-4-hydrogen` but is throttled hard, and 2 traces exhausted all 5 attempts. **Invalid/abstain rates are 20% (A1) and 50% (A2) against DEC-034's 5% ceiling**, so the prompt and output budget get fixed, not the traces dropped.
- ✅ **M1 Task 9 complete — A1's prompt-dev row added.** A1 **63.3% [46.7, 80.0]** step-exact on prompt-dev, against B1's 26.7% [10.0, 43.3] and B0's 23.3%; CIs barely overlap. A1's agent accuracy is also 63.3%, abstain rate 20%.
- ℹ️ **Gemini tier: answered for access, not for money.** The model is reachable, so DEC-058's stop-and-ask trigger did **not** fire. The 8 × 429 pattern is per-minute throttling, not a daily ceiling, so ADR-4's "under 50 requests/day" trigger is not demonstrated either. **Our `billed_usd` is computed from config, not reported by Google — only Rehman's AI Studio / Cloud billing page can say whether these calls actually cost anything.**
- 📌 **DEC-012 recommendation: keep `gemini-4-hydrogen`, no change.** Neither ADR-4 trigger fired (one untested, one unobserved); the problem is throughput, not model choice; and the fallback is a weaker model on the same throttled account, which would shrink the cheap-vs-strong gap RQ2 depends on. Budget is not the constraint at $9.41 of $20.
- ✅ **DEC-055…058 recorded.** Push-after-commit; family mapping by code prefix (so `V.1` → verification); the 11 borderline overlap pairs stay excluded; Gemini tier = try free tier first and **stop and ask** if Hydrogen is refused, never auto-switch to the fallback.
- ✅ **Git repaired:** branch renamed `master` → `main`, history fast-forwarded to `a5cae4d`, identity set. Bundle retired (DEC-050).
- ✅ **M1 Task 9 (no-LLM part) — B0, B0r, B1 + metrics with bootstrap CIs.** Step-exact: testA **B0 2.7 / B0r 9.7 / B1 10.3**; testB 23.3 / 16.2 / 22.5; val 36.9 / 19.0 / 37.9; promptdev 23.3 / 17.9 / 26.7. **Finding: B0 is worse than random on Who&When** (the WWP prior sits at relative position 0.975, i.e. the last step) — that is 03 §8.3's train/test shift, measured. 3747 predictions stored, $0.00 spent. A1's prompt-dev row is still to come from Task 8.
- ✅ **M1 Task 7 done (code + mocked tests) — LLM client, cache, pricing, ledger, $20 guard.** `configs/models.yaml` (DEC-046 models, thinking `low`) and `configs/pricing.yaml` (dated prices with source + check date, DEC-047). One `complete()` entry point with SQLite cache, 1 JSON-repair retry then abstain (DEC-034), 429/5xx backoff honouring `retry-after` (max 5), every call logged. `agentdoctor budget` works ($0.00 so far). **Prices re-checked on the official pages: unchanged — Groq $0.17/$0.36, Hydrogen $1.50/$7.50, Flash-Lite $0.30/$2.50.** ⏳ Only the 2 `@pytest.mark.live` smoke tests remain, and they need your keys.
- ✅ **M1 Task 6 done — grouped splits (seed 42), hashes committed.** `train 4376 · val 915 · test 943 · routerfit 100 · promptdev 30 · testB 120 · testA 184`. Split **by `group_id`** (1816/391/388 groups), stratified by benchmark — all 16 benchmarks reach all 3 splits. Test B = 120 multi-agent (DEC-021 "enough" case). Files written with LF and `data/splits/SHA256SUMS` committed; **a full re-run reproduced the hashes byte-identically**.
- ✅ **M1 Task 5 done — GAIA-overlap removal (DEC-023).** 6257 WWP questions × 184 Who&When questions. **23 runs excluded** (0 exact, 12 at cosine ≥ 0.95, 11 in the 0.90–0.95 review band), all of them `gaia` + `magentic-one`. **M: 2073 → 2050**, still the "enough" case, so the title and Test B are unchanged. `reports/overlap_review.csv` has the **11 pairs for Rehman** — they look like genuine GAIA duplicates to me; they stay excluded until reviewed.
- ✅ **M1 Task 4 done — step schema, parsers, SQLite.** `agentdoctor data build` loads **all 184 Who&When runs (4092 steps) and all 6257 WWP text runs (44212 steps) with 0 parse failures**. Pydantic `Run`/`Step`/`Label` per 03 §3.7 with the invariants enforced; `db.py` has the six M1 tables from 06 §4; report gained §5. Fixed a parser bug that had counted 2464 multi-agent WWP runs instead of 2073 (it fell back to `ground_truth.agents`; DEC-021 keys M on `agent`) — the two numbers now agree. 7 golden-file tests.
- ✅ **M1 Task 3 done — week-1 data checks** → `reports/week1_checks.md`. **Headline: M = 2073 of 6257 WWP text traces are multi-agent (33.1%), so DEC-021 is the "M ≥ 1000 (enough)" case → the title keeps "Multi-Agent Systems"** and Test B = 120 multi-agent traces from the test split. DEC-021 marked closed (to be re-confirmed after task 5). Other answers: 8 frameworks / 16 benchmarks; only `mathchat`, `magentic-one`, `macnet`, `metagpt` ever set an agent; **seed task = `task.query`** → 2599 groups from 6257 traces, so a row split would leak; **Who&When `mistake_step` is 0-based in both subsets**; Hand-Crafted has no `name` field and 3 out-of-range labels; label-step resolution 6253/6257 = 99.94%; WWP licence **cc-by-4.0** confirmed on the card. New entries **DEC-051/052/053** record the spec mismatches found.
- ✅ **M1 Task 2 done — data download.** `agentdoctor data download` → `data/raw/`. Who&When: all 188 files (2 parquet configs + 184 raw JSONs), 8.68 MB, HF commit `59b9fcba1aae`. Who&When Pro: `data/text.jsonl` only (75.6 MB) + `README.md` (licence **cc-by-4.0**, confirmed on the card) + `taxonomy.yaml` (error-mode codes), HF commit `0bd196c8a040`. The other WWP splits are 6.8 GB / 11.2 GB / 21 MB, so `allow_patterns` was essential. `data/raw/MANIFEST.json` committed with per-file size + sha256; raw data not committed.
- ✅ **M1 Task 1 done — repo and environment.** `pyproject.toml` (Python 3.12, src layout, console entry `agentdoctor`), `uv.lock`, `.gitignore`, `.gitattributes`, `.env.example`, README, the `06 §6` folder layout, ruff + pytest config (`live` marker), JSONL logger, CLI skeleton. **Every target pin in `08 §3` resolved exactly — no relaxations.** `uv run pytest`: 25 passed, 3 skipped. `uv run ruff check .`: clean.
- ❌ Groq and Gemini API keys: not yet created (needed for Task 7–8, target 15 Dec).

## 4. Next step (do these in order)

**✅ M1 is complete.** All 9 tasks accepted. **M2 is at 65%**: the scorer, the shift checks, the strong-model switch, the prompt cap, the pacer and the relative width are all done, and both arms are inside DEC-034's ceiling.

1. **⛔ Rehman's call, and the only thing blocking M2: freeze the all-at-once prompt?** Both arms are at 0% invalid on prompt-dev, which is the condition DEC-034 set for the freeze, and the ⚡ target date was 28 Dec (deadline 8 Jan). **Nothing has been frozen — DEC-024 makes the freeze a gate, not a step, so it waits for you.** Say the word and the next session freezes `prompts/diagnoser_v0.md` with its hash plus the budget and pacing settings (DEC-061 freezes them together).
2. **Then M2 Part 3 — the filtered view and A1/A2 on Tests A+B**, which DEC-024 only allows after the freeze. The relative `k` from DEC-067 is the width the view builder will use (DEC-011). Projected cost for the whole remaining plan is **$5.60**, so Test A and B are affordable several times over.
3. **Optional, cheap, and worth it before the freeze:** re-check the output budget. A2's measured output is only **148 tokens** against its 1,600 budget, and A1's 412 against 2,000. Trimming the strong arm's budget would not save money (we are charged for what is generated, not for the cap) but it *would* loosen the Groq pacer, which reserves `max_output_tokens` in its window.

## 5. Milestones (re-dated 11 Dec, DEC-045)
| Milestone | Dates | Status |
|---|---|---|
| M1 Data foundation + first baseline | 11–24 Dec 2026 (⚡ target 16 Dec) | ✅ **done 11 Dec**, 5 days ahead of the fast-track target |
| Slack | 25–27 Dec | — |
| M2 Scorer v1 + frozen all-at-once baselines (🔒 prompt freeze **done 13 Dec**, 26 days before the 8 Jan deadline; ⚡ target was 28 Dec) | 28 Dec–17 Jan (⚡ target 17 Dec–3 Jan) | ⏳ **65%** — scorer, shift checks, strong-model switch, prompt cap, pacer and relative k all done; **both arms at 0% invalid**. Waiting on Rehman for the prompt freeze |
| M3 Router (🔒 freeze 7 Feb; ⚡ target 17 Jan) | 18 Jan–7 Feb (⚡ target 4–17 Jan) | — |
| M4 Final runs + results (🔒 novelty re-check 1 Feb; 🔒 frozen 28 Feb; ⚡ target 7 Feb) | 8–28 Feb (⚡ target 18 Jan–7 Feb) | — |
| M5 Paper draft (🔒 26 Mar 2027, fixed; ⚡ v1 to supervisor 28 Feb) | 1–26 Mar (⚡ from 8 Feb) | — |
| M6 RQ3 / ResearchDesk | 5 Apr–2 May | — |
| M7 Dashboard | 3–30 May | — |
| M8 Final submission | 31 May–27 Jun | — |

## 5a. % complete (DEC-059 rule 3)

**Overall: 19.8%** · **Paper track (M1–M5): 28.2%**

Weights: M1 10 · M2 15 · M3 15 · M4 15 · M5 15 · M6 10 · M7 10 · M8 10 = 100.
Overall % = Σ(weight × that milestone's share done). Paper track = M1–M5 out of 70.

| Milestone | Weight | Share done | Contribution |
|---|---:|---:|---:|
| M1 Data foundation + baselines | 10 | **100%** | **10.0** |
| M2 Scorer + frozen baselines | 15 | **65%** | **9.8** |
| M3 Router | 15 | 0% | 0.0 |
| M4 Final runs + results | 15 | 0% | 0.0 |
| M5 Paper draft | 15 | 0% | 0.0 |
| M6 RQ3 / ResearchDesk | 10 | 0% | 0.0 |
| M7 Dashboard | 10 | 0% | 0.0 |
| M8 Final submission | 10 | 0% | 0.0 |
| **total** | **100** | | **19.8** |

M1 is at 100%: all 9 tasks accepted, three reports committed, splits hashed and reproducible,
and $0.1189 spent of the $0.50 allowance.

M2 is at 65%: scorer v1 trained, gated and stored; the shift-risk checks done; **the strong-arm
blocker resolved and the model switched (DEC-064)**; **both arms inside DEC-034's 5% invalid
ceiling, at 0%**; the prompt cap and trim built and verified (DEC-065); the Groq pacer corrected
(DEC-066); the filter width made relative (DEC-067). What remains is the **prompt freeze** (yours
to call), the filtered view, and A1/A2 on Tests A+B.

## 6. Budget ledger summary

From `agentdoctor budget` on 12 Dec 2026, after the DEC-064 switch and the prompt-dev re-run:

- Paid: **$0.3729** of $20 · list price: **$0.3729** (DEC-014) · 128 calls · **$19.63 left**.
- By purpose: `promptdev` $0.2291 of its $1.00 cap (69 calls) · `pilot` $0.1160 (54) · `smoke` $0.0279 (5).
- By model: `claude-sonnet-5-5` $0.2289 (33 calls, batch price) · `gemini-4-hydrogen` $0.1003 (31, retired) · `openai/gpt-oss-20b` $0.0437 (64).
- **Nothing is free any more.** DEC-064 dropped Gemini and the Anthropic API has no free tier, so paid = list price everywhere. That is the honest basis the paper wanted (§7 Q1 of the old list is now moot).
- **Full remaining plan projects $5.60 paid, $5.77 including what is spent — of $20.** Measured from the ledger, not estimated: per-call tokens from `llm_calls`, per-set prompt sizes from the token survey **after trimming**, and a tokenizer calibration of **1.648** taken from the strong model's own billed rows against our local estimate. No per-experiment cap is breached (routerfit $1.28 of $3.00, tests $4.31 of $8.00). Rebuild it any time with `agentdoctor strong project` — it makes no calls.
- Worst case, if every strong call hit its full 1,600-token output budget instead of the measured 148, the plan would be about **$11.70** — still inside $20.

## 7. Open questions for Rehman

**⛔ Q-D — the one gate: freeze the all-at-once prompt?** DEC-034's condition is met (both arms 0% invalid on prompt-dev, against the 5% ceiling), and DEC-024 says the prompt freezes before any arm sees a test set. The ⚡ target was 28 Dec, the deadline 8 Jan. **I have frozen nothing.** If you say go, the next session writes the prompt hash plus the DEC-061 budget and pacing settings into `configs/frozen.yaml` and then runs A1/A2 on Tests A+B.

**Q-E — not blocking: is the length-only reading now acceptable?** S1's warning was that three length features alone reach recall@3 88.5% against the full model's 97.0% (8.5 points). At the width we will actually use it is **81.7% vs 94.7%, a 13.0-point gap**, so the semantic features look better than S1 suggested — but the headline is still an in-domain number and the honest caveat stands. DEC-068 now forces the baseline row into every scorer report, so this cannot be quietly dropped from the paper.

**Q-F — not blocking: the mandatory baseline in the prompt-dev report.** You asked for "the length-only baseline row" in the scorer **and** prompt-dev reports. The scorer report has exactly that row. A diagnosis report has no length-only equivalent, so there I added the **no-LLM baselines on the same 30 traces** (B0 23.3%, B0r 10.0%, B1 26.7%, read from the `predictions` table) under DEC-068's principle — never quote an LLM number without the model-free one beside it. Say if you meant something different.

**Answered 12 Dec by your decision + measurement:** ~~Q-A Gemini's 20/day quota~~ → DEC-064, model switched. ~~Q-B Groq's 8,000 TPM~~ → DEC-065, prompt capped and trimmed, 0 over cap. ~~Q-C `pacing_seconds.groq = 2.0`~~ → DEC-066, token-aware. The old Q1 (whether the Gemini calls really cost money) is moot: Gemini is retired and the new strong arm is plainly paid.

**Still open (none blocks M2):**

1. Exact semester exam dates (mid/late Jan) — to move that week's targets.
2. Supervisor's preferred format for the methodology document (Word or PDF) and any GCUF template.
3. **For the record:** `GEMINI_API_KEY` is still in `.env` and still reported by `agentdoctor keys`. Nothing can call it (every Gemini model is `forbidden`), but you may want to delete it.

## 8. Session log (newest first, one line each)
- **2026-12-12** — Claude Code: advisor parts 1–5, **DEC-064…068**. **Strong model switched to `claude-sonnet-5-5` on the Anthropic Batch API; Gemini dropped** — verified against the Models API first (thinking cannot be disabled on this model, so `effort: low` is the closest setting to DEC-013; `temperature` 400s and is deliberately not sent). Live smoke 3/3, then **both arms re-run on all 30 prompt-dev traces: A1 66.7% [50.0, 83.3] step-exact, A2 80.0% [63.3, 93.3], and invalid rates of 0% against DEC-034's 5% ceiling** (A1 20→7→0, A2 50→0). **Groq's 8,000 TPM measured rather than guessed** (metered = estimate + 276 exactly over 28 calls; 413's "Requested" = estimate + 761, so *not* input + output budget) → **cap 7,500 metered, 0 prompts over cap on Test A and val**, same prompt both arms. Pacer now token-aware; relative `k = max(2, ceil(0.10·n))` adopted (val recall@k_rel 94.7%, k = 4 at HC median 32, k = 13 at p90 123); length-only baseline made mandatory and the gap at the real width is **13.0 points**, wider than S1's 8.5. Spend **$0.3729** of $20; plan re-projects to **$5.77** from measured tokens. **No prompt frozen — that gate is Rehman's.**
- **2026-12-12** — Claude Code: advisor parts 1–5. DEC-061/062/063 recorded; budgets raised and per-provider pacing added; prompt-size survey done. **A1 re-run: invalid 20% → 7%, step-exact 63.3%, agent 70.0%.** Both provider limits now diagnosed from their own error text: **Groq 8,000 TPM** (18% of Test A unservable) and **Gemini free tier 20 requests/day** — the latter fires ADR-4's fallback trigger, so **BLOCKED on §7 Q-A** per DEC-058. Shift checks: **S1 length-only recall@3 88.5% vs 97.0%, a warning sign**; S2 r = 0.10; S3 fixed k=2 keeps 8.3% of a Hand-Crafted trace. No prompt frozen. Spend $0.1412 of $20.
- **2026-12-12** — Claude Code: **M2 Part 1 done — scorer v1, gate PASSED.** LGBMRanker on val: **recall@1 84.6%, recall@3 97.0%** vs B0 37.1% / 75.8%; margin **+21.2 pts** (needs +10); **chosen k = 2** (budget 2.4). 44 features, train-only PCA/scaler, 8-point grid (best 31 leaves / 0.05 / 30). Scores stored for all splits + Who&When. Encouraging detail: the top features are semantic and text-shape, not positional, so the ranker is not merely relearning B0's prior. Report states the in-domain caveat plainly. Next: M2 Part 2 prompt iteration (must fix the A1/A2 call failures first).
- **2026-12-11** — Claude Code: **M1 COMPLETE (Part D)**. Live smoke tests pass both providers after fixing 3 real defects (Gemini schema dialect, gpt-oss output budget, live tests bypassing the ledger). Pilot ran: **A1 63.3% step-exact on prompt-dev** vs B1 26.7%; A2 on 10 traces. **Full plan now projects $9.41 of $20** on measured tokens. Spent **$0.1189** of the $0.50 M1 allowance. Found two call-level failures to fix before 8 Jan (A1 20% / A2 50% invalid vs DEC-034's 5%). DEC-012 recommendation: keep Hydrogen. Next: M2 scorer v1.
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
