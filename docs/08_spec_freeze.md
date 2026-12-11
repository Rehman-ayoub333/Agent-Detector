# 08 — Spec Freeze

**Frozen on:** 6 Nov 2026 · **Re-dated:** 11 Dec 2026 (DEC-045; dates only) · **Owner:** Rehman Ayoub · **Change rule:** any change needs a new entry in [`decisions.md`](decisions.md) that cites the decision it replaces, and Rehman's OK.

---

## 1. One-page project summary

**Title:** AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems
*(If the Week-1 count finds fewer than 300 multi-agent WWP text traces, "Multi-Agent Systems" becomes "Agent Systems", per DEC-021.)*

**Problem:** when a multi-agent LLM run fails, finding *which agent* made the decisive mistake and *at which step* is hard. The best methods find the exact step only about 22–55% of the time, depending on the subset, and they keep adding expensive LLM calls. Nobody has studied **when a cheap model is good enough and when to pay for a strong one**.

**Approach:**
- A cheap ML step scorer (LightGBM ranker, no LLM) ranks the steps.
- A cheap LLM (Groq `gpt-oss-20b`) and a strong LLM (`gemini-4-hydrogen`, DEC-046; replaces the retired `gemini-2.5-pro`) each diagnose the run, from either the full log or a filtered view.
- A router (pre-router or cascade) decides per run when to escalate to the strong model.
- Every option is placed on a **cost–accuracy curve**, with cost computed from tokens × list price.

**Research questions:**
- **RQ1:** How well can a cheap step scorer (no LLM calls) narrow down the failing step (recall@k vs position and rule baselines)?
- **RQ2 (main):** Using scorer confidence and the cheap LLM's answer to decide when to escalate, what cost–accuracy trade-off is reachable vs cheap-only, strong-only and fixed top-k filtering (DuoTrace-style)?
- **RQ3 (June report only):** On a re-runnable app, do attribution-guided fixes repair failures more often than plain re-runs?

**Data:**
- Who&When: 184 runs, **test only**.
- Who&When Pro (text): train / val / router-fit / prompt-dev / test sample of 120, split by group, GAIA overlap removed.
- ResearchDesk (HotpotQA, 3 agents): **June only**, for RQ3.

**In scope:** failure attribution on text multi-agent logs; scorer; two routers; baselines B0–B4; statistics; Streamlit dashboard; RQ3 on our own app; a 4–6 page paper (March) and the FYP report (June).

**Out of scope:** new large benchmark; LLM fine-tuning; step-by-step LLM baseline runs; LangGraph / MLflow / Langfuse / Supabase / Next.js / FastAPI (FastAPI is Could only); image and video traces; TRAIL, Aegis, AgentErrorBench, SymFail; production monitoring; user accounts; commercial use.

**Budget:** **$20 paid API, hard cap enforced in code.** The strong model runs on the free tier where possible. No GPU needed.

**Success:** a router operating point, chosen on validation, that keeps **≥ 90% of strong-model step accuracy at ≤ 50% of its cost**. It counts as non-inferior only if the lower 95% CI bound of Δ is above −5 points (pooled). Otherwise the curve is reported honestly.

---

## 2. Locked decisions

All decisions (DEC-001…050) and 8 ADRs are in **[`decisions.md`](decisions.md)**. The ones that matter most day to day:

| ID | Short form |
|---|---|
| DEC-001 | Routing is the main RQ |
| DEC-002 | Who&When test-only; WWP train/val/test |
| DEC-003 | ResearchDesk/RQ3 ≥ 1 Apr |
| DEC-004 | $20 hard cap |
| DEC-012 | Strong-model rule (closes in M1 Task 8); models set by DEC-046 |
| DEC-016 | Python + Streamlit only |
| DEC-021 | Multi-agent rule (closes W1) |
| DEC-022/023 | Group splits, GAIA-overlap removal |
| DEC-024 | Prompt freezes (8 Jan / 7 Feb, per DEC-045) |
| DEC-025 | Statistics protocol |
| DEC-037 | Final runs 8–21 Feb (per DEC-045) |
| DEC-040 | Git rules |
| DEC-045 | Plan re-dated from 11 Dec 2026; 26 Mar gate fixed |
| DEC-046 | ✅ Approved 11 Dec: strong `gemini-4-hydrogen`, fallback `gemini-3.5-flash-lite` |
| DEC-047 | Groq `gpt-oss-20b` price update (1 Dec 2026) |
| DEC-049 | ⚡ Fast-track: dates below are deadlines; earlier targets in `07` |
| DEC-050 | Claude Code is the only repo writer; advisor loop with HANDOFF blocks |

Supporting specs:
- [`00_proposal_v2.md`](00_proposal_v2.md)
- [`03_data_spec.md`](03_data_spec.md) (v1.1)
- [`04_system_spec.md`](04_system_spec.md)
- [`05_dashboard_design.md`](05_dashboard_design.md)
- [`06_technical_spec.md`](06_technical_spec.md)
- [`07_plan_risks.md`](07_plan_risks.md)

---

## 3. Final tech stack (exact target versions, checked on PyPI 6 Nov 2026)

| Component | Version |
|---|---|
| Python | 3.12 (latest 3.12 patch at setup) |
| uv | 0.7.13 — corrected 11 Dec (typo; the earlier "0.13.7" does not exist). This is the version installed and used to resolve `uv.lock` |
| groq (SDK) | 1.7.0 · model `openai/gpt-oss-20b` |
| google-genai (SDK) | 3.0.0 (or newest compatible if the strong model needs it) · model `gemini-2.5-pro` (fallback `gemini-2.5-flash`) — ⚠️ **both retired for new users → now `gemini-4-hydrogen` (fallback `gemini-3.5-flash-lite`), DEC-046** |
| model2vec | 0.10.0 · model `minishlab/potion-base-8M` |
| scikit-learn | 1.9.1 |
| lightgbm | 4.7.0 |
| numpy / scipy / statsmodels | 2.5.4 / 1.18.1 / 0.15.0 |
| pandas / pyarrow | 3.1.1 / 26.0.1 |
| huggingface-hub | 2.4.0 |
| pydantic | 2.14.3 |
| python-dotenv | 1.2.4 |
| PyYAML | latest at lock |
| tiktoken (local token estimates) | 0.14.0 |
| streamlit / plotly (May) | 1.67.0 / 7.1.0 |
| rank-bm25 (April) | 0.2.2 |
| pytest / pytest-cov / ruff | 9.2.0 / 7.1.0 / 0.17.4 |
| Database | SQLite (Python stdlib) |
| Hosting | Streamlit Community Cloud (May) |

Prices used for cost reporting (USD per 1M tokens, input / output). **Re-checked 11 Dec 2026:**
- gpt-oss-20b (Groq): **$0.17 / $0.36** from 1 Dec 2026 (was $0.075 / $0.30; DEC-047). Groq's Batch API is 50% off.
- gemini-2.5-pro: was $1.25 / $10. ⚠️ **Deprecated 2 Nov 2026; blocked for new users; calls from existing users are routed to `gemini-3.8-flash` since 1 Dec 2026.** Not usable for this project.
- gemini-2.5-flash: was $0.30 / $2.50. ⚠️ Same status; routed to `gemini-3.5-flash-lite`.
- Replacements (DEC-046, **approved 11 Dec 2026**):
  - strong = `gemini-4-hydrogen`: **$1.50 / $7.50**, free tier available (rate limits only visible in AI Studio);
  - fallback = `gemini-3.5-flash-lite`: **$0.30 / $2.50**, free tier available (same list price as the old 2.5 Flash fallback).
- For reference only: `gemini-3.8-flash` is $0.75 / $3.75 until 31 Dec 2026, then $1.50 / $7.50.

Sources: [Groq models](https://console.groq.com/docs/models), [Gemini pricing](https://aistudio.google.com/docs/pricing), [Gemini deprecations](https://ai.google.dev/gemini-api/docs/deprecations). Prices are re-checked in M1 Task 7 and at the **7 Feb** freeze and stored in `configs/pricing.yaml` with the date.

---

## 4. Repo structure

As specified in [`06_technical_spec.md` §6](06_technical_spec.md). Summary:

```text
Agent_Detector/
├─ pyproject.toml  uv.lock  .python-version  .env.example  .gitignore  README.md
├─ docs/           # planning set (this folder)
├─ configs/        # data, scorer, arms, router, pricing, frozen
├─ prompts/        # versioned, hashed prompt files
├─ src/agentdoctor/{data,llm,baselines,scorer,diagnose,router,eval,researchdesk}/
├─ app/            # Streamlit (May)
├─ tests/          # pytest + fixtures
├─ data/           # raw/ (ignored), splits/ (committed), agentdoctor.db (ignored)
├─ models/  results/  reports/
```

---

## 5. Milestone plan and gates (re-dated 11 Dec 2026, DEC-045)

⚡ **Fast-track (DEC-049):** the dates below are deadlines. Earlier working targets are in `07_plan_risks.md` (top). The 5 Jan note is skipped.

| Milestone | Dates | Outcome | Gate |
|---|---|---|---|
| **M1** Data foundation + first baseline | 11–24 Dec 2026 | Env, data, week-1 checks, splits, LLM client + ledger, B0/B0r/B1, A1 on prompt-dev | Proposal v2 submitted (if not yet); DEC-046 decided before Task 7 |
| Slack | 25–27 Dec | Catch-up only | — |
| **M2** Scorer v1 + frozen all-at-once baselines | 28 Dec 2026–17 Jan 2027 | Scorer val results; A1/A2 on Tests A+B | 🔒 **All-at-once prompt freeze 8 Jan** |
| **M3** Router | 18 Jan–7 Feb | A3/A4 on router-fit; pre-router + cascade; frozen τ | 🔒 **Novelty re-check 1 Feb**; 🔒 **Freeze 7 Feb** |
| **M4** Final runs + results | 8–28 Feb | A3/A4 on Tests A+B (by 21 Feb); stats; T1–T6 | 🔒 **Results frozen 28 Feb** |
| **M5** Paper draft | 1–26 Mar | 4–6 page draft (RQ1 + RQ2) | 🔒 **Paper draft 26 Mar 2027** (fixed) |
| — | 27 Mar–4 Apr | Spill-over, MAECI application, arXiv decision (**no buffer left**) | — |
| **M6** RQ3 (ResearchDesk) | 5 Apr–2 May | App, injections, audit, Fixer, T8 | — |
| **M7** Dashboard + hardening | 3–30 May | 6-page Streamlit app deployed; coverage ≥ 70% | — |
| **M8** Final | 31 May–27 Jun | Report, video, `v1.0` release, defence | 🔒 **June final submission** (GCUF date TBC) |

The week-by-week version is in [`07_plan_risks.md`](07_plan_risks.md).

---

## 6. "Ready to code" checklist

| # | Item | Status |
|---|---|---|
| 1 | Problem, aim, RQ1–RQ3 written and consistent across docs | ✅ |
| 2 | Novelty checked (02, 02a); re-check date set (1 Feb) | ✅ |
| 3 | Datasets chosen; access confirmed (Who&When MIT, public HF; WWP public HF, card says CC BY 4.0) | ✅ |
| 4 | Data roles, split rules, leakage rules, GAIA-overlap rule fixed | ✅ |
| 5 | Multi-agent decision rule fixed before counting (DEC-021) | ✅ |
| 6 | Statistics protocol and detectable effect sizes fixed | ✅ |
| 7 | MoSCoW scope fixed; Won'ts listed | ✅ |
| 8 | Scorer features, model, metrics, "good enough" bar and fallback fixed | ✅ |
| 9 | Router signals, decision rule, τ rule, reference routers fixed | ✅ |
| 10 | Diagnoser/Fixer JSON schemas and failure handling fixed | ✅ |
| 11 | Failure taxonomy fixed (6 families + mapping) | ✅ |
| 12 | Results tables T1–T8 and figures defined | ✅ |
| 13 | Dashboard pages, wireframes and flows defined | ✅ |
| 14 | Tech stack with exact target versions; no Docker; no GPU | ✅ |
| 15 | Architecture, DB schema, CLI + service interfaces, repo layout fixed | ✅ |
| 16 | NFRs: $20 guard, per-experiment caps, latency targets, logging, tests, secrets | ✅ |
| 17 | Week-by-week plan with gates; risks with fallbacks; DoD checklists | ✅ |
| 18 | Git rules fixed (DEC-040); planning history available as a bundle | ✅ |
| 19 | Milestone-1 Claude Code prompt written (09) | ✅ |
| 20 | **Groq and Gemini API keys created and placed in a local `.env`** | ❌ **Needs you.** Create a Groq key (console.groq.com) and a Gemini key (aistudio.google.com) before M1 Task 7. Without them, Tasks 1–6 still run, since they need no API |
| 21 | **Strong-model free-tier quota confirmed** | ❌ Strong model is now `gemini-4-hydrogen` (DEC-046, approved). Its free quota is checked in M1 Task 8 (AI Studio) |
| 22 | **Supervisor approval of proposal v2** | ✅ Supervisor said start building (11 Dec). He also wants a methodology + technical document (being written by the advisor chat). M1 doesn't depend on it, because the data foundation is the same for any reasonable scope change |

**Verdict (11 Dec):** still ready to code. Tasks 1–6 need no API and can start today. Items 20–22 are external actions. The new item is DEC-046: it must be decided before M1 Task 7, because the LLM client's strong model and prices depend on it.
