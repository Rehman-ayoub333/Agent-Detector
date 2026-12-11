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

**Last updated:** 11 Dec 2026 (fast-track decision) · by: planning chat (advisor)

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
- Repo: `F:\PIAIC_6_PROJECTS\Agent_Detector` (git initialised; planning history restored from `_git_sync/agentdoctor.bundle`).
- Also saved in the claude.ai project "Agent Detector": `agentdoctor/PROGRESS.md`, `agentdoctor/08_spec_freeze.md`, `agentdoctor/decisions.md`, `agentdoctor/09_claude_code_milestone1.md`.
- Your PC's repo is restored from the bundle once more by Claude Code at M1 start; after that the bundle is retired (DEC-050).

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

## 3. Current status (11 Dec 2026, 11:30)
- ✅ Planning done and frozen (6 Nov); re-dated (DEC-045); **⚡ fast-track mode on (DEC-049)** — DEC-045 dates are deadlines, earlier targets in `07`.
- ✅ **DEC-046 approved:** strong = `gemini-4-hydrogen`, fallback = `gemini-3.5-flash-lite`.
- ✅ **Supervisor said start building.** He also wants a **methodology + technical document** → being written by the advisor chat (Docs artifact, exportable to Word/PDF).
- ✅ 5 Jan note: skipped. Semester ends mid/late Jan; Rehman full time.
- ⚠️ Groq price up (DEC-047); the M1 cost pilot re-checks the $20 plan.
- ⏳ **Coding: Claude Code has read the docs; waiting for "go"** (git repair + Task 1).
- ❌ Groq and Gemini API keys: not yet created (needed for Task 7, target 15 Dec).

## 4. Next step (do these in order)
1. Rehman: send Claude Code the "go" message from the advisor chat.
2. Claude Code: git repair (re-fetch the updated bundle, reset, rename to `main`), then Tasks 1–6 without stopping (target Mon 14 Dec).
3. Rehman: create the Groq + Gemini keys **today**, put them in `.env` only.
4. Claude Code: Tasks 7–9 (target Wed 16 Dec), then HANDOFF → advisor.

## 5. Milestones (re-dated 11 Dec, DEC-045)
| Milestone | Dates | Status |
|---|---|---|
| M1 Data foundation + first baseline | 11–24 Dec 2026 (⚡ target 16 Dec) | ⏳ starting |
| Slack | 25–27 Dec | — |
| M2 Scorer v1 + frozen all-at-once baselines (🔒 prompt freeze 8 Jan; ⚡ target 28 Dec) | 28 Dec–17 Jan (⚡ target 17 Dec–3 Jan) | — |
| M3 Router (🔒 freeze 7 Feb; ⚡ target 17 Jan) | 18 Jan–7 Feb (⚡ target 4–17 Jan) | — |
| M4 Final runs + results (🔒 novelty re-check 1 Feb; 🔒 frozen 28 Feb; ⚡ target 7 Feb) | 8–28 Feb (⚡ target 18 Jan–7 Feb) | — |
| M5 Paper draft (🔒 26 Mar 2027, fixed; ⚡ v1 to supervisor 28 Feb) | 1–26 Mar (⚡ from 8 Feb) | — |
| M6 RQ3 / ResearchDesk | 5 Apr–2 May | — |
| M7 Dashboard | 3–30 May | — |
| M8 Final submission | 31 May–27 Jun | — |

## 6. Budget ledger summary
- Paid API spend so far: **$0.00** of $20 (no API calls yet).
- (After coding starts, copy the totals from `agentdoctor budget` here.)

## 7. Open questions for Rehman
1. Exact semester exam dates (mid/late Jan) — to move that week's targets.
2. Supervisor's preferred format for the methodology document (Word or PDF) and any GCUF template.
3. Free disk space on your PC (optional; the bundle route is retired anyway).

**Answered 11 Dec:** DEC-046 approved · supervisor said start building + wants a methodology document · 5 Jan note skipped · semester ends mid/late Jan · full time (planned at ~10–12 focused h/day).

## 8. Session log (newest first, one line each)
- **2026-12-11** — Advisor: DEC-046 approved; fast-track mode (DEC-049); one writer + HANDOFF loop (DEC-050); M1 prompt v3. Next: Claude Code git repair + Tasks 1–6.
- **2026-12-11** — Planning chat: re-dated the plan (DEC-045); found `gemini-2.5-pro` retired (DEC-046 proposed) and new Groq price (DEC-047); branch rule (DEC-048); wrote M1 prompt v2. Next: Rehman answers §7, then runs M1 in Claude Code.
- **2026-12-11** — Planning chat: created this PROGRESS file and the new-chat handoff. Next: re-date the plan, then the M1 Claude Code prompt.
- **2026-11-06** — Planning chat: Phases 1–7 done; decisions log; spec freeze; M1 prompt; proposal v2 + PDF. Planning frozen.
