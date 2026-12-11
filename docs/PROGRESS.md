# AgentDoctor — PROGRESS (read this first)

> **RULE FOR EVERY NEW CHAT AND EVERY CLAUDE CODE SESSION**
> 1. Read this file **first**, before doing anything else.
> 2. Then read only the docs that the "Next step" section points to.
> 3. At the end of the session, or after each finished task, **update this file**:
>    - update "Current status" and "Next step";
>    - add one line to the session log;
>    - list any new decisions (and add them to `docs/decisions.md`).
> 4. Commit the update: `docs: update progress`. Use real timestamps; never squash or rebase.

**Last updated:** 11 Dec 2026 · by: planning chat (Cowork)

---

## 1. Project in 5 lines
- **Title:** AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems
- **Problem:** finding which agent, and at which step, caused a failed multi-agent LLM run. Strong LLMs do this only moderately well, and at high cost.
- **Approach:** a cheap ML step scorer (LightGBM, no LLM) feeds a router, which decides per run whether to trust a cheap LLM (Groq `openai/gpt-oss-20b`) or escalate to a strong LLM (`gemini-2.5-pro`). Results are reported as a cost–accuracy curve.
- **RQs:** RQ1 = scorer recall@k · RQ2 (main) = routing cost–accuracy trade-off · RQ3 (June only) = do fixes beat plain re-runs.
- **Data:**
  - Who&When (184 runs) = test only.
  - Who&When Pro text = train / val / test sample.
  - ResearchDesk (own HotpotQA app) = June only.
- **Hard limits:** $20 total paid API (enforced in code) · no Docker · no GPU · 8 GB RAM · Windows · Python only + Streamlit.

## 2. Where everything is
- Repo: `F:\PIAIC_6_PROJECTS\Agent_Detector` (git initialised; planning history restored from `_git_sync/agentdoctor.bundle`).
- Also saved in the claude.ai project "Agent Detector": `agentdoctor/PROGRESS.md`, `agentdoctor/08_spec_freeze.md`, `agentdoctor/decisions.md`.

| Doc | What it is |
|---|---|
| `docs/08_spec_freeze.md` | **Master summary**: frozen scope, stack + versions, gates, ready-to-code checklist |
| `docs/decisions.md` | All locked decisions (DEC-001…044, ADR-1…8). Changing one needs Rehman's OK |
| `docs/03_data_spec.md` | Data, splits, leakage rules, statistics (**§8 overrides earlier sections**) |
| `docs/04_system_spec.md` | Scorer, router, Diagnoser/Fixer schemas, taxonomy, evaluation tables |
| `docs/05_dashboard_design.md` | Streamlit pages + wireframes (May) |
| `docs/06_technical_spec.md` | Stack, architecture, DB schema, CLI, repo layout, NFRs |
| `docs/07_plan_risks.md` | Week-by-week plan, risks, definition of done (**dates are stale; see §4**) |
| `docs/09_claude_code_milestone1.md` | Claude Code prompt for Milestone 1 (dates stale; tasks valid) |
| `docs/00_proposal_v2.md` + `AgentDoctor_FYP_Proposal_v2.pdf` | Revised proposal for the supervisor |
| `docs/01`, `02`, `02a` | Background: understanding, validation, novelty/overlap check |

## 3. Current status (11 Dec 2026)
- ✅ **Planning: 100% done and frozen** (6 Nov 2026). All phases 1–7, decisions log, spec freeze and Milestone-1 prompt are written.
- ✅ Proposal v2 PDF made.
- ❓ **Supervisor approval of v2:** unknown. Rehman to confirm.
- ❌ **Coding: not started.** Milestone 1 was planned for 9–22 Nov, so we are **about 3 weeks behind**.
- ❌ Groq and Gemini API keys: not yet created or confirmed.
- ❌ Gemini 2.5 Pro free-tier quota: not checked (Milestone 1, Task 8).

## 4. Next step (do these in order)
1. **Re-date the plan from 11 Dec 2026.** Update `07_plan_risks.md`, `08_spec_freeze.md` §5, `09_claude_code_milestone1.md` and `decisions.md`.
   - Keep the **26 Mar 2027 paper gate fixed**.
   - Proposed shift: M1 = 11–24 Dec; all-at-once prompt freeze ≈ 8 Jan; router freeze ≈ 7 Feb; final runs 8–21 Feb; results frozen ≈ 28 Feb; the April buffer week is removed.
   - The 5 Jan note becomes optional and thin: baselines + first cheap numbers only.
2. **Give Rehman the updated Milestone-1 prompt for Claude Code.** Base it on `docs/09`, with new dates and the PROGRESS rule added.
3. Rehman runs Milestone 1 in Claude Code (Tasks 1–9). Claude Code updates this file after each task.

## 5. Milestones (current target dates — update when re-dated)
| Milestone | Status |
|---|---|
| M1 Data foundation + first baseline | ⏳ not started |
| M2 Scorer v1 + frozen all-at-once baselines | — |
| Early-results note (5 Jan, optional) | — |
| M3 Router + freeze | — |
| M4 Final runs + results | — |
| M5 Paper draft (🔒 26 Mar 2027) | — |
| M6 RQ3 / ResearchDesk (from 1 Apr) | — |
| M7 Dashboard (May) | — |
| M8 Final submission (June) | — |

## 6. Budget ledger summary
- Paid API spend so far: **$0.00** of $20.
- (After coding starts, copy the totals from `agentdoctor budget` here.)

## 7. Open questions for Rehman
- Has the supervisor approved proposal v2? If not, when will it be sent?
- Semester exam dates and the GCUF final submission/defence date (to place buffer weeks).
- Realistic weekly hours for Dec–Feb (the plan assumes 15–20).

## 8. Session log (newest first, one line each)
- **2026-12-11** — Planning chat: created this PROGRESS file and the new-chat handoff. Next: re-date the plan, then the M1 Claude Code prompt.
- **2026-11-06** — Planning chat: Phases 1–7 done; decisions log; spec freeze; M1 prompt; proposal v2 + PDF. Planning frozen.
