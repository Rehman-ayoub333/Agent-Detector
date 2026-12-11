# AgentDoctor — PROGRESS (read this first)

> **RULE FOR EVERY NEW CHAT AND EVERY CLAUDE CODE SESSION**
> 1. Read this file **first**, before doing anything else.
> 2. Then read only the docs that the "Next step" section points to.
> 3. At the end of the session, or after each finished task, **update this file**:
>    - update "Current status" and "Next step";
>    - add one line to the session log;
>    - list any new decisions (and add them to `docs/decisions.md`).
> 4. Commit the update: `docs: update progress`. Use real timestamps; never squash or rebase.

**Last updated:** 11 Dec 2026 (re-dating chat) · by: planning chat (Cowork)

---

## 1. Project in 5 lines
- **Title:** AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems
- **Problem:** finding which agent, and at which step, caused a failed multi-agent LLM run. Strong LLMs do this only moderately well, and at high cost.
- **Approach:** a cheap ML step scorer (LightGBM, no LLM) feeds a router, which decides per run whether to trust a cheap LLM (Groq `openai/gpt-oss-20b`) or escalate to a strong LLM (was `gemini-2.5-pro`, now retired; **proposed `gemini-4-hydrogen`, DEC-046, needs Rehman's OK**). Results are reported as a cost–accuracy curve.
- **RQs:** RQ1 = scorer recall@k · RQ2 (main) = routing cost–accuracy trade-off · RQ3 (June only) = do fixes beat plain re-runs.
- **Data:**
  - Who&When (184 runs) = test only.
  - Who&When Pro text = train / val / test sample.
  - ResearchDesk (own HotpotQA app) = June only.
- **Hard limits:** $20 total paid API (enforced in code) · no Docker · no GPU · 8 GB RAM · Windows · Python only + Streamlit.

## 2. Where everything is
- Repo: `F:\PIAIC_6_PROJECTS\Agent_Detector` (git initialised; planning history restored from `_git_sync/agentdoctor.bundle`).
- Also saved in the claude.ai project "Agent Detector": `agentdoctor/PROGRESS.md`, `agentdoctor/08_spec_freeze.md`, `agentdoctor/decisions.md`, `agentdoctor/09_claude_code_milestone1.md`.
- ⚠️ Your PC's local repo was at an old commit on branch `master`. To get today's commits run, in the repo folder:
  `git fetch _git_sync/agentdoctor.bundle main` then `git reset --hard FETCH_HEAD` (then Claude Code renames `master` → `main`, DEC-048).

| Doc | What it is |
|---|---|
| `docs/08_spec_freeze.md` | **Master summary**: frozen scope, stack + versions, gates, ready-to-code checklist |
| `docs/decisions.md` | All decisions (DEC-001…048, ADR-1…8). Newer entries override older docs. Changing one needs Rehman's OK |
| `docs/03_data_spec.md` | Data, splits, leakage rules, statistics (**§8 overrides earlier sections**) |
| `docs/04_system_spec.md` | Scorer, router, Diagnoser/Fixer schemas, taxonomy, evaluation tables |
| `docs/05_dashboard_design.md` | Streamlit pages + wireframes (May) |
| `docs/06_technical_spec.md` | Stack, architecture, DB schema, CLI, repo layout, NFRs |
| `docs/07_plan_risks.md` | Week-by-week plan, risks, definition of done (**re-dated 11 Dec**) |
| `docs/09_claude_code_milestone1.md` | **Claude Code prompt for Milestone 1, v2 (11 Dec)** — paste it into Claude Code |
| `docs/00_proposal_v2.md` + `AgentDoctor_FYP_Proposal_v2.pdf` | Revised proposal for the supervisor |
| `docs/01`, `02`, `02a` | Background: understanding, validation, novelty/overlap check |

> Dates, model names and prices inside `03`, `04`, `06` are from 6 Nov. Where they differ, `decisions.md` (DEC-045…048) wins.

## 3. Current status (11 Dec 2026, end of re-dating chat)
- ✅ **Planning: done and frozen** (6 Nov 2026).
- ✅ **Plan re-dated from 11 Dec** (DEC-045): `07`, `08` §5, `09` and `decisions.md` updated. 26 Mar paper gate kept. **No buffer left before 26 Mar.**
- ✅ Proposal v2 PDF made.
- ⚠️ **New problem found:** `gemini-2.5-pro` (our strong model) and `gemini-2.5-flash` (its fallback) were deprecated on 2 Nov 2026 and are blocked for new users. **DEC-046 proposes `gemini-4-hydrogen` (free tier, $1.50/$7.50) with `gemini-3.5-flash-lite` as fallback. Needs Rehman's OK before M1 Task 7.**
- ⚠️ Groq raised `gpt-oss-20b` to $0.17 / $0.36 per 1M tokens on 1 Dec (DEC-047). Cheap-arm cost roughly doubles; the M1 cost pilot re-checks the $20 plan.
- ❓ **Supervisor approval of v2:** unknown. Rehman to confirm.
- ❌ **Coding: not started.**
- ❌ Groq and Gemini API keys: not yet created.

## 4. Next step (do these in order)
1. **Rehman:** answer the open questions in §7 (most important: approve DEC-046 or pick another strong model). If approved, change DEC-046's status in `decisions.md` from "PROPOSED" to "approved (date)".
2. **Rehman:** create a Groq key (console.groq.com) and a Gemini key (aistudio.google.com); put them in `.env` only.
3. **Rehman:** run `git fetch _git_sync/agentdoctor.bundle main` and `git reset --hard FETCH_HEAD` in the repo folder.
4. **Open Claude Code in the repo and paste the prompt from `docs/09_claude_code_milestone1.md`.** It starts with M1 Task 1. Tasks 1–6 need no API key.
5. Claude Code updates this file after every task.

## 5. Milestones (re-dated 11 Dec, DEC-045)
| Milestone | Dates | Status |
|---|---|---|
| M1 Data foundation + first baseline | 11–24 Dec 2026 | ⏳ not started |
| Slack | 25–27 Dec | — |
| M2 Scorer v1 + frozen all-at-once baselines (🔒 prompt freeze 8 Jan) | 28 Dec–17 Jan | — |
| Early-results note (optional, thin) | by 5 Jan | — |
| M3 Router (🔒 novelty re-check 1 Feb; 🔒 freeze 7 Feb) | 18 Jan–7 Feb | — |
| M4 Final runs (8–21 Feb) + results (🔒 frozen 28 Feb) | 8–28 Feb | — |
| M5 Paper draft (🔒 26 Mar 2027, fixed) | 1–26 Mar | — |
| M6 RQ3 / ResearchDesk | 5 Apr–2 May | — |
| M7 Dashboard | 3–30 May | — |
| M8 Final submission | 31 May–27 Jun | — |

## 6. Budget ledger summary
- Paid API spend so far: **$0.00** of $20 (no API calls yet).
- (After coding starts, copy the totals from `agentdoctor budget` here.)

## 7. Open questions for Rehman (each with the recommended answer)
1. **Approve DEC-046 (strong model = `gemini-4-hydrogen`, fallback = `gemini-3.5-flash-lite`)?** Recommended: **yes.** It is the only strong Gemini model with a free tier; 2.5 Pro is not usable for new keys.
2. **Has the supervisor approved proposal v2?** If not sent: send it this week (M1, by 24 Dec). Note for the proposal: the strong model name changes if DEC-046 is approved.
3. **Do you still need the 5 Jan early-results note** (Stipendium Hungaricum)? Recommended: **skip it** unless an application really needs it; it now holds only baselines and dev numbers.
4. **Semester 7 exam dates and the GCUF final submission/defence date?** Needed to check M2–M4 for clashes. Recommended: send them before 24 Dec.
5. **Realistic weekly hours for Dec–Feb?** The plan assumes 15–20. If it is under 15, cut Test C and dashboard pages 4–5 now (R8 cut order), not in March.
6. **Free disk space on your PC:** the local Linux shell needs up to 17 GB free. Recommended: free space so the next planning chat can commit directly (optional; the bundle route works).

## 8. Session log (newest first, one line each)
- **2026-12-11** — Planning chat: re-dated the plan (DEC-045); found `gemini-2.5-pro` retired (DEC-046 proposed) and new Groq price (DEC-047); branch rule (DEC-048); wrote M1 prompt v2. Next: Rehman answers §7, then runs M1 in Claude Code.
- **2026-12-11** — Planning chat: created this PROGRESS file and the new-chat handoff. Next: re-date the plan, then the M1 Claude Code prompt.
- **2026-11-06** — Planning chat: Phases 1–7 done; decisions log; spec freeze; M1 prompt; proposal v2 + PDF. Planning frozen.
