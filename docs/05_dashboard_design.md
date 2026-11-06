# 05 — Dashboard Design (Phase 5)

**Date:** 6 Nov 2026 · **Status:** Decided
**Build window:** May 2027 (Should-have S3/S4). **Tech:** Streamlit multipage app (DEC-016), Python only. Deployed on Streamlit Community Cloud.
**Rule:** the dashboard only **reads** stored results. Live LLM calls happen only on the Upload page, and only on the cheap path unless the user switches on escalation. It costs $0 when idle.

---

## 1. Personas

| Persona | Who | Goal | What they need to see in under 2 minutes |
|---|---|---|---|
| **P1 — Dana, agent developer** | A developer whose multi-agent app gave a wrong answer | "Which agent broke, at which step, and how do I fix it? What did that cost me?" | The failing step highlighted in a timeline, a short explanation, the suggested fix, and the $ cost of the diagnosis |
| **P2 — Examiner / supervisor** | Your GCUF supervisor, external examiner, or an MS admissions reader | "Does the research hold up? Is the cost saving real?" | Headline results, the cost–accuracy curve with a τ slider, the baseline table, and that the test data was never touched before final runs |

---

## 2. Screens

| # | Page | Purpose | Data shown | Actions |
|---|---|---|---|---|
| 1 | **Overview** | 30-second story | Project one-liner; headline T4 numbers (cost % of strong, Δ accuracy with CI); a small cost–accuracy chart; dataset counts | Links to Results and Run explorer |
| 2 | **Run explorer** (run list) | Browse stored diagnosed runs | Table: run_id, dataset, #steps, #agents, true step (if labelled), predicted step, ✓/✗, routed to cheap or strong, $ | Filter by dataset, correct/wrong, routed-to, failure family; click a row → Run detail |
| 3 | **Run detail** | The core debugging view | **Step timeline** (one card per step: index, agent, kind, short content); a **scorer heat bar** per step; **predicted failing step** (red) and **true step** (green outline, if labelled); the diagnosis panel (agent, step, family, confidence, explanation); routing decision (p̂, τ, cheap/strong); cost breakdown (tokens and $ per call) | Expand any step to its full text; toggle "show filtered view (what the LLM saw)"; open Fix & verify (if ResearchDesk run) |
| 4 | **Upload & diagnose** | Try it on a new trace | The format help; a parsed step preview; then the same panels as Run detail | Upload a JSON file (Who&When / WWP / our schema); pick a mode: **cheap only** (default) or **routed** (may call the strong model); run the diagnosis; download the diagnosis JSON |
| 5 | **Fix & verify** (June, ResearchDesk only) | Show RQ3 for one run | Fixer patch (target, text, rationale); a table of 3 fix re-runs vs 3 control re-runs (pass/fail); regression check result; cost | Pick a run; view each re-run's final answer |
| 6 | **Results & cost** | The examiner page | Tables T2–T5 (and T8 in June); **an interactive cost–accuracy curve with a τ slider**: moving τ shows that point's accuracy, cost and escalation rate, computed from stored answers; dataset selector | Change τ, dataset and router type; download CSVs of all tables |

There is no separate "Cost view" page. Cost is shown on pages 3, 4 and 6, which keeps the app to 6 pages.

---

## 3. Text wireframes

### Page 1 — Overview
```
┌──────────────────────────────────────────────────────────────────────┐
│ AgentDoctor   [Overview] [Runs] [Upload] [Fix&Verify] [Results]     │
├──────────────────────────────────────────────────────────────────────┤
│ When is a cheap model enough? Cost-aware failure attribution        │
│                                                                      │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌─────────────┐ │
│  │ Cost vs strong│ │ Δ step acc   │ │ Runs tested  │ │ Strong calls│ │
│  │   xx %        │ │ −x.x [CI]    │ │  304         │ │   xx %      │ │
│  └──────────────┘ └──────────────┘ └──────────────┘ └─────────────┘ │
│                                                                      │
│  [ small cost–accuracy chart: A1..A4 dots + AD curves ]              │
│                                                                      │
│  Datasets: Who&When 184 · Who&When Pro test 120 · ResearchDesk (Jun) │
│  [Explore runs →]   [See full results →]                             │
└──────────────────────────────────────────────────────────────────────┘
```

### Page 2 — Run explorer
```
┌──────────────────────────────────────────────────────────────────────┐
│ Filters: Dataset [Who&When ▾]  Result [All ▾]  Routed [All ▾]       │
│          Family [All ▾]   Search run_id [_______]                    │
├──────────────────────────────────────────────────────────────────────┤
│ run_id     │ steps │ agents │ true │ pred │ ✓ │ routed │  $      │
│ ww_ag_017  │  10   │   4    │  3   │  3   │ ✓ │ cheap  │ 0.0009  │
│ ww_hc_004  │  41   │   5    │ 12   │ 27   │ ✗ │ strong │ 0.0213  │
│ ...                                                                  │
│                                   [◀ prev]  page 1/10  [next ▶]      │
└──────────────────────────────────────────────────────────────────────┘
```

### Page 3 — Run detail
```
┌──────────────────────────────────────────────────────────────────────┐
│ Run ww_hc_004 · Who&When Hand-Crafted · 41 steps · 5 agents          │
│ Task: "How much did I save by purchasing a season pass ..."         │
├───────────────────────────────┬──────────────────────────────────────┤
│ STEP TIMELINE                 │ DIAGNOSIS                            │
│ [view: full ▾ | filtered]     │ Failing agent: WebSurfer             │
│                               │ Failing step:  27   (true: 12 ✗)     │
│  1 Orchestrator ▁ "Plan: ..." │ Family: perception · conf 0.41       │
│  2 WebSurfer    ▂ "Search..." │ "The price was read from an old ..." │
│ …                             │──────────────────────────────────────│
│ 12 WebSurfer  ▆ [green box]   │ ROUTING                              │
│ …                             │ p̂(cheap correct) = 0.22 < τ = 0.35   │
│ 27 Assistant  █ [RED]         │ → escalated to STRONG                │
│ …                             │──────────────────────────────────────│
│ 41 Orchestrator ▁ "Final..."  │ COST                                 │
│                               │ cheap  5,120 in / 610 out  $0.0006   │
│ ▁▂▆█ = scorer risk            │ strong 5,120 in / 1,390 out $0.0203  │
│ [expand step ▸]               │ total $0.0209  (strong-only $0.0338) │
└───────────────────────────────┴──────────────────────────────────────┘
```

### Page 4 — Upload & diagnose
```
┌──────────────────────────────────────────────────────────────────────┐
│ Upload a failed run (JSON).  Format: [Who&When] [WWP] [AgentDoctor]  │
│ [ Drag & drop file here ]            [View schema ▸]                 │
├──────────────────────────────────────────────────────────────────────┤
│ Parsed: 14 steps · 3 agents · ✓ valid                               │
│ Mode:  (•) Cheap only — ~$0.001   ( ) Routed — may use strong model  │
│ [ Diagnose ]                                                         │
├──────────────────────────────────────────────────────────────────────┤
│ (after run) same Timeline | Diagnosis | Routing | Cost panels as p3  │
│ [Download diagnosis.json]                                           │
└──────────────────────────────────────────────────────────────────────┘
```

### Page 5 — Fix & verify (June)
```
┌──────────────────────────────────────────────────────────────────────┐
│ ResearchDesk run rd_F2_031 · injected fault hidden from Fixer        │
├──────────────────────────────────────────────────────────────────────┤
│ Diagnosis: Researcher · step 6 · coordination                        │
│ Fix (agent_prompt → Researcher):                                     │
│   "When handing off, quote the exact evidence sentence..."           │
├──────────────────────────────────────────────────────────────────────┤
│            run 1   run 2   run 3   pass                             │
│ With fix     ✓       ✓       ✗     2/3                              │
│ Re-run only  ✗       ✗       ✓     1/3                              │
│ Regression on clean tasks: 0/2 broken                               │
│ Verdict: FIX HELPED (≥2/3 and beats control)                        │
└──────────────────────────────────────────────────────────────────────┘
```

### Page 6 — Results & cost
```
┌──────────────────────────────────────────────────────────────────────┐
│ Dataset [Pooled ▾]   Router [Cascade ▾]   View [filtered arms ▾]     │
├──────────────────────────────────────────────────────────────────────┤
│  step acc                                                            │
│   ▲            ● A4 (strong)                                         │
│   │      ●────●───● AD curve                                         │
│   │   ● A3      ◆ frozen τ                                           │
│   │ ● B1                                                             │
│   └──────────────────────────────────────────► $ / run (log)         │
│  τ  [──────●───────]  0.35 → acc 41.2% · $0.009 · 38% escalated      │
├──────────────────────────────────────────────────────────────────────┤
│ [T2 Scorer] [T3 Main] [T4 Headline] [T5 Ablations] [T8 RQ3]  (tabs)  │
│  ... table ...                                    [Download CSV]     │
└──────────────────────────────────────────────────────────────────────┘
```

All numbers in these wireframes are **placeholders** that show the layout, not results.

---

## 4. User flows

**Flow A — Dana debugs her own run (upload to diagnosis):**
1. Open **Upload** and drop the JSON file. The parser validates it and shows the step count; on an error it shows which field is wrong.
2. Keep the "Cheap only" mode and click **Diagnose**. The scorer runs in under 1 s, then the cheap Diagnoser (~5–15 s).
3. Read the timeline (red = predicted failing step), the explanation, the confidence and the cost.
4. If confidence is low, the page suggests "Routed" mode. Dana switches it on and re-runs; the strong model is called only if p̂ < τ.
5. Download the diagnosis JSON.

**Flow B — From diagnosis to a verified fix (ResearchDesk demo, June):**
1. **Runs** → filter dataset = ResearchDesk → click a run.
2. **Run detail** shows the diagnosis → click **Fix & verify**.
3. The page shows the patch and the stored 3 fix runs vs 3 control runs, plus the regression check → verdict.
4. (Live re-runs are disabled on the hosted demo to protect the budget. They are run from the CLI.)

**Flow C — The examiner checks the claim:**
1. **Overview** → headline numbers → **Results**.
2. Move the τ slider and watch cost and accuracy change. The frozen τ is marked.
3. Open **T3/T4** and check CIs and p-values → download the CSVs.
4. Click any run in **Runs** to inspect an individual success or failure.

---

## 5. Design rules
- Colours: red = predicted step, green outline = true step, grey = omitted in the filtered view. Never rely on colour alone; always add a text label (✓/✗, "pred", "true").
- Every $ figure is labelled "list-price cost" with a tooltip: "computed from token counts × public price; free-tier calls cost us $0".
- The hosted app has **no API keys for the strong model** by default. Routed mode is enabled only when the deployer sets `ALLOW_STRONG=1` in Streamlit secrets (DEC-035).
