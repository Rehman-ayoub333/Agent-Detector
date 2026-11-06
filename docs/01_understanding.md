# 01 — Understanding the Proposal (Phase 1)

**Project:** AgentDoctor: Cost-Aware Failure Diagnosis for LLM Multi-Agent Systems
**Student:** Rehman Ayoub · BS CS, GCUF · Supervisor: _TBD_
**Date:** 6 Nov 2026
**Status:** Phase 1 draft, waiting for approval

> No web research was done in this phase. Any fact marked **[verify]** is something I believe but will check with sources in Phase 2 or 3. Nothing here is a final number.

---

## 1. The project in my own words

### The problem
When a team of AI agents (for example a "planner", a "web searcher" and a "writer") gives a wrong final answer, nobody knows *which* agent made the first mistake, or *at which step*. The run log can have 20–100 steps. The agent that gave the wrong answer is often just repeating an earlier agent's mistake. Today a developer finds the root cause by reading the whole log by hand.

Asking a strong LLM to read the log and find the mistake works badly. The Who&When paper (ICML 2025) found that even strong models find the right agent only about half the time, and the right step much less often **[verify exact numbers]**. It is also expensive, because the whole log goes to a top model for every failed run.

### The aim
Build a system that finds the root cause of a failed multi-agent run **more accurately and more cheaply** than "give the whole log to one strong LLM", then suggests a fix and checks whether the fix works.

### The core idea, in one sentence
A cheap trained ML model looks at every step first and points at the suspicious ones; only the hard cases are sent to an expensive LLM.

### The 3 research questions

| RQ | Plain-English version | What has to be measured |
|---|---|---|
| RQ1 | Does a small ML model that scores steps first make step-level blame **more accurate** than an LLM-only judge? | Step accuracy (exact, ±1, ±3) of AgentDoctor vs B2/B3 |
| RQ2 | How much **money** does routing save, and how much **accuracy** does it cost? | $ per run and accuracy at different router thresholds (a trade-off curve) |
| RQ3 | How often does a suggested fix **actually make the failed run succeed** when it is run again? | Fix success rate, on your own app only |

### System components (input → output)

| # | Component | Input | Output |
|---|---|---|---|
| 1 | Trace parser | Raw log (Who&When JSON or Langfuse export) | Clean list of steps: agent, input, output, tool calls |
| 2 | ML step scorer | List of steps | A failure-risk score for each step |
| 3 | Router | Scores + confidence | "Cheap LLM" or "strong LLM" decision |
| 4 | Investigator agent | Flagged steps + nearby context | Evidence notes |
| 5 | Diagnoser agent | Evidence | Failing agent, failing step, failure type |
| 6 | Fixer agent | Diagnosis | A concrete fix (prompt / tool / logic change) |
| 7 | Re-run verifier | Fix + original task | Pass / fail of the re-run (with retry loop) |
| 8 | Dashboard | All of the above | Step timeline, highlighted failure, fix, cost |

### Data
1. **Who&When** — public benchmark with failed runs labelled with the guilty agent and step.
2. **Fault-injected runs** — a new dataset: you build a small 3-agent research-assistant app, inject known faults (wrong tool result, misleading instruction, dropped context, loop), and get labels for free because you know where you injected the fault.

### Deliverables
1. Working AgentDoctor system + live web dashboard
2. Fault-injected dataset released on GitHub
3. Results table: AgentDoctor vs baselines B1–B4 and 4 ablations
4. 4–6 page paper draft (arXiv / student workshop) — **due March 2027**
5. Final FYP report, demo video, documented public repo — **June 2027**

---

## 2. What is vague, risky or contradictory

Ranked from most to least serious. "Severity" = how much it can hurt the FYP or the paper.

### 🔴 Critical

**C1. The timeline contradicts the paper.**
The fix-and-rerun loop is scheduled for **Apr–May 2027**, but RQ3 (fix success) and the ablation "without the Fixer verification loop" are supposed to be in the **March** paper. You cannot report results for a part you have not built yet. Either the paper drops RQ3, or the fix loop moves before March.

**C2. The March paper may be too late for the scholarships it is meant for.**
Several European scholarship deadlines usually fall between December and February (for example Stipendium Hungaricum typically closes in mid-January, and many DAAD programmes close in autumn/winter) **[verify exact 2027 dates in Phase 7]**. A March draft only helps for later calls (e.g. Italy's MAECI). We need a list of the real deadlines and maybe a much smaller "preliminary results" write-up by January.

**C3. The router logic is not defined — and it is the core of RQ2.**
The proposal says "confident cases go to the cheap LLM, uncertain ones to the strong LLM". Unclear:
- Confident about *what*? The scorer gives a risk score per **step**. Routing is about the whole **diagnosis of a run**.
- Does routing happen per step or per run? The diagram shows per step, but the Diagnoser must name *one* failing step for the whole run, so it needs to see many steps together.
- Which steps get "flagged"? The top-k? Everything above a threshold?
- Do all three agents switch model together, or each on its own?

Until this is a precise rule, RQ2 cannot be tested.

**C4. Fault-injected data may be too easy, so the results could be misleading.**
If you inject "a wrong tool result", the step often contains an obvious signal (an error string, a weird value). The ML scorer and even the B1 heuristic could find it almost perfectly. Then the high score says more about how the faults were made than about the method. Reviewers will spot this. Faults need to be realistic and subtle, and Who&When must stay the main test set.

**C5. Who&When is small, and training on it may be weak or leaky.**
I believe Who&When has only a few hundred failure logs (two subsets, one generated by algorithm and one hand-crafted) **[verify size and whether an official train/test split exists]**. Training an ML model on a few hundred examples, and testing on the same benchmark, needs a careful split (by task, not by step) or results will be inflated. Also, scorer trained on your own app's data and tested on Who&When = different systems, different log formats → it may not transfer at all.

**C6. Novelty is not yet proven.**
There has been a lot of 2025–2026 work after Who&When (the proposal itself cites a causal-inference method, DCFA and a survey). I recall at least one follow-up that also builds training data by injecting faults or replaying runs counterfactually, and trains a small model for attribution **[verify in Phase 2 — this could overlap directly with your "ML scorer" and "new dataset" claims]**. If that holds, your contribution must shift towards the **cost-aware routing + verified fix** combination.

### 🟠 High

**H1. The success criterion is "both better AND cheaper".**
"Succeeds if it beats the LLM-only baseline on step-level accuracy at lower cost." That is an all-or-nothing bet. A safer, more honest framing is a **cost–accuracy trade-off curve** (a Pareto curve): "at 30% of the cost we keep X% of the accuracy". Then you have a result even if accuracy does not go up.

**H2. The "fix" is circular on injected faults.**
On your own app you *know* the fault, because you injected it. The obvious fix is "remove the injection". If the Fixer just undoes it, a 90% fix rate means nothing. We need a clear definition of what a fix is allowed to change (e.g. only the agent's prompt or a tool guard), and the re-run must use the same fault conditions.

**H3. Re-runs are random.**
LLM agents give different results each run. A "fixed" run might pass by luck, and a correct fix might fail by luck. We need the **un-faulted baseline success rate** of each task and several re-runs (e.g. 3) per fix. That multiplies cost.

**H4. Comparing with published numbers (B4) is not apples-to-apples.**
Published Who&When results used specific models (GPT-4o-class etc.). You will use Groq/Gemini models. Differences may come from the model, not the method. B4 should be presented as "reference numbers", and B2/B3 re-run with **your** models are the real comparison.

**H5. "Cost" on free tiers is $0.**
If experiments run on free tiers, real spend is zero, so "cost per run" must be **computed** from token counts × public list prices. This must be stated in the method. Free tiers also have rate limits that will slow experiments **[verify current limits in Phase 6]**.

**H6. Too many tools for one student.**
LangGraph + Langfuse + MLflow + FastAPI + Supabase + Next.js + Render + Vercel + LightGBM + sentence-transformers + DeBERTa. Each one is a setup and debugging cost. Langfuse self-hosting normally needs Docker (you don't have it), so it would be the cloud free tier **[verify]**. I expect to cut 2–4 of these in Phase 6.

### 🟡 Medium

**M1. Three diagnosis agents may be unnecessary.** Investigator → Diagnoser could be one LLM call. No ablation tests "3 agents vs 1 prompt". Either add that ablation or merge them. Multi-agent for its own sake will be questioned by examiners.

**M2. The ablation "without the Fixer verification loop" is unclear.** The fix loop does not change *who/when* accuracy, unless a failed fix triggers a new diagnosis. We must define what this ablation measures, or drop it.

**M3. "Failure type" has no taxonomy yet.** The Diagnoser outputs a type ("wrong tool use, made-up fact, loop…") but the list is not defined and Who&When does not (I believe) label failure types **[verify]**. So type accuracy can only be measured on your own data — or with a taxonomy like MAST **[verify]**.

**M4. "Any agent app" is over-claimed.** The parser handles Who&When JSON and Langfuse export. That is two formats, not "any". Fine — just say so.

**M5. The "flagged steps" step changes what the LLM sees.** If the scorer misses the true step (it is not in the flagged set), the LLM can never find it. We need to report **scorer recall@k** (is the true step in the top-k?) separately, because it is the ceiling for the whole system.

**M6. Weak sources in the problem statement.** "88% of agents never reach production" and the CRV costs post are blog sources. Fine for motivation in an FYP, weak in a paper. Use peer-reviewed numbers where possible.

**M7. Gemini "Pro-tier" and "Llama-family" are not specific.** Model names, prices and free-tier access change often. Fix the exact model IDs and freeze them for all experiments **[verify in Phase 6]**.

### 🟢 Low

- **L1.** The name "AgentDoctor" may already be used by another tool or paper **[verify]**.
- **L2.** Latency is a metric but there is no target. Not critical for a research project.
- **L3.** DeBERTa fine-tuning "as an upgrade" needs a GPU. Free Colab/Kaggle GPUs are enough for a small model, but it is a Could-have, not a Must.

---

## 3. My honest first reaction (before research)

- The idea is **good for a CV and for a paper**: it is current, it is about agents, it has a real ML part, and it has a clear measurable claim.
- The **weakest parts** are the router definition (C3) and the novelty risk (C6). The strongest, most defendable contribution is likely **"cost–accuracy trade-off of failure attribution"** (RQ2), because almost every attribution paper reports accuracy and ignores cost.
- The **scope is too big** for Nov–Mar. Something will be cut. My early guess: keep scorer + router + one diagnosis LLM + evaluation for March; move the fix loop, the dashboard and maybe the 3-agent split after March.
- This is a project you need to **commit to**. You have changed FYP direction several times this year. Each change costs weeks. From here, the plan only works if AgentDoctor stays the FYP.

---

## 4. Open questions for you (please answer before Phase 2)

1. **Supervisor:** Has the supervisor approved this proposal, or can we still change the RQs and scope freely?
2. **Scholarship deadlines:** Which exact calls is the paper for (Stipendium Hungaricum, DAAD, MAECI, Norway…)? If some close in Jan/Feb, would a short "preliminary results" version in January help you?
3. **Money:** What is your real maximum API spend for the whole project in USD (e.g. $0, $20, $50)? This decides whether experiments can use paid models at all.
4. **Hardware:** Laptop RAM and GPU (if any)? Are you OK using free Google Colab / Kaggle for training?
5. **University rules:** Does GCUF require a specific report format, a working deployed system, or a minimum amount of code/UI? Is a strong research result with a simple UI acceptable?
6. **Git/GitHub:** Is `ranarehman333x@gmail.com` the email on your GitHub account? (Commits only show on your contribution graph if the commit email matches.)

---

## 5. Phase 1 decisions (for approval)

| # | Decision | Status |
|---|---|---|
| D1 | The restatement in Section 1 is correct | ⏳ waiting |
| D2 | Issues C1–C6 must be resolved in Phases 2–4 before any build | ⏳ waiting |
| D3 | Proposed reframing of success: cost–accuracy trade-off, not "better AND cheaper" | ⏳ waiting (decided in Phase 2) |
| D4 | Fix loop timing vs March paper must be decided in Phase 7 | ⏳ waiting |
