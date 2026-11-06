# 02 — Idea Validation: Go / No-Go (Phase 2)

**Date:** 6 Nov 2026 · **Status:** Phase 2 draft, waiting for approval
**Inputs from you:** supervisor has not approved yet (scope can change) · budget "$20–50" (I plan for **$40 hard cap**) · Colab/Kaggle OK.
**Still missing from your answers:** laptop RAM/GPU, GCUF UI rule, GitHub email (you left placeholders). Until you answer, I assume **no local GPU**, **UI is required but can be simple**, and commits use `ranarehman333x@gmail.com`.

> **Note on sources.** Several sources below are arXiv preprints from 2026 that are **not peer-reviewed**. For a few of them I could only read a summary page or an AI review on Pith, not the full PDF. I have marked numbers I could not check against the full paper. Treat this as a map of the field, not as citations ready for your paper.

---

## TL;DR (plain English)

- **Most of your original idea has already been published in the last 12 months.**
  - The "small trained model that finds the bad step" exists: AgenTracer (ICLR 2026), a lightweight GNN (Aug 2026), ReCast (Oct 2026).
  - The "cheap filter first, then an LLM" idea exists: DuoTrace (Aug 2026, up to 76% fewer tokens).
  - The "find the cause, suggest a fix, re-run" loop exists: AgentDebug (ICML 2026), AgentDebugX (Jul 2026), and Repair or Resample (Aug 2026).
  - A big fault-injected dataset exists: Who&When Pro (Jul 2026), with 12,326 traces.
- **What is still open:** I could not find any paper that **routes between a cheap and a strong LLM**, based on confidence, to decide *who to trust* for failure attribution, and reports the result as a **cost-vs-accuracy curve**. DuoTrace cuts *how many steps* the judge reads, but always uses the same judge. Who&When Pro compares models on cost but never mixes them. AgentDebugX's reviewer lists routing as *future work*.
- **Verdict: GO WITH CHANGES.** Re-centre the project on cost-aware routing (old RQ2). Make the ML scorer the *routing signal*, not the headline. Use existing datasets instead of building a big one. Move fix verification (RQ3) out of the March paper.
- **Cost:** about **$20** of paid API calls for the final experiments if you use a lean design, and about **$40** with a 2× safety margin. That fits your budget. The full original design would cost around **$400–500**, mostly because of the step-by-step baseline.

---

## 1. Novelty check

### 1.1 Failure attribution after Who&When (2025–2026)

Who&When ([Zhang et al., ICML 2025](https://arxiv.org/abs/2505.00212)) has 184 failure logs: 58 hand-crafted (Magentic-One) and 126 algorithm-generated (CaptainAgent), with an MIT licence ([GitHub](https://github.com/ag2ai/Agents_Failure_Attribution)). The subset sizes come from the [CHIEF paper](https://arxiv.org/pdf/2602.23701).

| Work | Date | What it does | Overlap with your plan |
|---|---|---|---|
| [AgenTracer](https://arxiv.org/abs/2509.03312) | ICLR 2026 | Builds 2,000+ labelled traces with counterfactual replay **and programmatic fault injection**, then trains an 8B model (Qwen3-8B, with RL) to find the decisive step | 🔴 Trained attributor **plus** fault-injected data: both of your "contributions" |
| [Who&When Pro](https://arxiv.org/html/2607.09996v1) | Jul 2026 | 12,326 fault-injected traces, 15 frameworks, 18 error modes. Benchmarks 10 LLMs and plots **cost vs joint accuracy** | 🔴 Big fault-injected dataset. 🟠 Cost-accuracy plot, but it compares single models and does no routing |
| [TraceElephant](https://arxiv.org/html/2604.22708v1) | Apr 2026 | 220 failed traces with full inputs **and reproducible environments**. Criticises Who&When for output-only logs (≥21% of cases can't be attributed from them) | 🟠 Better test set, and it supports re-runs |
| [CHIEF](https://arxiv.org/pdf/2602.23701) | 2026 | Hierarchical causal graph plus counterfactuals. Reports **tokens per case** (~19.5k–55k, about 2.5–3× direct prompting) | 🟡 Reports cost but does not optimise it |
| [StepFinder](https://arxiv.org/html/2606.03467v1), [FALAT](https://arxiv.org/pdf/2606.00765), [VerifyMAS](https://arxiv.org/html/2605.17467), [EMFA](https://arxiv.org/abs/2610.11600), [Adaptive Influence Graphs](https://arxiv.org/html/2608.24361v1) | Jun–Oct 2026 | Better LLM-based attribution (graphs, error propagation, hypothesis checking) | 🟡 Accuracy only. AIG says it costs **more** tokens than plain reading |
| [AFANet (lightweight GNN)](https://pith.science/paper/2608.18575) | Aug 2026 | About 65K-parameter GNN on **TF-IDF + Sentence-BERT** step features. Agent-level micro-F1 74.16 on AEGIS-Bench, but weak on Who&When (pair-level 6.90). Its reviewer flagged an inconsistent baseline table | 🔴 This **is** your "small ML step scorer with embeddings". 🟢 Good news: it shows a small model alone is weak out of domain, so it needs an LLM behind it, and that is your router |
| [ReCast](https://arxiv.org/html/2610.11334v1) | Oct 2026 | Trained step representations from LLM hidden states. Who&When Hit@1 45.4 / 33.3 | 🟠 Another trained scorer (heavy: 27B backbone) |
| [DuoTrace — "Detect Before You Attribute"](https://arxiv.org/html/2608.29646) | Aug 2026 | A VAE anomaly filter keeps the **top 20%** of steps for an LLM judge. Up to **76% fewer tokens**, plus 7–13 points of step accuracy | 🔴 Closest to your "scorer → LLM" pipeline. **But:** it always uses **one** judge and never decides cheap vs strong |
| [AgentDebug](https://www.alphaxiv.org/abs/2509.25370v1) | ICML 2026 | Finds the earliest critical error, writes corrective feedback, re-runs (up to 5 tries). Up to 26% relative task-success gain | 🔴 Your Fixer plus re-run verifier |
| [AgentDebugX](https://pith.science/paper/2607.18754) | Jul 2026 | Open-source toolkit with a web console: detect → attribute → recover → re-run. Repaired 13 of 73 failed GAIA runs. Reviewer suggests "routing among rules, single-pass readers, and multi-turn adjudication" as **future work** | 🔴 Your whole product idea, minus routing. 🟢 It confirms routing is an open gap |
| [Repair or Resample?](https://arxiv.org/html/2608.25920v1) | Aug 2026 | Shows that many "fixes" are just **lucky re-runs**. Targeted repair 20.15% vs plain re-run 6.90%. Proposes a protocol: fixed prefix, paired tests, regression checks | 🟢 Gives us the exact recipe to fix your circular-fix problem (RQ3) |

**Reference numbers on Who&When (no ground truth given to the method)**, taken from the [AIG paper's comparison table](https://arxiv.org/html/2608.24361v1). They show how hard the task still is:

| Method (model) | Alg-Gen step % | Alg-Gen agent % | Hand-Crafted step % | Hand-Crafted agent % |
|---|---|---|---|---|
| All-at-once (Opus-5) | 46.40 | 67.20 | 22.41 | 50.00 |
| AgenTracer-8B | 37.30 | 63.73 | 20.68 | 63.82 |
| CHIEF (DeepSeek-V3.2) | 45.60 | 68.80 | 29.31 | 72.41 |
| A2P (GPT-4o) | 47.50 | 65.40 | 29.31 | 58.62 |
| AIG (Opus-5) | 55.20 | 71.20 | 29.31 | 63.79 |

Two things this table tells us:
1. Hand-crafted step accuracy is still only **~22–33%** for everyone, so the task is far from solved.
2. Plain all-at-once with a strong model is a **hard baseline to beat**. Your original aim ("more accurate than one strong LLM") was very risky. Who&When Pro also found that all-at-once beat step-by-step for 8 of 10 models.

### 1.2 LLM routing (RouteLLM and follow-ups)

- [RouteLLM](https://arxiv.org/abs/2406.18665) (2024) decides **before** calling a model, using a router trained on preference data.
- [FrugalGPT](https://arxiv.org/abs/2305.05176) (2023) uses a **cascade**: call the cheap model first, and escalate only if a scorer says the answer is unreliable.
- [RouterBench](https://arxiv.org/abs/2403.12031) (ICML 2024) and [LLMRouterBench](https://arxiv.org/html/2601.07206) (Jan 2026) benchmark routers on general tasks such as QA, math and code.
- [Self-Healing Router](https://arxiv.org/pdf/2603.01548) (Feb 2026) routes *tools* inside an agent, not diagnosis. It also uses mock tools only.

**Gap:** routing research uses general tasks where each query has one correct answer. Nobody I found has applied routing or cascades to **failure attribution**. This task is special: the "query" is a long multi-agent log, the answer is a *(agent, step)* pair, and a cheap structural signal (a step scorer) is available for free before any LLM call.

### 1.3 Has anyone done "ML step scorer + cost-aware routing + fix-and-rerun verification" together?

**Not as one system.** But each piece exists separately (see the table above), so combining them is **not enough novelty on its own**. Reviewers will say "this is DuoTrace + FrugalGPT + AgentDebug glued together" unless the paper makes one sharp, measurable claim.

### 1.4 What is still new in your version (after changes)

1. **Confidence-based escalation for failure attribution.** A cheap LLM answers first, guided by a cheap step scorer. A small, calibrated "escalation model" decides whether to trust that answer or pay for a strong LLM. Nobody reports this.
2. **Cost–accuracy Pareto curves across benchmarks**, with cost computed from token counts × list prices. They compare: cheap-only, strong-only, DuoTrace-style fixed filtering, and your router (both "decide before" and "cascade" variants). The result answers a practical question: *"How close to strong-model accuracy can you get, and at what % of the cost?"*
3. **(Secondary, FYP report only)** A small, honest fix-verification study on your own app, using the Repair-or-Resample protocol (attribution-guided fix vs plain re-run control). This is a replication on a new app. It is **not** a novelty claim.

**Honest rating:** this is a **small but clean empirical contribution**. It is right for a student workshop or an arXiv preprint, and strong for an MS application. It is **not** a main-conference paper. That is fine for your goals.

---

## 2. Market check

| Tool | What it offers for agent debugging (as of 2025–2026) | Automatic root cause? | Suggests fix? | Verifies fix by re-run? | Reports cost of the diagnosis itself? |
|---|---|---|---|---|---|
| **LangSmith + Polly** | Trace viewer. Polly is an AI assistant you can ask "where did things go wrong?". It can also rewrite the system prompt ([LangChain blog, Dec 2025](https://www.langchain.com/blog/introducing-polly-your-ai-agent-engineer)) | Yes, interactive chat | Yes (prompt edits) | Not stated (listed as future: "analyze experiments") | No |
| **Arize (Phoenix / Alyx)** | Tracing, evals. Alyx is an assistant for natural-language queries over traces ([Galileo comparison, Mar 2026 — vendor-written](https://galileo.ai/blog/best-ai-agent-debugging-root-cause-analysis-tools)) | Partly, through chat | Partly | No | No |
| **Galileo (Signals / Insights Engine)** | Automatically surfaces failure patterns across traces and creates eval judges from them ([Galileo](https://galileo.ai/blog/introducing-galileo-s-insights-engine-intelligence-that-adapts-to-your-agent)) | Patterns across many runs | Partly | No | No |
| **Braintrust** | Tracing, evals, regression detection. Root cause is manual ([same comparison](https://galileo.ai/blog/best-ai-agent-debugging-root-cause-analysis-tools); [Braintrust docs](https://braintrust.dev/docs/observe/debug-traces)) | No | No | No (regression tests across versions) | No |
| **Langfuse** | Open-source tracing, LLM-as-judge evals, annotation. Root cause is manual | No | No | No | No (it tracks *app* cost) |
| **AgentOps** | Session replay, cost tracking, decision logs | No real diagnosis described | No | No | No |
| **Patronus Percival** | Was an agent-debugging product, now **retired** ([Patronus docs](https://docs.patronus.ai/docs/percival/percival)). They keep the TRAIL benchmark | — | — | — | — |
| **AgentDebugX** (open source, research) | Detect → attribute → recover → re-run, plus a web console ([paper](https://pith.science/paper/2607.18754)) | Yes | Yes | **Yes** | No |

**The gap AgentDoctor fills (be honest about it):**
- The *product* gap is **small**. Big platforms now have AI assistants that look at traces, and AgentDebugX already closes the loop as open source. AgentDoctor will not beat LangSmith as a product, and it doesn't need to: commercial use is out of scope in your proposal.
- The real gap is **"diagnosis cost as a first-class number"**. None of these tools tells you *how much it cost to find the bug*, or lets you trade accuracy for cost. That matches your research contribution, so your dashboard should show it prominently.
- For your **CV**, the honest pitch is: *"Built a cost-aware failure-attribution system for multi-agent LLM apps; showed X% of strong-model accuracy at Y% of the cost on two public benchmarks."* That is a strong AI-Engineer story, because it is about **reliability plus unit economics**, which is exactly what companies care about.

---

## 3. Feasibility check

### 3.1 Time (Nov 2026 – Jun 2027, one student, part-time alongside semester 7–8)

| Part | Original plan | After changes | Why |
|---|---|---|---|
| Big fault-injected dataset | 1 month (Jan) | **Cut.** Use Who&When + Who&When Pro (+ TraceElephant if the licence allows) | Who&When Pro already has 12k injected traces. Yours would be smaller and not new |
| Own test app | Built in Jan | **Small, later (Mar–Apr)**, only for RQ3 re-runs | Who&When logs can't be re-run, so we still need *one* re-runnable app |
| ML step scorer | Feb | Dec–Jan, simple (LightGBM on cheap features + embeddings) | It is now a routing signal, so it doesn't have to be state of the art |
| 3 diagnosis agents | Feb | **Merge Investigator + Diagnoser into one "Diagnoser" call**. Fixer only for RQ3 | All-at-once is the strongest single format (Who&When Pro). Extra agents add cost and bugs without a tested benefit |
| Router + experiments | Mar | Jan–Feb | This is now the core |
| Fix loop | Apr–May (contradiction) | Apr, **not in the March paper** | Resolves contradiction C1 |
| Dashboard | Apr–May | Apr–May, small | Unchanged |

**Verdict on time:** feasible **only** with the cuts. Without them, I expect you would reach March with a half-built system and no clean results.

### 3.2 API cost estimate

**Prices used** (Standard tier, USD per 1M tokens, checked 6 Nov 2026):
- **Gemini** ([official pricing page](https://ai.google.dev/gemini-api/docs/pricing)):
  - Gemini 2.5 Pro: $1.25 in / $10 out. Has a free tier.
  - Gemini 3.5 Flash: $1.50 / $9.
  - Gemini 2.5 Flash: $0.30 / $2.50.
  - Gemini 3.1 Pro Preview: $2 / $12. **No free tier.**
  - Free-tier data **is used to improve Google products**. That is fine for public benchmark data, but don't send private traces.
- **Groq** ([third-party list checked Sep 2026](https://www.glamdringresearch.com/post/groq-api-pricing), to re-verify on Groq's own page in Phase 6):
  - GPT-OSS-20B: $0.075 / $0.30.
  - GPT-OSS-120B: $0.15 / $0.60.
  - ⚠️ Llama 3.x models did **not** appear in that list. The "Llama-family on Groq" line in your proposal may already be out of date.

**Token assumptions (estimates, to be measured in week 1 on 20 traces):**
- Who&When full log: ~11k input tokens per call. I derived this from CHIEF's reported ~19.5k / ~55k tokens per case at about 2.5–3× direct prompting.
- Who&When Pro: ~3k input tokens (average trace ≈ 1,139 words).
- Output: ~1.5–2k tokens, including reasoning.

**The trick that makes this cheap:** run each model **once** per trace and store its answer. Every router setting (every threshold on the curve) is then computed **offline** from the stored answers, with no new API calls. One pass gives you the whole cost-accuracy curve.

| Design | What runs | Estimated paid cost |
|---|---|---|
| **Original** (B2 + B3 step-by-step + full system + ablations, 3 seeds, strong = Gemini 2.5 Pro, Who&When + 500 Who&When Pro traces) | everything × 3 | **≈ $380–500** ❌ |
| **Lean, strong = Gemini 2.5 Pro** (184 Who&When + 200 Who&When Pro; cheap model 3 seeds, strong model 1 seed at temperature 0; B3 dropped) | 4 stored arms | **≈ $20**, **$41 with 2× safety** ✅ |
| **Lean, strong = Gemini 3.5 Flash** | same | **≈ $20**, **$40 with 2× safety** ✅ |
| **Lean, strong = Gemini 2.5 Flash** | same | **≈ $7**, **$13 with 2× safety** ✅ (but the cheap–strong gap may be too small to show routing benefits) |
| Own app: ~600 runs + RQ3 (100 fixes × 3 fixed re-runs + 3 control re-runs), all on GPT-OSS-20B | — | **≈ $4** ✅ |

All development and debugging happens on **free tiers** (Gemini free tier, Groq free tier, and Colab/Kaggle for training). Paid calls happen only for the **final frozen runs**.

**What gets cut to make this fit:**
1. **B3 step-by-step** is dropped. On its own it was about 60% of the original cost, and Who&When Pro shows all-at-once beats it for 8 of 10 models. Its published numbers stay in the paper as reference values.
2. **3 seeds only for the cheap model.** The strong model runs once at temperature 0, and we report bootstrap confidence intervals over traces.
3. **The Who&When Pro test sample is capped at 200 traces.**

### 3.3 Other feasibility risks found

- **Model lifetimes:** Gemini 2.0 models were shut down on 1 Jun 2026 ([pricing page](https://ai.google.dev/gemini-api/docs/pricing)). The models you pick may disappear before June 2027. → Freeze model IDs and run **all** final paper experiments within one 2-week window in Feb 2027.
- **Free-tier rate limits** were not verified. Groq's text-model daily limits were not on the page I checked. → Verify in Phase 6.
- **Licences:** Who&When is MIT. The licences of Who&When Pro and TraceElephant are **not yet confirmed** (the arXiv licence covers the paper, not the data). → Phase 3. If Who&When Pro can't be used, we fall back to splitting Who&When by task with cross-validation.

---

## 4. Scholarship deadlines (checked 6 Nov 2026)

| Scholarship | What I found | Confidence | Paper use |
|---|---|---|---|
| **Stipendium Hungaricum 2027/28** | Not officially published yet. Last cycle opened 14 Nov 2025 and closed **15 Jan 2026, 2 p.m. CET**, so expect **about mid-Jan 2027** ([summary site](https://scholarshipstravel.com/stipendium-hungaricum-application-timeline-2027-2028/)) | Medium (third-party, last year's dates) | Proposal + plan in the motivation letter ✅ |
| **CSC via HEC 2027** | Could not verify. The HEC CGSP page did not load. Aggregators say it opens around Dec ([HEC CGSP page](https://www.hec.gov.pk/site/CGSP)) | Low | Proposal + plan |
| **MAECI Italy 2027/28** | 2027 call not out yet. The related "Invest Your Talent in Italy" call had an **11 May 2026** deadline ([scholars4dev](https://www.scholars4dev.com/2026/04/14/29469/)). MAECI calls have usually opened in spring | Low–medium | **March paper draft** ✅ |

**January "early results" note: realistic? Yes, but only a 1-page version.** The first experiments in Dec are the stored "cheap all-at-once" and "strong all-at-once" runs on Who&When. These are required anyway, so they cost no extra work. A one-page "research statement + first baseline numbers" by ~5 Jan is then a free by-product, and you can attach it to the Stipendium Hungaricum application. **Don't** try to show router results by January, because that would rush the core work. Re-check the official SH call when it opens.

---

## 5. Verdict: **GO WITH CHANGES**

**Why not NO-GO:**
- The field is hot, and hand-crafted step accuracy is still around 30%.
- Cost of diagnosis is clearly under-studied.
- Your skills (agents, APIs, LLM tooling) fit the project.
- The lean version costs under $50.

**Why not plain GO:**
- Three of your claimed contributions (the trained scorer, the fault-injected dataset, and the fix-and-rerun loop) have already been published.
- The original aim ("more accurate than a strong LLM") is likely to fail.
- The timeline contradicts the paper.

### The smallest set of changes

| # | Change | Fixes |
|---|---|---|
| **X1** | **Re-centre the project on cost-aware routing.** New title idea: *"When Is a Cheap Model Enough? Confidence-Based Escalation for Failure Attribution in LLM Multi-Agent Systems"* (the product name can stay "AgentDoctor") | Novelty (C6) |
| **X2** | **New success criterion:** a cost–accuracy curve. Target: "≥ 90% of strong-model step accuracy at ≤ 50% of its cost". The number is final only after the Phase 4 pilot. A negative result is still reportable | H1 |
| **X3** | **Drop the new big dataset as a contribution.** Train and test on Who&When + Who&When Pro (licence permitting). Build a **small** own app only for RQ3 | C4, C5, time |
| **X4** | **Merge Investigator + Diagnoser** into one Diagnoser call. Keep Fixer only for RQ3 | M1, cost |
| **X5** | **RQ3 moves out of the March paper.** It goes into the June FYP report, using the Repair-or-Resample protocol: a fixed prefix, an attribution-guided fix vs a plain re-run control, 3 re-runs each, and a paired test | C1, H2, H3 |
| **X6** | **Drop B3 (step-by-step)** as a run baseline and quote published numbers instead. Drop the ablation "without the Fixer loop" | Cost, M2 |
| **X7** | **Add DuoTrace-style "fixed top-20% filter + one judge"** as a new baseline. It is the closest prior work, and reviewers will ask for it | Novelty defence |
| **X8** | **Cut the stack** (details in Phase 6): likely drop MLflow (a CSV file or W&B is enough), self-hosted Langfuse and Supabase (SQLite is enough for an MVP) | H6 |

### Revised research questions (for the proposal)

- **RQ1 (scorer):** How well can a cheap step scorer (no LLM calls) narrow down the failing step? Measured by **recall@k**: is the true step in the top k? It is compared with position-only and rule-based (B1) heuristics.
- **RQ2 (routing, main RQ):** Using the scorer's confidence and the cheap LLM's answer to decide when to escalate to a strong LLM, **what cost–accuracy trade-off is reachable**, compared with cheap-only, strong-only and fixed top-k filtering (DuoTrace-style)?
- **RQ3 (fix verification, FYP report only):** On a re-runnable app, do attribution-guided fixes repair failures **more often than simply re-running** the same task?

### The router, defined precisely (proposal-level; full spec in Phase 4)

- **Unit of routing:** one **failed run**, not one step. The diagnosis needs the whole log, so routing step by step makes no sense.
- **Inputs:**
  - the step scorer's risk score for every step;
  - its top-k candidate steps, where k is chosen on validation data so that recall@k ≥ 90%;
  - the cheap LLM's answer (agent, step) and its self-reported confidence.
- **Two router variants (both evaluated):**
  1. **Pre-router (RouteLLM-style, cheapest).** Decide *before* any LLM call, using only scorer features. These are the score margin between the top-1 and top-2 steps, the entropy of the scores, the trace length and the number of agents. Easy cases go to the cheap LLM, hard cases go straight to the strong LLM.
  2. **Cascade (FrugalGPT-style).** The cheap LLM always answers first. A small logistic-regression "escalation model", trained on validation data, predicts *P(cheap answer is correct)* from:
     - the scorer margin and entropy;
     - whether the cheap LLM's step matches the scorer's top-1 step;
     - the cheap LLM's self-reported confidence;
     - the trace length.

     If P < τ, the run is escalated to the strong LLM, and the strong answer replaces the cheap one.
- **Threshold τ:** swept from 0 to 1 **offline**, using stored answers, to draw the full curve. The reported operating point is chosen **on the validation set** with a pre-set rule (e.g. the lowest cost that keeps ≥ 90% of strong-only accuracy), then applied once to the test set.
- **Cost:** (cheap tokens for every run) + (strong tokens for escalated runs) × list price. Computed from logged token counts, never from the free-tier bill.

### Fixed timeline at proposal level (detailed in Phase 7)

| When | Work | Gate |
|---|---|---|
| Nov 2026 | Read the key papers; get Who&When / Who&When Pro; build the trace parser; run the token-count pilot | Supervisor approves the **revised** proposal |
| Dec 2026 | Stored cheap and strong all-at-once runs on Who&When (dev split); B1 heuristic; step scorer v1 | Optional 1-page early-results note (~5 Jan) for Stipendium Hungaricum |
| Jan 2027 | Scorer v2, router (both variants), DuoTrace-style baseline, validation tuning | — |
| Feb 2027 | **Frozen final runs (2-week window)**, results tables, bootstrap CIs | — |
| Mar 2027 | **4–6 page paper draft (RQ1 + RQ2 only)** | 🔒 Paper draft done (for MAECI) |
| Apr 2027 | Small own app; Fixer; RQ3 study | — |
| May 2027 | Dashboard, tests, deploy | — |
| Jun 2027 | FYP report (RQ1–RQ3), demo video, defence | Final submission |

---

## 6. Phase 2 decisions (for approval)

| # | Decision | Status |
|---|---|---|
| D5 | Verdict: **GO WITH CHANGES** | ⏳ waiting |
| D6 | Adopt changes X1–X8 | ⏳ waiting |
| D7 | Adopt revised RQ1–RQ3 and the router definition above for the proposal | ⏳ waiting |
| D8 | API budget plan: free tiers for development, ≤ $40 paid for final runs, strong model chosen in Phase 6 (Gemini 2.5 Pro or 3.5 Flash) | ⏳ waiting |
| D9 | March paper = RQ1 + RQ2. RQ3 goes in the June FYP report | ⏳ waiting |
| D10 | Optional 1-page early-results note by ~5 Jan, only if Dec runs are on time | ⏳ waiting |

---

## Sources

**Failure attribution**
- Zhang et al., Who&When (ICML 2025): https://arxiv.org/abs/2505.00212 · code/data: https://github.com/ag2ai/Agents_Failure_Attribution
- AgenTracer (ICLR 2026): https://arxiv.org/abs/2509.03312
- Who&When Pro: https://arxiv.org/html/2607.09996v1
- TraceElephant: https://arxiv.org/html/2604.22708v1
- CHIEF: https://arxiv.org/pdf/2602.23701
- Adaptive Influence Graphs: https://arxiv.org/html/2608.24361v1
- EMFA: https://arxiv.org/abs/2610.11600
- DuoTrace / Detect Before You Attribute: https://arxiv.org/html/2608.29646 · review: https://pith.science/paper/2608.29646
- AFANet (lightweight GNNs): https://pith.science/paper/2608.18575
- ReCast: https://arxiv.org/html/2610.11334v1
- StepFinder: https://arxiv.org/html/2606.03467v1 · FALAT: https://arxiv.org/pdf/2606.00765 · VerifyMAS: https://arxiv.org/html/2605.17467
- AgentDebug: https://www.alphaxiv.org/abs/2509.25370v1
- AgentDebugX: https://pith.science/paper/2607.18754
- Repair or Resample?: https://arxiv.org/html/2608.25920v1

**Routing**
- RouteLLM: https://arxiv.org/abs/2406.18665 · FrugalGPT: https://arxiv.org/abs/2305.05176
- RouterBench: https://arxiv.org/abs/2403.12031 · LLMRouterBench: https://arxiv.org/html/2601.07206
- Self-Healing Router: https://arxiv.org/pdf/2603.01548

**Market**
- LangSmith Polly: https://www.langchain.com/blog/introducing-polly-your-ai-agent-engineer
- Galileo tool comparison (vendor-written): https://galileo.ai/blog/best-ai-agent-debugging-root-cause-analysis-tools
- Galileo Insights Engine: https://galileo.ai/blog/introducing-galileo-s-insights-engine-intelligence-that-adapts-to-your-agent
- Braintrust trace debugging docs: https://braintrust.dev/docs/observe/debug-traces
- Patronus Percival (retired): https://docs.patronus.ai/docs/percival/percival

**Prices**
- Gemini API pricing: https://ai.google.dev/gemini-api/docs/pricing
- Groq prices (third-party, Sep 2026): https://www.glamdringresearch.com/post/groq-api-pricing

**Scholarships**
- Stipendium Hungaricum timeline: https://scholarshipstravel.com/stipendium-hungaricum-application-timeline-2027-2028/
- HEC CGSP page: https://www.hec.gov.pk/site/CGSP
- Invest Your Talent in Italy: https://www.scholars4dev.com/2026/04/14/29469/
