# AgentDoctor — Final Year Project Proposal (Revised, v2)

**Title:** AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems
**Student:** Rehman Ayoub, BS Computer Science (Semester 7), GCUF · Roll no. 236132
**Supervisor:** _[name]_
**Date:** November 2026 · **Version:** 2. Replaces v1 after a literature and feasibility review.

---

## 1. Summary

When a team of AI agents gives a wrong answer, a developer must find **which agent made the first mistake, and at which step**. This is called *failure attribution*. Recent research shows it can be done by asking a strong large language model (LLM) to read the whole log. That works only moderately well, and it is expensive.

AgentDoctor asks a practical question that recent work has not answered: **when is a cheap model good enough, and when is it worth paying for a strong one?**
- A small machine learning model first scores every step of the failed run, which is almost free.
- A **router** uses these scores and the cheap model's own answer to decide whether to trust the cheap model or **escalate** to a strong model.
- The result is reported as a **cost–accuracy curve**: how much accuracy each level of spending buys.

AgentDoctor is delivered as a working system with a web dashboard. For runs from the project's own test app, it also suggests a fix and re-runs the task to check whether the fix works.

## 2. Problem statement

- **Failures are hidden.** The agent that gives the wrong final answer is often not the one that caused the error.
- **The task is still hard.** On the public Who&When benchmark, even the best recent methods find the exact failing step in only about **22–33%** of hand-crafted cases and **46–55%** of algorithm-generated cases [1, 8].
- **Cost is ignored.** Most recent methods improve accuracy by adding *more* LLM calls (graphs, verification, counterfactual replays). Some cost **2.5–8× more tokens** than simply reading the log once [7]. Few papers measure cost at all, and none we found tries to **choose which model to pay for**.
- **Existing tools do not close the gap.** Observability tools (LangSmith, Langfuse, Arize, Braintrust, Galileo) record traces well, and some now offer AI assistants to explore them. None of them reports the *cost of the diagnosis itself* or lets a developer trade accuracy for cost.

## 3. Related work and what is new

| Area | Recent work | What it leaves open |
|---|---|---|
| Benchmarks | Who&When (184 labelled failures) [1]; Who&When Pro (12,326 fault-injected traces) [2]; TraceElephant [3] | Data exists, so this project does **not** build a new large dataset |
| LLM-based attribution | CHIEF [7], FALAT [9], Adaptive Influence Graphs [8] | Accuracy only; cost grows |
| Trained step scorers | AgenTracer [4], StepFinder [10], lightweight GNNs [11] | Fast, but weak out of domain on their own |
| Cheap filter before an LLM | DuoTrace [5]: keeps the top 20% of steps, uses up to 76% fewer tokens | Always uses **one** judge model; no routing and no cost-accuracy curve |
| Fix and re-run | AgentDebug [12], AgentDebugX [13], Repair-or-Resample [14] | Attribution cost is not studied |
| LLM routing | RouteLLM [15], FrugalGPT [16] | Applied to general question answering, **not** to failure attribution |

**Contribution of this project:**
1. The first study of **cost-aware model routing** (pre-routing and cascade) for failure attribution in multi-agent systems.
2. **Cost–accuracy curves** on two public benchmarks, comparing cheap-only, strong-only, filter-based (DuoTrace-style) and routed systems. The curves also show whether **filtering and routing savings stack**.
3. A working, open-source tool with a dashboard that shows the failure, the fix and the **cost of the diagnosis**.

## 4. Aim and objectives

**Aim:** find out how much of a strong LLM's failure-attribution accuracy can be kept at a fraction of its cost, by using a cheap step scorer and confidence-based escalation.

**Objectives:**
1. Prepare public labelled failure data (Who&When, Who&When Pro) with leak-free train, validation and test splits.
2. Train a cheap step scorer (no LLM calls) that ranks steps by how likely they are to be the failure.
3. Build a router that sends each failed run to a cheap or a strong LLM diagnoser, in two variants: decide-before (pre-router) and cheap-first (cascade).
4. Compare cost and accuracy against strong baselines, and report cost–accuracy curves with confidence intervals.
5. Build a small re-runnable multi-agent test app and measure whether suggested fixes beat simply re-running the task.
6. Deliver a working dashboard, a 4–6 page paper draft (March 2027) and the final report (June 2027).

## 5. Research questions

- **RQ1 (scorer):** How well can a cheap step scorer, with no LLM calls, narrow down the failing step? Measured by recall@k, compared with position-only and rule-based baselines.
- **RQ2 (routing, main question):** Using the scorer's confidence and the cheap LLM's answer to decide when to escalate to a strong LLM, what cost–accuracy trade-off is reachable, compared with cheap-only, strong-only and fixed top-k filtering?
- **RQ3 (fix verification, final report only):** On a re-runnable test app, do attribution-guided fixes repair failures more often than simply re-running the same task?

RQ1 and RQ2 go into the **March 2027 paper**. RQ3 goes into the **June 2027 final report**.

## 6. Proposed system

```
Failed run log
   │
   ▼
Trace parser ──► Step scorer (small ML model, no LLM) ──► top-k suspicious steps + confidence
                                                              │
                                                              ▼
                                       Router  ── easy ──► Cheap LLM diagnoser
                                         │                      │ (cascade: low confidence?)
                                         └── hard ──► Strong LLM diagnoser ◄──┘
                                                              │
                                                              ▼
                               Diagnosis: failing agent, failing step, failure type, cost
                                                              │
                                     (own test app only)      ▼
                               Fixer ──► Re-run verifier (fix vs plain re-run, 3 runs each)
                                                              │
                                                              ▼
                                         Dashboard: step timeline, highlighted failure,
                                                    fix result, cost of the diagnosis
```

- **Trace parser:** turns a raw log (Who&When, Who&When Pro or the test app's JSON) into a common list of steps.
- **Step scorer:** a small trained model (e.g. LightGBM on simple features plus text embeddings) that gives every step a failure-risk score.
- **Router:** works per failed run, not per step.
  - The **pre-router** decides before any LLM call, using only the scorer's confidence (score margin, entropy, trace length).
  - The **cascade** always asks the cheap LLM first. A small logistic-regression model predicts whether the cheap answer is correct, and escalates to the strong LLM when that probability is below a threshold τ.
  - τ is tuned on validation data only. Every threshold is evaluated offline from stored answers, so the full curve costs no extra API calls.
- **Diagnoser:** one LLM call that reads the log, with the top-k steps highlighted, and returns the failing agent, step, failure type and confidence. The cheap and strong versions use the same prompt. (The investigation and diagnosis roles from v1 are merged into this one call.)
- **Fixer and re-run verifier:** for the project's own app only. The original fault stays active during the re-run, so a fix cannot "succeed" by simply removing the injected fault.
- **Dashboard:** run list, step timeline with the failure highlighted, diagnosis, cost, fix result, and experiment results.

## 7. Data

1. **Who&When** [1]: 184 failed multi-agent runs with agent and step labels (MIT licence). **Test set only**, never used for training or prompt tuning.
2. **Who&When Pro** [2]: fault-injected traces (CC BY 4.0), of which the text portion is used. Split **by source task** into train, validation and test, so that no task appears in two splits.
3. **Own test app** (small): a 3-agent research-assistant app over a fixed local document set. It produces about 150–300 failed runs by injecting subtle faults (altered facts, dropped context, ignored inputs, early stopping). It is used **only for testing and for RQ3**, because only these runs can be re-executed.

## 8. Evaluation

**Metrics:**
- Agent-level accuracy.
- Step-level accuracy (exact, ±1, ±3).
- Scorer recall@k.
- Cost per diagnosed run: token counts × public list prices, in USD.
- Latency.
- Fix success rate vs re-run rate (RQ3).

**Systems compared:**

| ID | System |
|---|---|
| B0 | Position baseline (e.g. always blame an early step) and random |
| B1 | Rule-based heuristic: first tool error or repeated output |
| B2a | Cheap LLM reads the whole log (all-at-once) |
| B2b | Strong LLM reads the whole log (all-at-once) |
| B3 | DuoTrace-style: scorer keeps the top 20% of steps, strong LLM judges |
| B4 | Published numbers from Who&When and later papers, as reference only |
| **AD-pre** | AgentDoctor with the pre-router |
| **AD-cascade** | AgentDoctor with the cascade router |

**Ablations:**
- The router without the scorer's signals (LLM confidence only).
- Filtering on or off.
- Different k values.

**Statistics:** bootstrap 95% confidence intervals over runs, and paired tests (McNemar) between systems. The cheap model runs with 3 seeds.

**Success criterion:** a router setting, chosen on validation data, that keeps **≥ 90% of strong-model step accuracy at ≤ 50% of its cost** on the test sets. The exact target is confirmed after a pilot. If this is not reached, the cost–accuracy curve is still reported as an honest negative result.

## 9. Budget

| Item | Cost |
|---|---|
| Development and debugging | Free tiers (Groq, Gemini) and free Colab/Kaggle for training |
| Final frozen experiments | **≤ US $20 total** paid API spend (hard cap, enforced in code); the strong model runs on the free tier wherever possible |
| Hosting | Free tiers |
| Docker | Not required |

## 10. Timeline

| When | Work | Gate |
|---|---|---|
| Nov 2026 | Literature, data download and splits, trace parser, token-count pilot | **Supervisor approves revised proposal** |
| Dec 2026 | Cheap and strong all-at-once baseline runs, rule-based baseline, step scorer v1 | **1-page early-results note by ~5 Jan 2027** (for Stipendium Hungaricum) |
| Jan 2027 | Scorer v2, both routers, DuoTrace-style baseline, tuning on validation data | Overlap re-check of new papers (1 Feb) |
| Feb 2027 | Frozen final experiments (2-week window), results tables | — |
| Mar 2027 | **4–6 page paper draft (RQ1 + RQ2)** | **Paper draft ready (MAECI application)** |
| Apr 2027 | Own test app, fault injection, Fixer, RQ3 study | — |
| May 2027 | Dashboard, tests, deployment | — |
| Jun 2027 | Final report (RQ1–RQ3), demo video, public repository, defence | **Final submission** |

## 11. Deliverables

1. A working AgentDoctor system with a web dashboard and a live demo.
2. Cost–accuracy results tables and curves comparing all baselines and router variants.
3. A 4–6 page research-style paper draft (March 2027), suitable for an arXiv preprint or a student workshop.
4. A small open-source set of fault-injected runs from the test app, with fix-verification results.
5. The final FYP report, a demo video and a documented public GitHub repository.

## 12. Scope

**In scope:** failure attribution for multi-agent LLM runs; cost-aware routing; fix verification on the project's own app.

**Out of scope:**
- Training or fine-tuning a large language model.
- Building a new large benchmark.
- Diagnosing single-agent chatbots in production.
- Commercial deployment.

## 13. Risks and fallbacks

| Risk | Fallback |
|---|---|
| The router saves little cost | Report the cost–accuracy curve honestly as a negative result; the comparison of baselines still stands |
| Similar work is published before March | Re-check on 1 Feb; refocus the paper on whether filter and router savings stack, which is a replication-plus-extension study |
| API costs grow | Free tiers for all development; offline threshold sweeps; $20 hard cap enforced in code; smaller test samples |
| Models are deprecated during the project | Freeze model IDs; run all final experiments within one 2-week window |
| Injected faults are too easy to detect | Admissibility checks (no error strings, plausible wording); report the rule-based baseline on them |
| Time runs short | The paper (RQ1 + RQ2) comes first; the dashboard and RQ3 are reduced if needed |

## 14. Tech stack (details in the technical specification)

| Area | Choice |
|---|---|
| Backend, ML and agents | Python |
| Cheap LLM | Groq `openai/gpt-oss-20b` |
| Strong LLM | `gemini-2.5-pro` (fallback `gemini-2.5-flash`), frozen before the final runs |
| Step scorer | scikit-learn / LightGBM + model2vec static embeddings (no GPU needed) |
| Storage | SQLite |
| Dashboard | Streamlit (Python only) |
| Testing | pytest |
| Hosting | Streamlit Community Cloud |
| Version control | Git + GitHub, daily commits |

## References

1. Zhang et al., *Which Agent Causes Task Failures and When?*, ICML 2025. https://arxiv.org/abs/2505.00212
2. *Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?*, 2026. https://arxiv.org/html/2607.09996v1 · data: https://huggingface.co/datasets/Leoxx/whowhen_pro
3. *Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems* (TraceElephant), 2026. https://arxiv.org/html/2604.22708v1
4. *AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems?*, ICLR 2026. https://arxiv.org/abs/2509.03312
5. Zhang et al., *Detect Before You Attribute: Cascade Failure Attribution for Multi-Agent Systems* (DuoTrace), 2026. https://arxiv.org/abs/2608.29646
6. *Why Do Multi-Agent LLM Systems Fail?* (MAST), NeurIPS 2025. https://arxiv.org/abs/2503.13657
7. *From Flat Logs to Causal Graphs: Hierarchical Failure Attribution for LLM-based Multi-Agent Systems* (CHIEF), 2026. https://arxiv.org/abs/2602.23701
8. *Adaptive Influence Graphs for Failure Attribution in Multi-Agent Systems*, 2026. https://arxiv.org/html/2608.24361v1
9. *FALAT: Tracing Failures in LLM Agent Trajectories via Dependency-Guided Search*, 2026. https://arxiv.org/pdf/2606.00765
10. *StepFinder: A Temporal Semantic Framework for Failure Attribution in Multi-Agent Systems*, KDD 2026. https://arxiv.org/html/2606.03467v1
11. *Beyond LLM-Based Reasoning: Lightweight GNNs for Agent Failure Attribution*, 2026. https://arxiv.org/abs/2608.18575
12. *Where LLM Agents Fail and How They Can Learn From Failures* (AgentDebug), ICML 2026. https://arxiv.org/abs/2509.25370
13. *AgentDebugX: An Open-Source Toolkit for Failure Observability, Attribution, and Recovery in LLM Agents*, 2026. https://arxiv.org/abs/2607.18754
14. *Repair or Resample? Rethinking Failure Debugging in LLM Multi-Agent Systems*, 2026. https://arxiv.org/abs/2608.25920
15. Ong et al., *RouteLLM: Learning to Route LLMs with Preference Data*, 2024. https://arxiv.org/abs/2406.18665
16. Chen, Zaharia, Zou, *FrugalGPT*, 2023. https://arxiv.org/abs/2305.05176
