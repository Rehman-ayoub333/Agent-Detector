# 02a — Overlap Check Before Phase 3

**Date:** 6 Nov 2026 · **Why this file exists:** you asked me to verify DuoTrace and check four more papers before we lock the research question.

---

## 1. DuoTrace: verified

- **Exact paper:** *"Detect Before You Attribute: Cascade Failure Attribution for Multi-Agent Systems"*, Zhang, Wang, Sun, Pei, Sun, Xie, Li. arXiv **2608.29646**, v1 submitted **30 Aug 2026**. It is the only version and is not peer-reviewed.
  - Abstract: https://arxiv.org/abs/2608.29646
  - Full text: https://arxiv.org/html/2608.29646
- The method is spelled **DUOTRACE** in the paper. "DuoTrace" and "Detect Before You Attribute" are the **same paper**, not two papers.

### What it actually does (from the full HTML text)
- A **VAE anomaly filter** (Tree-LSTM encoder plus semantic and structural node features) scores every step.
- The filter keeps the **top-N% of steps** and hands only those to an LLM attribution method. That method is either direct prompting or ECHO/CORRECT on a Qwen3.5-plus backbone. DeepSeek-R1, Claude-Sonnet-4 and GPT-5 are also tested.
- **Savings:**
  - Tokens drop 41% (ECHO: 3.96M → 2.34M) and 76% (Qwen3.5-plus: 2.12M → 0.50M).
  - Time drops 60–64%.
- **Accuracy:** CORRECT goes from 62.5 → 69.1 agent and 41.9 → 49.0 step.

### Does it do cheap-first / escalate routing with a cost-vs-accuracy curve?

| Question | Answer from the paper |
|---|---|
| Routes between a cheap and a strong LLM? | **No.** It always uses one judge. Routing is only mentioned in related work. |
| Escalates based on confidence? | **No.** |
| Cost-vs-accuracy curve or Pareto plot? | **No.** Fig. 4 plots *accuracy vs % of steps kept* (best at 20–25%). Fig. 3 plots tokens and time *with vs without* the filter. Cost is never plotted against accuracy. |
| Future work on model selection or routing? | **No.** The limitations section doesn't mention it. |

**Honest conclusion:** the title says "cascade", but it means *detector → judge*, not *cheap model → strong model*. **Our routing question is still open.** DuoTrace does show that a cheap filter in front of the LLM is a good idea, so we must include it as a baseline (already decided: X7). We also need to describe our scorer + router as **complementary**:
- the filter cuts **tokens per call**;
- the router cuts **expensive calls**.

---

## 2. Quick overlap check on four more papers

| Paper | What it is | Routing between models? | Cost-vs-accuracy? | Overlap with us |
|---|---|---|---|---|
| **StepFinder** (KDD '26, arXiv v1 2 Jun 2026) — https://arxiv.org/html/2606.03467v1 | Trained step scorer: Qwen3 embeddings + BiLSTM + agent-aware attention + MLP. No text generation at inference. About 79% faster than the fastest LLM method. Tested on Who&When | No | Speed only | 🟠 A strong, trained *scorer*. That is fine for us: our scorer is the **signal**, not the claim. StepFinder can be a stronger scorer option if ours is weak |
| **FALAT** — https://arxiv.org/pdf/2606.00765 | LLM search over typed step dependencies (keeps top-3 candidates, then checks locally). Best Who&When step: 46.0 Alg-Gen / 29.1 Hand-Crafted. Tests 3 backbones **separately** (GPT-5.4-Mini, DeepSeek V3.2, MiniMax 2.5) | No | No (no token counts reported) | 🟡 Accuracy method. More reference numbers for us |
| **CatchBench** (work-in-progress preprint) — https://arxiv.org/pdf/2608.22808 | Asks *when* a failure can be caught: before a run, during it, or after it. 1,162 runs including 126 Who&When Alg-Gen runs. 72 methods, including 11 LLM judges | No | No | 🟢 Useful for us in two ways. (1) On Who&When localisation, **small models (Mistral-Small, Nova-Micro) don't beat a position baseline**, and GPT-5.5 leads at Top-1 0.452. So a *cheap-only* system really is weak, and routing matters. (2) Their own **injected-fault data failed their admissibility tests**. This confirms risk C4: injected faults can leak labels |
| **TelemetrySuffBench** — https://arxiv.org/pdf/2608.07899 | Is telemetry *enough* to find the failure origin? 312 traces (216 faulty) + 216 holdout. Frontier models only. Also studies **abstention** (saying "I can't tell") | No | Reports total cost (~$2,400 to reproduce), but no curve | 🟢 Two useful ideas. (1) If decision content is removed from the trace, origin-step accuracy drops to 0, so our parser must keep reasoning and tool arguments. (2) Their "abstain" is close to our "escalate". We cite it and borrow the idea of an **abstention option** in the cheap model's output |

---

## 3. What is still left for us (updated, honest)

1. **Model-level routing for attribution.** Decide between a cheap and a strong LLM per failed run, either before any call (pre-router) or after the cheap model's answer (cascade). **None of the papers we checked does this.**
2. **A cost–accuracy Pareto curve** for attribution, with token-priced cost. It covers: cheap-only, strong-only, DuoTrace-style filtering, our routers, and **filter + router combined**. None of these papers plots this; Who&When Pro plots single models only.
3. **Showing the two savings stack:** the filter makes each call cheaper, and the router makes fewer calls expensive. Whether they **add up** or **cancel out** is a clear, testable question.
4. **(June report only)** Fix verification against a re-run control, on our own app.

**Risk that remains:** this area moves very fast. More than ten of the papers we found came out between May and Oct 2026. Someone could publish routing for attribution before March.
- **Mitigation:** (a) put an early arXiv preprint up right after the March draft; (b) re-run this overlap search on **1 Feb 2027** (it's in the plan).
- If someone publishes it first, our paper becomes a **replication + "filter + router stacking" study**. That is still fine for MS applications.

**Recommendation:** no change to the Phase 2 decisions. Continue.
