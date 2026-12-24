# Prior work on few-label router calibration, and on structural baselines

> **Searched 24 December 2026, BEFORE the learning curve was computed and before anything was
> called new.** This is the check DEC-092 exists to force: three novelty claims in an earlier draft
> were false, and the rule now is that the search happens first and its result is written down even
> when it is inconvenient. **$0, metadata and abstracts only — no dataset was downloaded.**

## 1. The question asked

Does published work already measure **how many labelled natural failures a router or a scorer
needs** — the curve, not just a single operating point?

## 2. What the search found

| work | what it does | bearing on our Task 4 |
|---|---|---|
| **UCCI — Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing** ([2605.18796](https://arxiv.org/abs/2605.18796)) | Formulates cascade routing as expected-cost minimisation under an accuracy constraint; proves threshold policies on calibrated error probabilities are cost-optimal under three stated assumptions; **states an O(n^−1/3) sample-complexity rate for expected calibration error under isotonic calibration**. | **This is the closest prior work and it settles the general question.** The label-efficiency of calibrating a router threshold is already characterised, with a rate. It does **not** publish the 10/20/50/100 curve itself, and not for failure attribution, but **"how many labels does a router threshold need" is not an open question** and we must not present it as one. |
| **Is Escalation Worth It? On the Depth of LLM Cascades** ([2605.06350](https://arxiv.org/abs/2605.06350)) | When escalation pays at all, as a function of cascade depth. | Frames the break-even question our `r* = 1 − cheap/strong` already uses. |
| **CORDIAL — Calibrating Ordinal LLM Outputs from Few Labels** ([2609.29807](https://arxiv.org/abs/2609.29807)) | Reports that **20 labels** can match methods needing 28–54 (logit stack) or 79–132 (Dirichlet). | Direct evidence that the interesting region is **tens** of labels, which is why 0/10/20/50/100 is the right grid — but the grid is a sensible choice, not a contribution. |
| **AutoMix** | Few-shot self-verification as the cascade gate, no fine-tuning. | A gate that needs no labels at all already exists. Our 0-label point is the comparison, not the novelty. |
| **SOAP — Agentic Failure Attribution Without Step-Level Labels** ([2610.13105](https://arxiv.org/abs/2610.13105)) | Scores steps against a spectral reference built on **unlabelled** failure trajectories; needs no step-level training labels. Notes that **few labelled trajectories are overfitted** when only a few are available. | **The nearest work in our own task.** It makes the label-free end of our curve a published baseline we do not beat, and it anticipates the overfitting we expect to see at 10–20 labels. |
| **Structural Baselines Matter for Agent Failure Detection and Attribution** ([2610.16661](https://arxiv.org/abs/2610.16661)) | **"A rule that always names the last step is correct 67% to 96% of the time here, without reading the run at all."** | **Acted on.** Our comparison set was always-first, longest-step, length-only and chance. **`always-last` is added to scorer v3's baselines** — the code already had it (`baselines/cue_controls.py: always_last_rankings`) and leaving it out would have been the convenient omission. |
| **Same Question, Different Fault** ([2612.30344](https://arxiv.org/abs/2612.30344)) | 339 **matched pairs** from Who&When Pro: the same question and actor sequence with the fault injected at **different positions**. Gemma/DeepSeek/GLM locate single injections at 73.8 / 70.4 / 54.8%, both injections in a pair at 56.6 / 49.3 / 29.8%. | Close to PROPOSED DEC-093's design and must be cited there. **It does not do what DEC-093 does**: both members of its pair are *injected*: it varies fault **position**, not fault **origin**, so planted-vs-natural on a matched question remains untouched. |
| **Who&When Pro** ([2607.09996](https://arxiv.org/abs/2607.09996)) | 12,326 traces over 26 benchmarks, golden labels for agent, step and failure mode, built by a **warm-started error-injection pipeline**. | A far larger labelled source than Who&When — and injection-built, so it inherits exactly the planted-fault limitation our transfer finding is about. |

## 3. What this means for Task 4, stated before the numbers exist

* **The learning curve is a measurement on our own system, not a contribution.** UCCI already gives
  the rate for router-threshold calibration and CORDIAL already locates the few-label regime. The
  curve is worth computing because **nobody has reported it for failure attribution with natural
  labels on our pipeline**, which is a much narrower claim and the only one the evidence supports.
* **No "first", "no published study" or "to our knowledge" may attach to it.** DEC-092's blocked
  phrases apply, and `check_paper_consistency.py` enforces them.
* **`always-last` joins the baseline set** for scorer v3 and for the learning curve, because
  2610.16661 shows it is the strongest structural rule and omitting it would flatter us.
* **The 0-label point is not an empty baseline**: SOAP and AutoMix are label-free methods that
  already work, so "0 labels" means *our* unlabelled fallback, not the state of the art.
