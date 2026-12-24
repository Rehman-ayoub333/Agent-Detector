# Novelty re-check, 24 December 2026 — routing, cascades, gating and escalation in failure attribution

> **Verdict: one paper breaks three of our claims, and they are withdrawn (DEC-092).** The rest of
> the window is clear. **Metadata and published text only — no model was scored and no API call was
> made ($0).** This supplements the scheduled 1 February 2027 re-check (DEC-042); it does not
> replace it.

**Window searched:** 1 August 2026 → 24 December 2026. **Sources:** arXiv (listing and full text)
and the ACL Anthology. **Terms:** routing, cascade, gating, escalation, deferral, cost-aware,
cheap/strong judge, each crossed with failure attribution, root-cause attribution, agent debugging
and multi-agent.

---

## 1. The paper that breaks our claims

**arXiv:2612.08485** — *"When Should the Judge Be Asked? Gating LLM Judges in Rule-Based Root-Cause
Attribution for Agent Failures"*, Naveen Babu Narayanan Nair and Navanith Naveen Babu Nair, 5
December 2026, preprint. **Read in full, not from the abstract.**

It holds a rule-based debugging engine (*Tracedown*, their own open-source tool) and an LLM judge
fixed and compares **nine policies for when to consult the judge** on **184 failed Who&When runs** —
the same set as our Test A — plus 499 tau-bench and 106 TraceElephant runs. It calls itself "a
cost-and-trust study, not a new method".

| what it reports | where | effect on our claims |
|---|---|---|
| exploratory **cheap-judge → strong-judge cascade** on Who&When (Haiku 5.5 / Gemini 3.5 Flash-Lite escalating to Sonnet 5.5 on disagreement with the rules' step) | §5.5.5 | ⛔ breaks *"no published study routes between a cheap and a strong judge for failure attribution"* |
| selection by rule score, log length, **random**, or an oracle, **at equal call budgets** | §5.5.4 | ⛔ breaks *"first … reported against a random-escalation control"* |
| *"the default τ = 0.8 was set as a constant when the judge was first added to Tracedown (30 October 2026), before any judge results existed"* | §3.3 | ⛔ breaks *"first … frozen before the test sets are opened"* |
| cost per diagnosis in USD and USD per extra correct step, for the **gate** | §5.4, Table 7 | ⛔ breaks *"none reports accuracy per dollar for this task"* |

**Headline numbers, as they report them.** Asking the judge only when the rules are unsure (66 of
126 algorithm-generated runs) doubles exact-step accuracy on that subset, **21.4% → 42.9% at 0.52
calls per run**, but lifts the hand-crafted subset only **19.0% → 24.1%**. Asking every time adds
2.4–4.0 points for 1.9× the calls, not significant after correction. On tau-bench the rules alone
reach **73.6%** and the judge never exceeds them. On TraceElephant the gate lifts step accuracy
**8.5% → 24.9%**.

**Where it stops, in its own words.** *"We could not price the cheap judges, so we compare calls."*
*"We could not verify a price for Haiku 5.5, so we state cascade costs in calls only."* Its cascade
is therefore reported in call counts: on the algorithm-generated subset the Gemini cascade is right
on **56–59 of 126** runs for 90 Sonnet + 126 Gemini calls against the gate's 66 Sonnet calls, and
the Haiku cascade on **52–54** for 63 Sonnet + 126 Haiku calls. Each cheap judge ran once, so it
reports no interval and no test for them. Its evaluation is on **naturally occurring failures**;
Who&When Pro's injected faults appear only in its related work.

### What is left of our difference, and only this

1. **A learned policy, not a constant.** Nine signals, a logistic model with 5-fold cross-fitted
   probabilities, a threshold selected by a stated rule on a calibration set and hash-frozen with
   its coefficients — against a constant on a rule score plus a disagreement trigger. *(Note what
   this is **not**: a claim to having fixed a threshold first. Their §3.3 did that too.)*
2. **Both models priced**, in dollars at dated list prices. This is the difference that matters
   most, because it is what makes a cost–accuracy curve possible at all.
3. **Planted and natural errors.** Ours produces an in-domain/out-of-domain contrast; theirs is
   natural-only.

**It also corroborates us.** Its conclusion — that the gate's benefit may track **log length**
rather than the rule score, and that "builders should test a gate on labeled failures first" — is
close to our §5.2 and §5.3. Two independent studies reaching the same negative conclusion is
stronger evidence than either alone, and we would rather say that than defend a priority claim.

---

## 2. Everything else in the window, and why it does not break a claim

| paper | what it is | verdict |
|---|---|---|
| **arXiv:2608.29646** *Cascade Failure Attribution for Multi-Agent Systems* (DuoTrace) | "Cascade" = **cascading failures**, not a cost cascade. A detect-before-attribute pipeline with VAE anomaly detection; +11.2 / +7.7 points agent / step accuracy on Who&When | 🟢 **no conflict** — reports no dollar cost and no cost–accuracy trade-off |
| **arXiv:2611.33022** *RecordRoute: Auditing Agent Failures with Localization-Guided Diagnosis* | Despite the name, no model routing: comparative localisation plus local diagnosis over word and character features | 🟢 **no conflict** — single tier, no cost metric |
| **arXiv:2609.32917** *Planner-as-Router* | Plan-time model routing for multi-agent **workflows**; cuts cost 44% against all-frontier for 2.9 points | 🟢 **different task** — routing while *running* agents, not diagnosing them (same category as TACIT-Switch, already cited) |
| **arXiv:2611.34112** *Not Every Input Needs Everything* | Meta-analysis of 2,289 studies unifying expert gating, cascades and agent orchestration; notes 85% of routing reports ablate or randomise the router | 🟢 **no conflict**, and **supports** our matched-control practice |
| **arXiv:2611.20417** *When the Cheapest Feasible Router Fails* | Auditing routing policies **before deployment** against service commitments | 🟢 **no conflict** — pre-deployment selection, not attribution, and explicitly not runtime monitoring |
| **arXiv:2610.01535** *False Floors: LLM Safety Routing Evaluations Break Under Distribution Shift* | Safety routing evaluations degrade out of distribution (harm 0.003–0.030 → 0.045–0.113) | 🟢 **no conflict**, and the **closest analogue to our transfer finding** in a different domain |
| **TRIAGE** (AACL-IJCNLP 2026) | Cost-aware cascade of **stages** (suspicion scoring → structural impact → replay), ~$0.09/trace | 🟡 already cited as [19]; cascades stages, not models |
| **TACIT-Switch** (arXiv:2608.27911) | Cost-aware escalation for agents **executing** tasks | 🟡 already cited as [27] |
| **CoLFA**, **SIRCA**, **ASCon**, **AgentRx**, **FAMA**, **SynDebug**, **AgenticRAG-FP** | Attribution methods; single-tier or accuracy-only | 🟢 **no conflict** on routing; CoLFA already cited as [18] for its token reporting |

---

## 3. What was changed as a result

* **`docs/decisions.md`: DEC-092**, which narrows G1 and **leaves the original wording untouched**
  so what we believed and when stays checkable.
* **`docs/paper/submission.md`**: §1.1 rewritten, **new §1.2 "The closest prior work, and what is
  left of our difference"**, contributions renumbered to §1.3 and contribution 1 reworded.
* **`docs/paper/draft.md`**: abstract, §1 introduction, §1.1 (G1), §1.2 contribution 1, the "to our
  knowledge" caveat paragraph, and a **new §2.8** describing [34] in full.
* **`README.md`**: a dated correction banner at the top.
* **`docs/paper/references.bib`**: [34] added, with the three breaking sections recorded in its
  `note` field.
* **`scripts/check_paper_consistency.py`**: four new retraction patterns, so the withdrawn phrases
  **fail the build** if they return. Verified by reintroducing one and watching it fail.

**Not changed:** anything under `reports/`. Those are dated records of what was true when they were
written, and back-dating them would destroy the thing that makes them worth keeping.

---

## 4. Honest limits of this sweep

* It is a **search on one date**, by keyword, over two indexes. It is not proof that nothing else
  exists, and the paper it found appeared **three weeks** before the draft it falsified — which is
  the argument for the 1 February re-check rather than against it.
* Full text was read for arXiv:2612.08485 only. The others were assessed from abstracts and listing
  metadata, which is enough to rule out a *cost-aware cheap-to-strong* claim but not enough to rule
  out every overlap in method.
* Non-English venues, workshop proceedings not indexed by the ACL Anthology, and anything behind a
  paywall were not reached.
