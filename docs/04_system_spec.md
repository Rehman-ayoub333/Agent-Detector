# 04 — System Specification (Phase 4)

**Date:** 6 Nov 2026 · **Status:** Decided (no approval loop; every choice is logged in `decisions.md`)
**Builds on:** `00_proposal_v2.md`, `02_validation.md`, `02a_overlap_check.md`, `03_data_spec.md` (v1.1)

---

## 1. Features (MoSCoW)

**The rule:** anything not needed for RQ1/RQ2 by the **March paper**, or for RQ3 plus a demo by **June**, is a Won't.

### MUST (paper-critical, finished by 26 Feb 2027)

| ID | Feature | Needed for |
|---|---|---|
| M1 | Loaders + parser for Who&When and Who&When Pro → common step schema (`03_data_spec.md` §3.7) | All |
| M2 | Week-1 data checks, GAIA-overlap removal, grouped and hashed splits | All |
| M3 | LLM client wrappers (Groq, ~~Gemini~~ **Anthropic**, DEC-064): JSON output, retries, **response cache**, **cost ledger with a $20 hard stop**, token-aware per-provider pacing (DEC-066) and the Message Batches transport the strong arm runs on (DEC-064) | All |
| M4 | Baselines: B0 position, B0r random, B1 rules, B2a cheap all-at-once, B2b strong all-at-once | RQ1, RQ2 |
| M5 | Step scorer (features + LightGBM ranker) with recall@k evaluation | RQ1 |
| M6 | Diagnoser with a filtered view (top-k steps + neighbours) for cheap and strong models (= B3 when the strong model is used) | RQ2 |
| M7 | Pre-router and cascade router, fitted on the router-fit set; offline τ sweep; oracle and random routers | RQ2 |
| M8 | Evaluation runner: metrics, bootstrap CIs, McNemar + Holm, results tables T1–T6, cost–accuracy figure | RQ1, RQ2 |
| M9 | Experiment configs + frozen run records (YAML config + git hash per run) | Reproducibility |

### SHOULD (June FYP)

| ID | Feature | Needed for |
|---|---|---|
| S1 | ResearchDesk app (HotpotQA, 3 agents, local tools) + fault injector F1–F7 + admissibility checks | RQ3, Test C |
| S2 | Fixer + re-run verifier (fix vs plain re-run, fault kept active) | RQ3 |
| S3 | Streamlit dashboard (6 pages, see `05_dashboard_design.md`) deployed on Streamlit Community Cloud | Demo |
| S4 | Upload-a-trace diagnosis in the dashboard (Who&When / WWP / our JSON format) | Demo |
| S5 | Failure-type output (6 families) and its confusion table on WWP | Paper extra |

### COULD (only if ahead of plan)

| ID | Feature |
|---|---|
| C1 | TraceElephant as Test D |
| C2 | Cascade with self-consistency (3 cheap samples agree?) as an extra router signal |
| C3 | Thin FastAPI layer (4 endpoints, `06_technical_spec.md` §5.3) |
| C4 | Langfuse/OpenTelemetry trace import |

### WON'T (this project)

These were cut on purpose:
- A new large dataset.
- LLM fine-tuning.
- The step-by-step LLM baseline as a run baseline (we quote published numbers instead).
- Separate Investigator agent.
- LangGraph, MLflow, Supabase/Postgres, Next.js/TypeScript frontend, Render.
- User accounts or authentication.
- Real-time monitoring.
- Single-agent production chatbots.
- Multi-modal (image/video) traces.
- TRAIL, Aegis, AgentErrorBench, SymFail.

---

## 2. ML step scorer (RQ1)

**Job:** for each step in a failed run, give a score for "this is the decisive error step". It makes **no LLM calls**, runs on a laptop CPU, and takes under 1 s per trace.

### 2.1 Label
- **Primary:** `y = 1` for the labelled decisive step, `0` for every other step in the run (one positive per run).
- Each run is a **query group**, so the model learns to *rank* steps **within a run**.

### 2.2 Input features (per step i in a run of length n)

| Group | Features |
|---|---|
| Position | `i`, `i/n`, `n`, `is_first`, `is_last`, `n − i` |
| Agent | `agent_changed` (vs previous step), `agent_step_share` (agent's share of the run), `agent_first_appearance`, `is_final_answer_agent`, `n_agents` |
| Kind | `is_tool_call`, `is_tool_result`, `is_message` |
| Text stats | char length, length ÷ run median, number count, has a question mark, hedging-word count ("maybe", "might", "assume", "unable"), negation count |
| Rules (B1 signals as features) | `tool_error_regex`, `empty_output`, `exact_duplicate_of_earlier_step` |
| Semantic (model2vec `potion-base-8M` embeddings) | cosine(step, task question); cosine(step, final step); cosine(step, previous step); novelty = 1 − max cosine to any earlier step; first 16 PCA components of the step embedding (PCA fit on the train split only) |

The ranking model gets about 45 features in total. No raw text goes into LightGBM.

### 2.3 Candidate models (simplest first)
1. **B0 position baseline:** always pick the step at the training-set's most common relative position. Also **B0r random**.
2. **Logistic regression** (pointwise, scaled features). This is the simple learned baseline.
3. **LightGBM `LGBMRanker`** (`objective="lambdarank"`, query = run). **This is the main scorer.**

Not used:
- **StepFinder-style BiLSTM:** only a fallback (DEC-031) if (3) misses the "good enough" bar.
- **Fine-tuned DeBERTa:** Won't.

### 2.4 Training setup
- **Train:** WWP train split. **Model selection** (hyper-parameters, early stopping): WWP val split.
- Small grid, 12 settings at most: `num_leaves ∈ {15, 31}`, `learning_rate ∈ {0.05, 0.1}`, `min_child_samples ∈ {10, 30}`, `n_estimators` up to 500 with early stopping on val NDCG@3.
- Fixed random seed. Runs on the laptop CPU, since about 30k step rows is small. Colab is not needed.
- **Never** sees Who&When or ResearchDesk.

### 2.5 Metrics
- **Recall@k** (is the true step in the top k?) for k = 1, 3, 5, and the **production width** `k_rel = max(2, ⌈0.10 × n_steps⌉)` (**DEC-067**, which replaced a fixed `k = 2` — and no DEC had ever set that 2; it was a measurement on the 6-step validation median, which is an order of magnitude shorter than a Who&When Hand-Crafted trace).
- **A length-only scorer is a mandatory row** in every scorer report, not an optional diagnostic (**DEC-068**): three length features alone reach **81.7%** at `k_rel` against the full ranker's **94.7%**. Reporting it is what stops the headline being read as semantic understanding when much of it is step length.
- **MRR.**
- **Agent recall@1:** the agent of the top-1 step equals the true agent (multi-agent traces only).
- All reported per test set, with bootstrap CIs.

### 2.6 "Good enough" (decided now)
The scorer is good enough to use as the routing signal if, on **WWP val**:
- recall@3 is **≥ 10 points above B0 position**, **and**
- a k exists with **recall@k ≥ 90%** and **k ≤ 40% of the median run length**. ~~This k is used for the filtered view.~~ **Changed by DEC-067:** the gate is unchanged, but the width actually used for the filtered view is **relative** — `k = max(2, ⌈0.10 × n_steps⌉)` — because a fixed k tuned on a 6-step median keeps only 8.3% of a 32-step Hand-Crafted trace. On validation it gives recall@k_rel **94.7% [93.2, 96.2]** while keeping 38.6% of a trace.

If not, apply DEC-031 (try a BiLSTM on Colab, max 1 week). If that also fails, the filtered view falls back to "first ⌈40%⌉ of steps + last step", and the paper reports the scorer as a negative RQ1 result. **RQ2 still runs.**

---

## 3. Router (RQ2)

### 3.1 Unit and arms
- **Routing unit:** one failed run.
- **Four stored "arms"** (each run once per trace, saved, then reused offline):

| Arm | Model | Input view |
|---|---|---|
| A1 = **B2a** | cheap (`openai/gpt-oss-20b`) | full log |
| A2 = **B2b** | strong (`claude-sonnet-5-5`, Batch API, DEC-064; was Gemini under DEC-012/046) | full log |
| A3 | cheap | filtered view (top-k + neighbours) |
| A4 = **B3** | strong | filtered view (DuoTrace-style: scorer filter → strong judge) |

### 3.2 Filtered view
Contents:
- the task;
- the agent list;
- step 1;
- the **top-k scored steps, each with ±1 neighbour** (`k` relative to the trace length, DEC-067);
- the final step.

Every other step is replaced by a line `… [m steps omitted: agents X, Y] …`. Steps keep their **original indices**, so the answer is always in original step numbers.

### 3.3 Router signals

| Signal | Pre-router | Cascade |
|---|---|---|
| Scorer softmax top-1 probability, margin (top1 − top2), entropy | ✅ | ✅ |
| Run length n, number of agents | ✅ | ✅ |
| Cheap answer step == scorer top-1? and \|cheap step − scorer top-1\| | — | ✅ |
| Cheap self-reported confidence (0–1) | — | ✅ |
| Cheap abstained / invalid JSON | — | ✅ (forces escalation) |

### 3.4 Decision rule
- **Escalation model:** L2-regularised logistic regression → **p̂ = P(cheap answer is step-exact correct)**.
  - Pre-router: trained on the signals marked for pre-router; target = "A3 correct".
  - Cascade: trained on all signals; target = "A3 correct".
- **Rule:** escalate to the strong model (A4) if **p̂ < τ**. Otherwise keep the cheap answer (A3).
- **The cost of one run:**
  - pre-router: cost(A3) if not escalated, otherwise cost(A4);
  - cascade: cost(A3) + cost(A4) if escalated, because the cheap call is always made.

### 3.5 Tuning τ
- Fit both escalation models on the **router-fit set** (100 WWP-val traces), using **5-fold cross-fitting** so every trace gets an out-of-fold p̂.
- **Sweep τ from 0 to 1 in steps of 0.01 offline** (no API calls). This gives the validation cost–accuracy curve.
- **Operating-point rule (fixed now):** pick the **smallest-cost τ whose val step accuracy ≥ 90% of A4's val step accuracy**. If none exists, pick τ at maximum (accuracy ÷ cost-ratio) and state that the target was missed.
- **Freeze τ** (Freeze gate, 31 Jan). Apply it **unchanged** to Tests A and B.

### 3.6 Reference routers (needed to interpret RQ2)
- **Oracle router:** escalate exactly when A3 is wrong. This is the upper bound.
- **Random router:** escalate a random X% of runs, matched to AD's escalation rate, averaged over 1,000 draws. If AD doesn't beat random-at-the-same-rate, routing adds nothing.
- **Stacking check:** the same routers built on the **full-log arms** (A1/A2) vs the **filtered arms** (A3/A4). This shows whether filter savings and router savings add up.

### 3.7 Trade-off to report
1. A **cost–accuracy curve** per test set: x = mean $ per run (list price, log scale), y = step-exact accuracy. Points: A1–A4, B0/B1, published B4 references (no cost), the AD-pre and AD-cascade curves with the frozen τ marked, and the oracle/random routers.
2. **Headline numbers:** % of strong-only (A2) cost, and accuracy difference vs A2 with a 95% bootstrap CI. Non-inferiority uses a −5 point margin (`03_data_spec.md` §8.1).

---

## 4. Agents

The v1 roles were Investigator, Diagnoser, Fixer and Re-run verifier. The v2 design (DEC-008) is: **Diagnoser** (LLM), **Fixer** (LLM, June), **Re-run verifier** (plain code, June). The Investigator is merged into the Diagnoser.

### 4.1 Diagnoser (LLM; cheap and strong use the same prompt)

**Input** (assembled by code):
```json
{
  "task": "string",
  "agents": ["string"],
  "view": "full | filtered",
  "steps_text": "[step 1] (Planner) ...\n[step 2] (Researcher) ...\n… [3 steps omitted: Researcher] …",
  "n_steps": 12
}
```

**Output** (JSON schema; strict mode on Groq; a schema-constrained tool on Anthropic — DEC-064, was Gemini's `response_schema`; always validated with Pydantic):
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["agent", "step", "failure_type", "confidence", "evidence_steps", "explanation", "abstain"],
  "properties": {
    "agent": {"type": ["string", "null"]},
    "step": {"type": ["integer", "null"]},
    "failure_type": {"type": "string", "enum": ["perception", "reasoning", "planning", "action", "verification", "coordination", "unknown"]},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "evidence_steps": {"type": "array", "items": {"type": "integer"}, "maxItems": 3},
    "explanation": {"type": "string", "maxLength": 400},
    "abstain": {"type": "boolean"}
  }
}
```

**Prompt strategy:**
- Zero-shot instruction plus **2 short few-shot examples taken only from the WWP train split**.
- The instruction defines "decisive error" exactly as the benchmarks do: *the earliest step whose correction would most likely have led to success*.
- It asks the model to name the agent and the step, pick one family, give a 0–1 confidence, and **abstain** if the log can't support an answer (the idea comes from TelemetrySuffBench).
- **No chain-of-thought text in the output.** ~~Gemini thinking is set to `low`~~ — **DEC-064:** on `claude-sonnet-5-5` thinking **cannot be turned off** (the Models API reports `thinking.types.disabled.supported = false`), so the closest setting to DEC-013's "low" is adaptive thinking at `effort: low`, which is what runs. Thinking tokens are billed inside `usage.output_tokens`. gpt-oss uses its default reasoning effort.
- **Without ground truth** (the correct final answer is not given), as in `03_data_spec.md` §1.
- The prompt is **frozen per arm** before that arm touches any test set (DEC-024). 🔒 **Done: prompt freeze v1, 13 Dec 2026 (DEC-069)**, tagged `prompt-freeze-v1`, with the output budgets, pacing, prompt cap and filter width frozen alongside the hashes and checked by `require_frozen()` before any spend.
- **Both arms see the same prompt, capped at 7,500 metered tokens** (DEC-065). The cap exists because of Groq's per-minute limit, but applying it to the cheap arm only would mean A1 and A2 were answering different questions and RQ2 would measure the prompt rather than the models. 37 of 184 Test A prompts are trimmed; every metric is therefore reported trimmed vs untrimmed as well as pooled.

**Tools:** none. It is a single call.

**Failure handling:**
1. Invalid JSON or a schema error → retry once with a "return only valid JSON matching the schema" reminder.
2. Still invalid → `abstain = true`, counted as **wrong**. In the cascade this forces escalation.
3. `step` outside 1..n → treated as invalid.
4. HTTP 429 or 5xx → back off (honouring `retry-after`), max 5 tries, then log it and skip the trace. Skipped traces are reported and must be under 1%, or the run is redone.
5. Budget guard → stop before the call if the projected cumulative paid spend is over $20.

### 4.2 Fixer (LLM, June, ResearchDesk only)

**Input:**
```json
{"diagnosis": "<Diagnoser output>", "agent_system_prompt": "string", "tool_specs": "string", "steps_text": "string (filtered view)"}
```

**Output:**
```json
{
  "type": "object", "additionalProperties": false,
  "required": ["target", "agent", "patch_text", "rationale"],
  "properties": {
    "target": {"type": "string", "enum": ["agent_prompt", "tool_guard"]},
    "agent": {"type": "string"},
    "patch_text": {"type": "string", "maxLength": 800},
    "rationale": {"type": "string", "maxLength": 400}
  }
}
```

- `agent_prompt` = extra instructions **appended** to that agent's system prompt.
- `tool_guard` = one of a fixed menu of guards that code can switch on:
  - "cross-check a fact with a second search";
  - "re-read the source paragraph before answering";
  - "the hand-off must quote the evidence sentence";
  - "stop repeating identical searches".

  With a fixed menu, fixes are applied by code, which is safe and reproducible. The Fixer can't write arbitrary code.
- **The Fixer never sees the fault type or the injected step metadata** (DEC-027).
- **Model:** cheap (gpt-oss-20b). Strong only if June budget allows (Could).

### 4.3 Re-run verifier (code, not an LLM; June)
Following the Repair-or-Resample protocol ([arXiv 2608.25920](https://arxiv.org/abs/2608.25920)):
1. Replay the cached prefix up to the **diagnosed** step − 1.
2. **Keep the fault active.** The injection hook is still on.
3. **Fix arm:** apply the patch and run 3×.
4. **Control arm:** no patch, run 3× from the same point (plain resample).
5. **Regression check:** apply the patch to **2 clean seed tasks**, 1 run each. The fix must not break them.

**Output per trace:** `{fix_pass: 0–3, control_pass: 0–3, regressions: 0–2}`.

**RQ3 metrics:** fix success = share of traces with fix_pass ≥ 2 vs the same for control. Paired test: exact McNemar on traces (fix ≥ 2 vs control ≥ 2) and a Wilcoxon test on the pass counts.

---

## 5. Failure-type taxonomy

We use the **6 families from Who&When Pro** as the Diagnoser's output labels, because WWP gives family labels we can score. MAST's 14 modes and our fault types map onto these families:

| Family | Meaning (plain English) | MAST modes ([MAST](https://arxiv.org/abs/2503.13657)) | Our injected faults |
|---|---|---|---|
| **perception** | Misread or got wrong input (tool result, document, observation) | — (MAST has no tool-output mode) | F1 corrupted evidence |
| **reasoning** | Wrong inference from correct inputs; made-up fact | FM-2.6 reasoning–action mismatch (partly) | F5 ignored input |
| **planning** | Wrong plan or sub-goal; derailed from the task | FM-1.1 disobey task spec, FM-2.3 task derailment, FM-1.5 unaware of termination | F3 plan drift |
| **action** | Wrong tool, wrong arguments, repeated or looping actions | FM-1.3 step repetition, FM-2.6 (action side) | F4 reasoning–action mismatch, F7 loop |
| **verification** | Checking was missing, too early, or wrong | FM-3.1 premature termination, FM-3.2 no/incomplete verification, FM-3.3 incorrect verification | F6 incorrect verification |
| **coordination** | Hand-off and communication problems between agents | FM-1.2 disobey role, FM-1.4 loss of history, FM-2.1 conversation reset, FM-2.2 no clarification, FM-2.4 withholding info, FM-2.5 ignored other agent's input | F2 dropped context |

- The exact mapping of WWP's 18 mode **codes** (e.g. `A.4`, `R.1`, `V.2`) to families is taken from their appendix during Milestone 1. The code prefixes suggest A = action, R = reasoning, V = verification, but **this must be confirmed in M1**.
- **Type accuracy is a secondary metric, on WWP only.** Who&When has no type labels.

---

## 6. Evaluation protocol

### 6.1 Metrics
- Agent accuracy.
- Step accuracy: exact, ±1, ±3.
- Scorer recall@k and MRR.
- Family accuracy (WWP only).
- $ per run at list price (computed; DEC-014).
- % of runs escalated.
- Latency per run (median, p90).
- Invalid or abstain rate.

All accuracy and cost numbers come with 95% bootstrap CIs.

### 6.2 Systems
| ID | System |
|---|---|
| B0 / B0r | Position / random |
| B1 | Rules: first step with a tool error, otherwise the first exact duplicate, otherwise B0 |
| B2a (A1) | Cheap, full log |
| B2b (A2) | Strong, full log |
| B3 (A4) | Scorer filter + strong judge (DuoTrace-style) |
| A3 | Scorer filter + cheap judge |
| **AD-pre** | Pre-router over A3/A4 |
| **AD-cascade** | Cascade over A3/A4 |
| Oracle / Random | Reference routers |
| B4 | Published numbers (Who&When table in `02_validation.md`), not re-run, no cost column |

### 6.3 Ablations (all offline, so free)
1. **Router signals:** scorer-only vs LLM-confidence-only vs both (cascade).
2. **Full-log arms vs filtered arms** (the stacking check).
3. **k:** chosen k vs k/2 vs 2k. **Needs extra LLM runs**, so only on the 100-trace router-fit set, and only for the cheap arm.
4. **With vs without ground truth:** one extra B2b run on Who&When only if the budget allows — **DEC-064: there is no strong-model free tier**, so this is a paid batch (~$2.87 at Test A's size) and needs the Anthropic credit to cover it.

### 6.4 Number of runs
- Cheap arms (A1, A3): **3 seeds** on every set.
- Strong arms (A2, A4): **1 run**.
- Scorer: deterministic (fixed seed).
- Router: deterministic given the stored answers.

### 6.5 Statistics
As in `03_data_spec.md` §8.1: bootstrap CIs, exact McNemar + Holm, the non-inferiority margin of −5 points, and cost CIs.

### 6.6 Exact paper tables (with placeholders, no numbers yet)

**T1 — Datasets.** Rows: Who&When-AG, Who&When-HC, WWP-train, WWP-val, router-fit, WWP-test sample. Columns: #runs, multi-agent %, median steps, median tokens, label position (mean step / n).

**T2 — Scorer (RQ1).** Rows: B0, B0r, B1, LogReg, LGBMRanker. Column groups: Who&When-AG, Who&When-HC, WWP-test. Each group: R@1, R@3, R@5, MRR, with CIs.

**T3 — Main results (RQ2).** Rows: B0, B1, B2a, B2b, A3, B3, AD-pre, AD-cascade, Oracle, Random@rate, B4 refs. Column groups per test set: Agent acc, Step acc, ±1, $/run, % strong calls.

**T4 — Headline.** Rows: AD-pre and AD-cascade on each test set and pooled. Columns: cost as % of B2b [CI], Δ step acc vs B2b [CI], McNemar p (Holm), non-inferior? (Y/N).

**T5 — Ablations.** Rows: signal sets, full vs filtered arms, k variants. Columns: step acc and $/run on the pooled test.

**T6 — Shift analysis.** Scorer R@3 on WWP-test vs Who&When, the 5-fold Who&When reference model, and label-position distributions.

**F1 — Figure:** cost–accuracy curves (one panel per test set).

**F2 — Figure:** escalation rate vs τ (val vs test, to show calibration shift).

**June report only:** T7 Test C results; **T8 RQ3** (rows = fault types F1–F7 + total; columns = n, fix success %, control success %, Δ [CI], McNemar p, regressions).
