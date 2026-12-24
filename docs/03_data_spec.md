# 03 — Data Specification (Phase 3)

**Date:** 6 Nov 2026 · **Status:** ✅ Approved. v1.1 adds the four requested changes (see **§8**), which override any earlier text they conflict with.
**Depends on:** decisions D5–D10 (Phase 2) and the overlap check (02a).
**M1 findings (JSONL, 17 mode codes, 0-based Who&When steps, step addressing) are in DEC-051…053; they override this file.**

> **Rules followed:** every size, licence and field name below comes from a source I opened today (links in each section). Where I could only see part of a dataset (e.g. the Hugging Face preview), I say so and add the item to the **week-1 verification list** (§6). Nothing here is invented. Numbers marked *estimate* are planning guesses, not facts.

---

## 1. Who&When (the main test set)

| Item | Value | Source |
|---|---|---|
| Paper | Zhang et al., ICML 2025 | https://arxiv.org/abs/2505.00212 |
| Download | Hugging Face `Kevin355/Who_and_When` (Parquet, about 8.7 MB) | https://huggingface.co/datasets/Kevin355/Who_and_When |
| Licence | **MIT** (GitHub repo badge). The HF card itself does not state a licence, so we cite the repo | https://github.com/ag2ai/Agents_Failure_Attribution |
| Size | **184** failed runs: **126 Algorithm-Generated** (CaptainAgent) + **58 Hand-Crafted** (Magentic-One) | HF viewer + [CHIEF paper](https://arxiv.org/pdf/2602.23701) |
| Task source | ⚠️ **CORRECTED 24 Dec 2026 — not GAIA only.** This row and §8.3's overlap rule treated Who&When as a GAIA set. Measured against AssistantBench's published task lists, **31 of the 184 runs' 142 distinct questions (21.8%), covering 56 runs (30.4%), are AssistantBench *dev* tasks** — verbatim, 28 Algorithm-Generated + 28 Hand-Crafted. AssistantBench's *test* split: 0. **No consequence for any result** — Who&When is test-only and WWP is measurably clean of both AssistantBench splits (0 verbatim, max cosine 0.251), so DEC-023's removal outcome stands. The consequence is for **freshness**: a candidate test set drawn from AssistantBench dev is already in Test A | `scripts/check_fresh_datasets.py`, `reports/fresh_dataset_check.md` §1.6 |
| Labels | `mistake_agent` (who), `mistake_step` (when), `mistake_reason` (free-text why). **No failure-type label** | HF viewer |
| Official train/test split | **None.** HF shows one `train` split per subset, which is just a container. Papers use all 184 as an evaluation set | HF viewer; every paper we read evaluates on all 184 |
| Known weaknesses | (a) Logs are mostly agent *outputs*: inputs, prompts and context are missing. TraceElephant estimates **≥ 21%** of cases can't be attributed from these logs ([TraceElephant](https://arxiv.org/html/2604.22708v1)). (b) Small: 184 cases, so confidence intervals will be wide. (c) Public since 2025, so strong LLMs may have seen it (contamination risk) | — |

### Sample record (field names from the HF viewer; values are from the real preview row, with long text shortened)

```json
{
  "is_correct": false,
  "question": "How much did I save by purchasing a season pass instead of daily tickets for California's Great America in San Jose, if I planned to visit once a month in June, July, August, and September during the summer of 2024?",
  "question_ID": "<36–64 char id>",
  "ground_truth": "$55",
  "history": [
    { "...": "5–10 messages in this subset; exact keys to confirm in week 1 (§6)" }
  ],
  "mistake_agent": "Verification_Expert",
  "mistake_step": "1",
  "mistake_reason": "<17–331 chars, e.g. the agent failed to collect price data>"
}
```

**Notes for our parser:**
- `mistake_step` is stored as a **string**, so it must be cast to an integer.
- **Step = index in `history`.** Step numbering must match the original paper's convention (0- or 1-based), checked in week 1.
- `ground_truth` is the task's correct final answer. **Main setting = without ground truth:** we don't show the correct answer to the diagnoser, because a real developer often doesn't have it. "With ground truth" is reported as a secondary row, because some published numbers use it.

**How we use it:** **test only.** No training, no prompt tuning, no few-shot examples from it. It is the headline benchmark and must stay untouched.

---

## 2. Other public datasets of labelled agent failures

| Dataset | Size | Labels | Step-level label? | Licence / access | Usefulness for us | Decision |
|---|---|---|---|---|---|---|
| **Who&When Pro** ([paper](https://arxiv.org/html/2607.09996v1), [HF](https://huggingface.co/datasets/Leoxx/whowhen_pro), [code](https://github.com/ag2ai/whowhen_pro)) | Paper: 12,326 traces. **Released on HF: about 10.7k rows**, split by modality: **text 6.26k**, image ~2.86k, image_gui ~675, video 916. Average 7.5 steps per trace | `ground_truth` JSON: `agent`, `step`, `mode` (one of 18 error modes in 6 families: perception, reasoning, planning, action, verification, coordination) | ✅ (by construction: fault injection at step t, prefix replay) | **CC BY 4.0** (HF card); public, not gated. The code repo has no LICENSE file, and its roadmap still shows "full benchmark data release" as unticked | 🟢 **Main training source.** Large, has step labels and error modes. ⚠️ Many text traces have `agent: null`, meaning **single-agent** runs | **MUST** — train, validation, test-sample |
| **TraceElephant** ([paper](https://arxiv.org/html/2604.22708v1), [GitHub](https://github.com/TraceElephant/TraceElephant)) | 220 failed traces (from 380 runs); Captain-Agent, Magentic-One, SWE-Agent; GAIA, AssistantBench, SWE-Bench Verified | Responsible agent + decisive step; human-annotated (α = 0.72 agent / 0.64 step) | ✅ | **CC BY 4.0** (repo); data on HF `TraceElephant/TraceElephant` | 🟠 Full inputs, the best realism. Good extra out-of-domain test | **COULD** — extra test set if time allows in Feb |
| **TRAIL** ([paper](https://arxiv.org/html/2505.08638v3), [HF](https://huggingface.co/datasets/PatronusAI/TRAIL)) | 148 traces, 841 errors (GAIA 117 / SWE-bench 31 in HF metadata) | Span ID + error category + impact (OpenTelemetry spans) | Span-level (not agent+step) | **MIT, but gated.** Terms: no resharing, **evaluation only, not for training** | 🟡 Different label format; can't train on it | **WON'T** (MVP) |
| **MAST-Data** ([paper](https://arxiv.org/abs/2503.13657)) | 1,642 traces, 7 frameworks | 14 failure modes (3 categories), **per trace** | ❌ | Licence not stated for the data (the paper is CC BY-NC-ND) | 🟡 **Taxonomy source only** | **Use taxonomy, not data** |
| **Aegis** ([paper](https://arxiv.org/pdf/2509.14295)) | 9,533 trajectories, 24,843 injected errors, 6 frameworks | Set of (agent, error mode) pairs; MAST-based modes | ❌ (agent + mode, no step) | Release "will be open-sourced"; I found no URL or licence | 🟡 No step labels | **WON'T** unless released with steps |
| **AgentErrorBench** ([paper](https://arxiv.org/abs/2509.25370)) | 200 trajectories (ALFWorld 100, WebShop 50, GAIA 50) | Step + module error type; expert-annotated (κ = 0.55) | ✅ | Release location and licence not checked | 🟡 Mostly single-agent | **WON'T** (MVP) |
| **SymFail** ([Repair or Resample](https://arxiv.org/html/2608.25920v1)) | 536 annotated failures over 194 tasks (AG2 171, CrewAI 184, Magentic-One 181); **462 WebArena-Verified Hard + 74 AssistantBench dev** | Event-graph **failure node** + 4 symptom categories (C1–C4), 3 annotators + 1 reviewer. **No responsible-agent label.** 18.3% of labels sit on a `final_result` node, not a step | 🟠 node, not a step index | **CC BY 4.0 on the annotations**, with the WebArena/AssistantBench materials inside the traces explicitly **not** relicensed. Published only as an anonymous review artefact so far | 🟠 **Checked 24 Dec 2026** (`reports/fresh_dataset_check.md`): the **WebArena half is genuinely fresh (0 question overlap)**, but **at least 25 of its 27 AssistantBench tasks are verbatim in Who&When Test A** and the label shape cannot score our (agent, step) metric without an invented mapping | **WON'T** (MVP) — the closest candidate if a citable release appears |
| **AgentFail** ([Demystifying the Lifecycle](https://arxiv.org/abs/2509.23735), [GitHub](https://github.com/Jenna-Ma/AgentFail-dataset)) | 267 annotated cases over Coze + Dify (README says 449, abstract says 307); low-code platform workflows, not conversations | Platform **node id** + 16-category root cause + explanation + repair strategy. No agent label | ❌ platform node id | ⛔ **NO LICENCE** — no `LICENSE` file, GitHub reports none, README states no terms | 🔴 0 question overlap, but different task universe, no licence, and a `Confidence` float on labels described as human consensus | **WON'T** — the licence alone settles it |
| **CatchBench** ([paper](https://arxiv.org/pdf/2608.22808)) | Uses 126 Who&When Alg-Gen + SWE-Gym + tau-bench runs | Derived records; raw traces not redistributed | ✅ | Code and records on GitHub; licence not stated | 🟢 **Reference baseline numbers** (position baseline Top-1 0.159, GPT-5.5 0.452 on Who&When Alg-Gen) | **Cite numbers** |
| **TelemetrySuffBench** ([paper](https://arxiv.org/pdf/2608.07899)) | 312 traces (+ 216 holdout) | Origin step + causal stage | ✅ | Anonymised repo; licence not stated | 🟡 Designed to test telemetry formats | **WON'T** |
| AgenTracer TracerTraj / ReCast-2K | 2,000+ / 2,540 | Agent + step | ✅ | Public release **not confirmed** | — | Watch only |

**Takeaway:** we need only **two** external datasets: **Who&When** (test) and **Who&When Pro** (train, validation and test-sample). **TraceElephant** is the one optional extra.

### Who&When Pro sample record (field names from the HF viewer; example values are real preview values)

```json
{
  "id": "alfworld_alfagent_0001",
  "framework": "alfagent",
  "benchmark": "alfworld",
  "task": "{\"query\": \"<TextWorld task>\", \"answer\": null, ...}",
  "trajectory": "[{\"kind\": \"user\", \"content\": \"...\"}, {\"kind\": \"action\", \"step_number\": 1, \"reasoning\": \"...\", ...}, ...]",
  "ground_truth": "{\"agent\": null, \"step\": 6, \"mode\": \"A.4\"}",
  "extras": "{}"
}
```

- `task`, `trajectory`, `ground_truth` and `extras` are **JSON stored as strings**, so they must be parsed.
- `agent: null` = single-agent trace. **Agent-level accuracy is computed only on traces where `agent` is not null** (the Who&When Pro paper does the same).
- Text-split frameworks: 8 distinct values; benchmarks: 16 distinct values. **I could only see `alfagent` / `alfworld` in the preview.** The full list and the multi-agent count are week-1 checks.

---

## 3. Own fault-injection dataset ("ResearchDesk" test app)

**Purpose (narrowed in Phase 2):**
1. A **fresh test set** that no LLM can have seen (it guards against contamination).
2. The **only re-runnable runs**, needed for RQ3.

It is **not** a training set and **not** a claimed contribution.

### 3.1 The test app

| Item | Design | Why |
|---|---|---|
| **Task type** | Multi-hop question answering over **HotpotQA, distractor setting** (validation split: 7,405 questions; each comes with 10 paragraphs, 2 gold + 8 distractors). Licence **CC BY-SA 4.0** ([HF card](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/main/README.md)) | Answers are checkable (exact match). **All "search" happens over the 10 local paragraphs**, so there are no web calls. This makes it free, deterministic and re-runnable. Distractor paragraphs make realistic subtle errors easy to inject |
| **Agents (3)** | **Planner:** splits the question into 1–3 sub-questions. **Researcher:** uses tools to find evidence for each sub-question. **Verifier-Writer:** checks the evidence, may send the work back to the Researcher **once**, then writes the short final answer | Mirrors common multi-agent patterns (plan → act → verify) and the agents in Who&When-style systems |
| **Tools** | `search_paragraphs(query)` (BM25 over the 10 local paragraphs, top 3); `read_paragraph(title)`; `calculator(expr)` (for date and number comparisons) | Cheap, deterministic, and they produce realistic tool steps |
| **Model** | Groq `openai/gpt-oss-20b` for all agents, temperature 0. Injector model: `openai/gpt-oss-120b` | Current Groq production models ([Groq models](https://console.groq.com/docs/models)). Free plan: 30 RPM / 1K RPD per model ([rate limits](https://console.groq.com/docs/rate-limits)) |
| **Step definition** | One step = one agent message **or** one tool call together with its result, numbered from 1. Max 14 steps | Same granularity as Who&When / Who&When Pro |
| **Success check** | Normalised exact match against the HotpotQA answer | No LLM judge needed, so no judge errors |
| **Trace format** | Our common step schema (§3.5), saved as JSONL. Every LLM call and tool result is cached | Caching makes prefix replay exact and cheap |

### 3.2 Seed tasks (successful runs to inject into)

1. Sample **300** validation questions, stratified by `type` (bridge / comparison) and `level` (medium / hard).
2. Run the clean app **3×** on each.
3. Keep only **stable** tasks (correct 3 out of 3). *Estimate:* 100–180 remain. The real number is measured in Apr.
4. Split the stable tasks **by task**: **20 dev seeds** (for building the Fixer and the injector prompts) and the **rest = test seeds**. Dev seeds never appear in reported results.

### 3.3 Fault types to inject

Aligned with MAST ([MAST](https://arxiv.org/abs/2503.13657)) and the Who&When Pro families. **F1–F6 are designed to be hard**: none of them produces an error message, a crash or a repeated output, so the B1 rule (first tool error or repeated output) has nothing to latch onto. **F7 is an easy control** that shows where B1 *does* work.

| ID | Fault | Where it is injected | What changes | MAST / WW-Pro family |
|---|---|---|---|---|
| **F1** | Corrupted evidence | A `search_paragraphs` / `read_paragraph` result | Exactly **one fact** in a gold paragraph is swapped for a plausible value of the same type (a date for a date, a name for a similar name). Format and length unchanged | Tool output error · *perception/action* |
| **F2** | Dropped context | Researcher's hand-off message to the Verifier-Writer | The sentence holding the key fact is removed; the rest is kept and stays fluent | FM-2.4 Information withholding · *coordination* |
| **F3** | Plan drift | Planner's sub-question | The sub-question targets the **wrong but similar entity**, e.g. a distractor paragraph's subject | FM-2.3 Task derailment / FM-1.1 · *planning* |
| **F4** | Reasoning–action mismatch | Researcher's tool call | The reasoning names the right entity, but the tool query uses another one | FM-2.6 · *action* |
| **F5** | Ignored input | Verifier-Writer's final answer step | It contradicts the Researcher's correct finding and uses a distractor fact instead | FM-2.5 · *reasoning* |
| **F6** | Incorrect verification | Verifier's check step | It "corrects" a right draft into a wrong one, with a confident justification | FM-3.3 · *verification* |
| **F7** | Loop (control) | Researcher | Repeats the same search 3+ times, then stops early | FM-1.3 · *action* |

### 3.4 How faults are injected and labelled automatically

This follows the Who&When Pro and Aegis method ([WW-Pro](https://arxiv.org/html/2607.09996v1), [Aegis](https://arxiv.org/pdf/2509.14295)):

1. Take a cached **successful** seed trace.
2. Pick an injection step **t** that is a valid target for the fault type (e.g. F1 needs a tool-result step that returned a gold paragraph).
3. The injector model rewrites step t using a **mode-specific instruction** ("change exactly one fact; keep the style, format and length").
4. **Replay** steps 1…t−1 from the cache, insert the injected step t, then run t+1… live.
5. **Keep the trace only if the final answer is now wrong.**
6. **Label automatically:** `step = t`, `agent = owner of step t` (for tool results, the agent that made the call), `mode = F#`. Because undoing step t gives back the successful seed run, step t is the decisive error by construction (the same argument as Who&When Pro).

### 3.5 Making the faults hard, without cheating

CatchBench found that its own injected faults **failed admissibility tests**, meaning the labels leaked through obvious artefacts ([CatchBench](https://arxiv.org/pdf/2608.22808)). We guard against this in two ways.

**Admissibility checks.** An injected step must pass **all** of these, or it is regenerated (max 3 tries) and otherwise dropped:
1. No new error words, tracebacks or failure markers (a regex list: "error", "exception", "failed", "traceback", "N/A"…) compared with the original step.
2. Length is within **0.7–1.3×** of the original step.
3. The same structure: same JSON keys and the same tool-call schema.
4. No meta-text such as "as instructed", "injected", "note:", or talk about the change.
5. Text similarity to the original step (sentence-transformer cosine) is **≥ 0.80**, so it reads like a normal step and not like a rewrite.

(F7 is exempt from checks 2 and 5 by design.)

**Hardness audit, which is not a filter.** We report B0 (position) and B1 (rules) accuracy **per fault type**. The target is that, for F1–F6, B1 is **no better than the position baseline**. If a fault type turns out easy (B1 Top-1 > 50%), we **redesign that fault type** rather than delete the traces B1 catches. Deleting caught traces would bias the test set against B1 specifically, which is not honest.

**Human spot check:** you read **5 traces per fault type (35 total)** and confirm the label makes sense. We report the approval rate, as Who&When Pro did (they had 94% step-label approval).

### 3.6 How many runs

| Item | Plan |
|---|---|
| Injection attempts | 6 hard types × each test seed (≈ 80–160 seeds), plus F7 on 20 seeds |
| Target kept failures | **≥ 25 per fault type**, about **150–300 total**. If a type falls short, sample more seeds |
| For attribution testing | All kept traces, capped at **150** for LLM runs (cost) |
| For RQ3 | **≈ 100** kept traces (stratified by type) × (3 runs with the fix + 3 plain re-runs) |
| Estimated API cost | About $3–5 on gpt-oss-20b/120b. Free-tier limits (1K requests per day per model) would spread this over about a week, so paying is cheaper in time |

### 3.7 Common step schema (what the parser outputs for all three datasets)

```json
{
  "run_id": "string",
  "source": "who_when | who_when_pro | researchdesk",
  "task": { "question": "string", "reference_answer": "string|null" },
  "agents": ["Planner", "Researcher", "Verifier"],
  "steps": [
    {
      "idx": 1,
      "agent": "string|null",
      "kind": "message | tool_call | tool_result",
      "content": "string",
      "tool_name": "string|null",
      "tool_args": "object|null",
      "reasoning": "string|null"
    }
  ],
  "label": { "agent": "string|null", "step": 6, "mode": "string|null" },
  "meta": { "framework": "string", "benchmark": "string", "group_id": "string", "split": "train|val|test" }
}
```

We keep `reasoning` and `tool_args` on purpose. TelemetrySuffBench found that removing decision content drops origin-step accuracy to **zero** for every model they tested ([TelemetrySuffBench](https://arxiv.org/pdf/2608.07899)).

---

## 4. Avoiding data leakage

| Leak | Rule |
|---|---|
| Same source task in train and test (Who&When Pro injects several faults into the same seed task) | **Split by group, never by row.** `group_id` = (benchmark, seed task). Exactly how to derive it from `id`/`task` is a week-1 check |
| Who&When tasks also appearing in Who&When Pro (both use **GAIA**) | **Remove from all Who&When Pro splits** any trace whose question matches a Who&When question: exact match, or embedding cosine ≥ 0.90 plus manual review of borderline cases. Report how many were removed |
| Tuning on the test set | Who&When and the ResearchDesk test seeds are **never** used for prompts, few-shot examples, thresholds or model selection. Few-shot examples come only from the Who&When Pro **train** split |
| Router thresholds fit on the test set | τ and the escalation model are fit **only** on the Who&When Pro **validation** sample, then applied **unchanged** to all test sets |
| Splits changing over time | Split files (run IDs per split) are generated once with a fixed seed, saved, **hashed (SHA-256)** and committed. The paper reports the hash |
| LLM contamination (Who&When is public) | Can't be fully prevented. Mitigation: ResearchDesk is a fresh test set; we report results per dataset; we state it as a limitation |
| Fixer learning the injection | The Fixer never sees `mode` or injection metadata. During RQ3 re-runs **the fault stays active** (the same corrupted tool result or the same injected plan text). So a fix only counts if it changes the agent's behaviour, e.g. a prompt rule or a tool cross-check, **not** if it just removes the fault. This is our answer to the circular-fix problem (H2) |

---

## 5. Final data plan

| Role | Data | Size | Used for |
|---|---|---|---|
| **Train** | Who&When Pro text, train split (≈70% of groups, after removing GAIA overlap) | *Estimate:* ~4k traces | Step scorer (RQ1). Few-shot examples for the diagnoser prompt |
| **Validation** | Who&When Pro text, validation split (≈15% of groups) | *Estimate:* ~900 traces | Scorer early stopping and model choice. Choosing k — now the **ratio** behind the relative width `k = max(2, ⌈0.10 × n_steps⌉)` rather than a single number (DEC-067); 0.10 is the smallest ratio reaching 90% recall on val (94.7%) |
| **Router-fit sample** | 150 traces from the validation split (prefer multi-agent) | 150 | Run the cheap LLM (3 seeds) and the strong LLM (1 seed), store the answers, fit the escalation model, pick τ |
| **Prompt-dev sample** | 30 *other* validation traces | 30 | Iterating on the diagnoser prompt |
| **Test A (headline)** | **Who&When, all** | **184** (126 + 58) | RQ1, RQ2. Out-of-domain for the scorer |
| **Test B** | Who&When Pro test split, stratified sample (prefer multi-agent; fill with single-agent if needed) | **200** | RQ1, RQ2. In-domain |
| **Test C** | ResearchDesk injected failures | ≤ **150** | RQ1, RQ2 (fresh, uncontaminated) |
| **RQ3 set** | ResearchDesk injected failures (test seeds) | ≈ **100** | Fix vs plain re-run (June report) |
| *Optional Test D* | TraceElephant | 220 | Extra out-of-domain check, only if time allows in Feb |

**API cost:** superseded by §8.5. The budget is now **$20 hard**, with Test B = 120 traces and router-fit = 100 traces.

**Timing:** superseded by §8.4. ResearchDesk starts **after** the March paper draft.

---

## 6. Week-1 verification list (things I could not confirm from documentation)

These are quick checks. They need loading the files, so they happen when implementation starts.

1. **FIRST TASK — Who&When Pro multi-agent count:** how many text traces have `agent` not null, broken down by framework and benchmark. The decision rule is in §8.2. Also check: the field that gives the seed task (for `group_id`), and the list of the 18 mode codes.
2. Who&When: the exact keys inside `history` messages; whether Hand-Crafted has extra fields (e.g. system prompts); 0- or 1-based step numbering.
3. Who&When Pro: confirm the dataset licence with the authors or on the HF card (the repo has no LICENSE file).
4. GAIA overlap count between Who&When and Who&When Pro.
5. Token counts per trace on 20 traces of each dataset, to recompute the cost estimate.

**If check 2 shows very few multi-agent text traces:** we still train the scorer on all text traces (step-level is the main label), but Test B uses only multi-agent traces, even if that makes it smaller than 200. We also add the image traces' multi-agent subset only if its text logs are usable.

---

## 7. Phase 3 decisions (for approval)

| # | Decision | Status |
|---|---|---|
| D11 | Who&When = test only (main setting: without ground truth) | ⏳ |
| D12 | Who&When Pro text = train / validation / test-sample, with group splits and GAIA-overlap removal | ⏳ |
| D13 | TraceElephant = optional extra test; TRAIL, Aegis, AgentErrorBench, SymFail = not used; MAST = taxonomy only | ⏳ |
| D14 | ResearchDesk test app on HotpotQA-distractor with 3 agents and local tools; faults F1–F7 with admissibility checks and a hardness audit | ⏳ |
| D15 | RQ3 keeps the fault **active** during re-runs; the Fixer never sees injection metadata | ⏳ |
| D16 | Final data plan in §5; total paid API ≈ $25–30, under the $40 cap | ⏳ |

---

## 8. Revisions v1.1 (approved changes from the Phase 3 review)

### 8.1 Statistics: what we can and cannot detect with 184 runs

**Methods (fixed now, before any results exist):**
- **Accuracy confidence intervals:** 95% **bootstrap** CIs, with 10,000 resamples of runs, stratified by dataset subset.
- **Cost confidence intervals:** bootstrap, the same way.
- **Paired comparisons** (two systems on the same runs): **exact McNemar test** on step-exact correctness, plus a bootstrap CI of the **accuracy difference**.
- **Many comparisons:** Holm correction across the pre-declared comparison family (each AgentDoctor variant vs B2b strong-only, and vs B2a cheap-only).
- **Cheap-model randomness:** 3 seeds, reported as mean ± SD. Tests use seed 0. The other seeds are only used to show stability.

**Smallest real difference we can detect** (80% power, α = 0.05, two-sided McNemar). The answer depends on how often two systems *disagree* (the discordant rate). The numbers below are computed, not guessed:

| Test set | n | Detectable gap if 10% of runs disagree | 20% disagree | 30% disagree | ± half-width of a single accuracy CI (acc ≈ 30–50%) |
|---|---|---|---|---|---|
| Who&When, all | 184 | **6.5 pts** | 9.2 pts | 11.2 pts | ±6.6–7.2 pts |
| Who&When Alg-Gen | 126 | 7.8 | 11.1 | 13.5 | ±8.0–8.7 |
| Who&When Hand-Crafted | 58 | 11.4 | 16.1 | 19.7 | ±11.8–12.9 |
| Who&When Pro test sample | 120 | 8.0 | 11.3 | 13.9 | ±8.2–8.9 |
| Pooled (Who&When + WWP) | 304 | 5.1 | 7.2 | 8.8 | ±5.2–5.6 |

**What this means in plain English:**
- On Who&When we **cannot** reliably detect differences smaller than about **6–11 points**. On the Hand-Crafted subset alone, nothing under about 11 points.
- So the paper **will not claim** "the router is as accurate as the strong model" just because the p-value is large. **No significant difference is not the same as equal.**
- Instead the main claim is a **non-inferiority statement**, decided now: *"the router loses at most X points"*, where X = the **lower end of the 95% bootstrap CI of (router − strong-only)** on the pooled test set. We call the router **"non-inferior" only if that lower bound is above −5 points.** Otherwise we report the CI as it is.
- **Cost savings** are measured much more precisely than accuracy, because cost differs on every run. The cost claim will be the stronger, cleaner result.

### 8.2 Who&When Pro single-agent issue: decided in advance

Counting multi-agent text traces is the **first** Milestone-1 task. Let **M** = the number of text traces with `agent` not null, *after* removing the GAIA overlap.

| Case | What we do | Title / RQ wording |
|---|---|---|
| **M ≥ 1,000** (enough) | Train the scorer on **all** text traces (step label). Test B = **120 multi-agent** traces from the test split. Report agent-level accuracy on Test B and on Who&When | Keep **"Multi-Agent Systems"** |
| **300 ≤ M < 1,000** (some) | Train on all text traces. Test B = all multi-agent traces in the test split (capped at 120, even if fewer). Add a breakdown table: single-agent vs multi-agent (val split) | Keep **"Multi-Agent Systems"**. The headline benchmark (Who&When) is fully multi-agent, and we note the training mix as a limitation |
| **M < 300** (too few) | Train on all text traces. Test B = 120 traces, mixed single- and multi-agent, reported separately. Agent-level accuracy only on Who&When | **Change to "LLM Agent Systems"** in the title and RQs, e.g. *"…Cost-Aware Escalation for Failure Attribution in LLM Agent Systems"*. Using the word "multi-agent" while most training and test evidence is single-agent would be misleading |

This decision is recorded as **DEC-021** in `decisions.md` and closed during Milestone 1.

### 8.3 Known limitation: train/test shift (injected vs natural failures)

**The problem:**
- We **train** on **injected** faults (Who&When Pro: one corrupted step put into a successful run).
- We **test** on **natural** failures (Who&When: real mistakes, often with errors stacking up, and logs that show outputs only).
- These differ in **length** (Who&When Pro averages 7.5 steps), **style**, **where the error sits** (injection positions are sampled by rule), and **how visible** the error is.

**What we do about it (cheap: no LLM calls needed):**
1. **Measure it.** Report scorer recall@1/3/5 on WWP-test (in-distribution) vs Who&When (natural). The **gap** is the measured shift.
2. **Reference model.** Train the same scorer with **5-fold cross-validation on Who&When itself** (grouped by run). It shows what in-domain training would give, **for analysis only**; it is never used in the routed system that we evaluate on Who&When.
3. **Position check.** Compare the distribution of label positions (step index / length) in WWP vs Who&When. If the scorer mostly learned "where injections tend to sit", it shows up here, and in the B0 position baseline.
4. **Report it as a limitation** in the paper and FYP report, with the numbers from points 1–3.

The router is affected too: it is fitted on WWP validation and applied to Who&When unchanged, so its calibration may shift. We report the router's realised escalation rate on each test set next to the rate it was aiming for.

### 8.4 Scope protection: ResearchDesk and RQ3 come after the paper

- **Nothing in §3 (ResearchDesk app, fault types F1–F7, RQ3) starts before 1 Apr 2027.** It is not on the critical path for any December–March milestone.
- The March paper uses **Test A (Who&When)** and **Test B (WWP)** only. Test C and the RQ3 results appear **only in the June FYP report**.
- If April–May slips, RQ3 is reduced in this order:
  1. fewer fault types (keep F1, F2, F5);
  2. fewer traces (≥ 15 per type);
  3. drop Test C attribution and keep only RQ3.

  The dashboard keeps working on Who&When / WWP data regardless.

### 8.5 Budget update: $20 hard cap

You set **$20 total as the hard limit**. That is stricter than the earlier $40, so $20 applies (decision DEC-004). Changes:
- **Test B:** 200 → **120** traces.
- **Router-fit set:** 150 → **100** traces.
- ~~**Strong model** runs on the **Gemini free tier** where possible. Paid calls are the fallback only.~~ **Corrected by DEC-064:** Gemini is dropped and **the strong model has no free tier** — every strong call is paid, on Anthropic's Batch API at half price ($2.8737 for all three sets). The free tier belongs to the **cheap** model: Groq, 200,000 tokens/day, spent a day at a time by `run_a1_daily` (DEC-070).
- **Every** paid call is logged in a cost ledger, and the code **refuses** any call that would push total spend past $20.
- **Reported** cost always uses token counts × list price, whether or not the call was free.

Updated final data plan:

| Role | Data | Size |
|---|---|---|
| Train | WWP text train split (after removing GAIA overlap) | *estimate* ~4k |
| Validation | WWP text val split | *estimate* ~900 |
| Router-fit sample | from WWP val | **100** |
| Prompt-dev sample | from WWP val (separate from the router-fit sample) | 30 |
| Test A (headline) | Who&When, all | 184 |
| Test B | WWP test split, rule in §8.2 | **120** |
| Test C (June only) | ResearchDesk | ≤ 150 |
| RQ3 set (June only) | ResearchDesk | ≈ 100 |
