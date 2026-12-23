# Is TraceElephant usable as a fresh natural-error test set?

> **POST-HOC, EXPLORATORY, NOT PRE-REGISTERED.** A feasibility check, not a result. No model was scored on TraceElephant, no raw data was committed, and no API call was made ($0). Only the 220 `trace_metadata.json` files were read, by HTTP range request against the published archive's central directory (~1.5 MB instead of 596 MB).

## Verdict: **NO — not as a *fresh* test set**

**135 of 220 TraceElephant traces (61%) ask a question that appears VERBATIM in Who&When Test A** — not merely similar, the same normalised string. Conversely **100 of the 142 distinct Who&When Test A questions reappear in TraceElephant.** It is largely a *re-annotation of the same tasks by different runs*, not an independent benchmark. The detail is in §4; §5 says what is still usable.

## 1. Licence

**CC BY 4.0**, confirmed from the Hugging Face dataset card metadata (`TraceElephant/TraceElephant`, `license: cc-by-4.0`, public). Attribution is required; redistribution and derivative use are permitted. **Compatible** with this project's use (03 §2 already records it as CC BY 4.0) and with how Who&When Pro is already handled.

## 2. Size and composition

**220 annotated failed traces**, which matches the 220 that 03 §2 records.

| family (archive directory) | traces |
|---|---:|
| `magentic-runs-gaia` | 74 |
| `captain-runs-gaia` | 73 |
| `swe-agent-runs-swe-bench` | 44 |
| `magentic-runs-assistant-bench` | 17 |
| `captain-runs-assistantbench` | 12 |

| `system_name` | traces |
|---|---:|
| magentic-one | 91 |
| captain-agent | 85 |
| swe-agent | 44 |

## 3. Label format and step numbering

* **`mistake_agent` present on 220 of 220** traces and **`mistake_step` present on 220**, of which **218 are plain integers**. The label shape is therefore *(responsible agent, decisive step)* — the same shape this project scores (04 §4.1), not a span or a category.
* Each trace also carries `step_records.json` (the trace itself), `task_id`, `task_instruction` and a free-text `mistake_reason`.
* **Step numbering is a 1-based integer into that trace's own step list**, which is the same convention as Who&When and unlike Who&When Pro's six framework-specific encodings (DEC-053). **No new label-parsing work would be needed.**
* ⚠️ The annotation agreement reported by the authors is **α = 0.72 (agent) / 0.64 (step)** (03 §2). That is moderate: a step-exact score on this set carries real label noise, and it should be reported with that caveat rather than as a clean ceiling.

## 4. Overlap with Who&When — the question that decides it

Measured as **TF-IDF cosine between question texts** against the **142 distinct Who&When (Test A) questions**, the same instrument that excluded 23 WWP runs for GAIA overlap (`gaia_overlap_cosine_ge_0.95`). Thresholds kept identical: **≥ 0.95 = overlap**, **0.90–0.95 = review**.

| group | traces | cosine ≥ 0.95 | 0.90–0.95 | median best match | max |
|---|---:|---:|---:|---:|---:|
| all TraceElephant | 220 | 135 | 0 | 1.000 | 1.000 |
| GAIA families only | 147 | 107 | 0 | 1.000 | 1.000 |

**The structural risk, stated plainly even where the numbers are reassuring.** TraceElephant and Who&When share **two agent systems** (Captain-Agent, Magentic-One) **and one benchmark** (GAIA). Who&When's Algorithm-Generated split is Captain-Agent and its Hand-Crafted split is Magentic-One, and TraceElephant has `captain-runs-gaia` (73) and `magentic-runs-gaia` (74). So the two datasets are **not independent draws**: same task source, same agent frameworks, different runs and different annotation. That makes TraceElephant a good *second natural-error set* and a poor test of whether the finding generalises to a different **kind** of agent system.

## 5. Answer

**No - TraceElephant cannot serve as a fresh natural-error test set, because 135 of its 220 traces (61%) ask a question that is already in Who&When Test A, word for word.** Scoring on it as-is would re-measure tasks this project has already opened and report the result as independent confirmation, which it would not be. The licence, the label shape and the step numbering are all fine - freshness is the one requirement it fails, and it is the requirement that mattered.

**What is actually left, and it is not nothing.**

* **85 traces carry a question that does NOT appear in Who&When Test A.** By family: `captain-runs-gaia` 17, `magentic-runs-assistant-bench` 1, `magentic-runs-gaia` 23, `swe-agent-runs-swe-bench` 44.
* Of those, **41 are question-answering traces** (GAIA / AssistantBench); the rest are SWE-Bench code-repair traces, a different task shape that the frozen prompt was never designed for and that would need its own condition.
* **A 41-trace fresh subset is small** - narrower than Test B's 120 - so it could detect only large differences. Worth running as a *confirmatory* check of section 5.7's transfer finding; not worth presenting as a second independent benchmark.

**Three conditions if the fresh subset is ever used.**

1. **Exclude the overlapping traces by question before anything is scored**, using the normalised-string test above rather than cosine alone, and record the excluded list in the repository the way the GAIA overlap exclusions already are.
2. **Pre-register it in a DEC before a single label is read** - splits, metrics and success criterion fixed in advance, exactly as Test A and Test B were. An extra set scored casually after the fact would undo the thing that makes these results checkable.
3. **Report the label noise.** The authors' agreement is **alpha = 0.72 (agent) / 0.64 (step)**, so step-exact accuracy carries real annotation noise; the agent label is the firmer of the two.

**Worth flagging beyond this project:** the overlap is not documented on either dataset card. A study that evaluated on Who&When and then 'validated' on TraceElephant would be reusing most of the same questions without knowing it.

**Cost:** nothing was run and nothing is proposed to run. Scoring both arms over the 41 fresh question-answering traces would be roughly a third of Test A, well inside the **$12.18** left of the $20 cap - but it needs a DEC first.
