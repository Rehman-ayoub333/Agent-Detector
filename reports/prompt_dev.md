# Prompt iteration (M2 part 2)

Re-ran on 2026-12-17 14:43 UTC with DEC-064 to DEC-067 in place.

**No prompt was frozen and `prompts/diagnoser_v0.md` was not edited.** Every change between the M1 pilot and this run is infrastructure, not prompt text:

* **DEC-061** — output budgets (cheap 800 → 2000, strong 800 → 1600), retries 5 → 8, backoff ceiling 60 → 120 s.
* **DEC-064** — the strong arm is now `claude-sonnet-5-5` on the Anthropic **Message Batches API** (Gemini dropped: 20 requests/day free, $30 prepay paid). Adaptive thinking at `effort: low`, the closest setting to DEC-013's `low`.
* **DEC-065** — prompts are capped at 7,500 provider-metered tokens and trimmed, **identically for both arms**, so A1 and A2 answer the same question (RQ2).
* **DEC-066** — Groq pacing is token-aware (8,000 TPM) instead of a fixed 2.0 s gap.
* **DEC-067** — the steps protected from trimming are the scorer's top-k at the relative width `k = max(2, ceil(0.10 x n_steps))`.

## 1. Results on the 30 prompt-dev traces

| arm | model | runs | step exact | agent | trimmed | invalid/abstain vs the 5% ceiling |
|---|---|---:|---|---|---:|---|
| A1 | `openai/gpt-oss-20b` | 30 | 66.7 [50.0, 83.3] | 73.3 [56.7, 90.0] | 2 | 0% — under DEC-034's 5% ceiling |
| A2 | `claude-sonnet-5-5` | 30 | 80.0 [63.3, 93.3] | 86.7 [73.3, 96.7] | 2 | 0% — under DEC-034's 5% ceiling |

Percentages are **point estimate [95% bootstrap CI]**, 10,000 resamples of runs, seed 42 (DEC-025). Agent accuracy is over multi-agent runs only. An abstain counts as wrong (DEC-034).


**Mandatory baselines on the same 30 traces** (DEC-068's principle: never quote an LLM number without the model-free one beside it):

| baseline | step exact | agent |
|---|---|---|
| B0 last-step prior | 23.3 [10.0, 40.0] | 36.7 [20.0, 53.3] |
| B0r random step | 10.0 [0.0, 23.3] | 30.0 [13.3, 46.7] |
| B1 heuristic | 26.7 [10.0, 43.3] | 40.0 [23.3, 56.7] |

Read from the `predictions` table on the same split and the same labels. The scorer's **length-only** baseline — the one DEC-068 names explicitly — is in `reports/scorer_v1.md` §1.

## 1a. Batch behaviour (DEC-064)

| arm | batch id(s) | turnaround | fallbacks to the standard API |
|---|---|---:|---:|
| A2 | `msgbatch_012gp4yaCrmqwf1XQFnPddA9` | 199 s | 0 |

Turnaround is wall-clock from submit to the batch ending. The Batches API promises under 24 h and allows up to that, so a turnaround in minutes is the normal case and not something to plan around — the 184-trace Test A run is the one that matters, and it is a single batch rather than 184 paced calls.

## 1a-leak. The `is_injected` marker on prompt-dev (DEC-072)

DEC-072 requires every affected metric to be reported twice, on all runs and on leak-free runs only. **No metric in this report is affected: all 30 prompt-dev traces are leak-free** (`runs.leak_marker = 0`), so there is no second column to print and the numbers below stand as they are. The check is recorded rather than assumed — re-run it with `agentdoctor leak-scan`. The two frameworks that carry the marker, `debate` and `dylan`, are never multi-agent in Who&When Pro, which is why they cannot reach this sample, Test B or the calibration set (router-fit).

† **"Leak-free" means free of the `is_injected` / `is_replayed` marker only.** A second, weaker leak is known and **not** covered by `runs.leak_marker`: the trace harness writes *"Repetitive loop: repeating …"* into the observation text, so those runs are counted as leak-free above — **5 of 839 decisive leak-free validation steps (0.6%) against 0 of 5,453 others, and both test sets are unaffected** (`reports/rq1_surface_cues.md`). Scheduled for the M4 leak-free refit (Q-N), flagged rather than changed here.

## 1b. Trimmed against untrimmed prompts (DEC-065)

The same metrics, split by whether that run's prompt had to be trimmed to the token cap. A trimmed prompt had context removed, so it is a different question from an untrimmed one; keeping the two apart is what makes it possible to see whether the trim costs accuracy. The split comes from the `trimmed` flag the ledger stored at call time.

| arm | subset | runs | step exact | step +/-1 | step +/-3 | agent | abstain |
|---|---|---:|---|---|---|---|---|
| A1 | all | 30 | 66.7 [50.0, 83.3] | 80.0 [63.3, 93.3] | 86.7 [73.3, 96.7] | 73.3 [56.7, 90.0] | 0.0 [0.0, 0.0] |
| A1 | trimmed | 2 | 50.0 [0.0, 100.0] | 50.0 [0.0, 100.0] | 50.0 [0.0, 100.0] | 50.0 [0.0, 100.0] | 0.0 [0.0, 0.0] |
| A1 | not trimmed | 28 | 67.9 [50.0, 85.7] | 82.1 [67.9, 96.4] | 89.3 [78.6, 100.0] | 75.0 [57.1, 89.3] | 0.0 [0.0, 0.0] |
| A2 | all | 30 | 80.0 [63.3, 93.3] | 90.0 [76.7, 100.0] | 96.7 [90.0, 100.0] | 86.7 [73.3, 96.7] | 0.0 [0.0, 0.0] |
| A2 | trimmed | 2 | 50.0 [0.0, 100.0] | 50.0 [0.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| A2 | not trimmed | 28 | 82.1 [67.9, 96.4] | 92.9 [82.1, 100.0] | 96.4 [89.3, 100.0] | 85.7 [71.4, 96.4] | 0.0 [0.0, 0.0] |

- **A1:** 2 trimmed against 28 untrimmed; step-exact 50.0 [0.0, 100.0] against 67.9 [50.0, 85.7], a difference of -17.9 points. **2 runs cannot measure an effect of that size** — the confidence intervals overlap almost completely — so read this as a check that trimming did not break anything obvious, not as evidence that it is free.
- **A2:** 2 trimmed against 28 untrimmed; step-exact 50.0 [0.0, 100.0] against 82.1 [67.9, 96.4], a difference of -32.1 points. **2 runs cannot measure an effect of that size** — the confidence intervals overlap almost completely — so read this as a check that trimming did not break anything obvious, not as evidence that it is free.

The honest version of this question needs Test A, where 37 of 184 prompts (20%) are trimmed. That run is a test set, so under DEC-060 its metrics stay uncomputed until after the escalation-policy freeze.

## 2. Call outcomes by error type

| arm | calls | `error_413` | `ok` |
|---|---:|---:|---:|
| A1 | 32 | 2 | 30 |
| A2 | 30 | 0 | 30 |

### Compared with the M1 pilot

| arm | pilot invalid/abstain | now |
|---|---|---|
| A1 | 6/30 = 20% | 0/30 = 0% |
| A2 | 5/10 = 50% | 0/30 = 0% |

DEC-034 caps the invalid rate at 5% before the prompt freeze. **Both arms are now at 0%.** The `error_413` rows in the table above are *historical*: the ledger keeps every call ever made under this purpose, and those two predate DEC-065's prompt cap. Both of the traces that produced them succeed in this run.

## 3. Tokens, latency and cost

| arm | ok calls | input (median/mean) | output (median/mean) | thinking | latency ms (median) | list $ | paid $ |
|---|---:|---|---|---:|---:|---:|---:|
| A1 | 30 | 3,464 / 4,048 | 356 / 412 | 0 | 27,088 | 0.0251 | 0.0251 |
| A2 | 30 | 5,127 / 6,057 | 148 / 148 | 0 | 0 | 0.2040 | 0.2040 |
| **total** | | | | | | **0.2291** | **0.2291** |

Spent **$0.2291** of the **$1.00** `promptdev` cap (DEC-062). **Nothing is free any more:** DEC-064 dropped Gemini and the Anthropic API has no free tier, so the strong arm's paid cost equals its list price. A2's calls are priced at the **batch** list price ($1.00 / $5.00 per MTok, half the standard rate), which is what DEC-014 reports for a call that came back through a batch.

## 4. Failure analysis

- **A1: 2x `error_413`.** Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01m9jsapmce0brk5zrnjnz0afz` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8809, please reduce your message size and try again. Need more tokens? Upgrade to Dev 
- **A2: clean.** All 30 calls returned valid JSON, so the 0 abstains that remain are the model's own judgement, not infrastructure failures.

Provider error text seen for A1:

- `Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01m9jsapmce0brk5zrnjnz0afz` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8809, please reduce your message size and try again. Need more tokens? Upgrade to Dev `
- `Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01m9jsapmce0brk5zrnjnz0afz` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 9071, please reduce your message size and try again. Need more tokens? Upgrade to Dev `

## 5. The oversized prompts (`error_413`)

Two prompt-dev traces returned HTTP 413 from Groq in the M1 pilot. They are the two largest prompts in the set, and the only two above 8,000 tokens:

| run | prompt tokens | rank in prompt-dev |
|---|---:|---|
| `math_mathchat_0269` | 8,310 | largest of 30 |
| `math_mathchat_0108` | 8,048 | 2nd largest of 30 |

**Both now succeed, under DEC-065's cap.** Trimming took them to 7,198 and 7,070 estimated tokens (4 and 5 steps dropped), and Groq answered both: 7,474 in / 466 out and 7,346 in / 214 out. The larger output budget of DEC-061 could never have fixed them — 413 is about request size, and the request only got smaller once the prompt did.

The practical Groq ceiling sits near **8k prompt tokens**, far below `gpt-oss-20b`'s 131k context window, so this is a request-size limit rather than a context limit. DEC-065 measured it exactly: the metered prompt is our local estimate + 276, and the 413's "Requested" is that + 485 again, so the cap is 7,500 metered tokens.

### Why this matters beyond prompt-dev

**Test A is the exposure.** Median 3,885 tokens, p90 13,410, max 31,808. **33 of 184 runs (18%) exceed 8k tokens** and 15 exceed 16k. If the ceiling holds, roughly a fifth of the headline benchmark would fail the cheap arm outright and score as abstains, i.e. as wrong. Who&When Pro is barely affected: `routerfit` and `testB` sit at 1% above 8k.

The cause is documented: Hand-Crafted traces run to a median of 32 steps and a maximum of 130, against 10 for Algorithm-Generated (`reports/week1_checks.md` §3.5).

**Resolved, and `MAX_STEP_CHARS` is still untouched.** Rather than shrinking every step, DEC-065 caps the whole prompt and drops the context steps farthest from the scorer's top-k, so a long trace loses its least relevant steps instead of every step losing its tail. After trimming, **0** prompts remain over the cap on Test A or val (see the post-trim table above), so the 18% of Test A that was unservable is now servable — and the cheap and strong arms get the same trimmed prompt, so RQ2 still compares models.

## Prompt size across the evaluation sets

Measured on the **real** prompt — `build_diagnoser_input` through `diagnoser_v0.md`, few-shot block included — and counted with tiktoken `o200k_base`. Nothing was changed: `MAX_STEP_CHARS` is untouched and no labels were read.

| set | runs | median | p90 | max | > 6k | > 8k | > 16k | > 32k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| promptdev | 30 | 3,002 | 6,196 | 8,310 | 4 (13%) | 2 (7%) | 0 (0%) | 0 (0%) |
| routerfit | 100 | 3,172 | 4,650 | 11,082 | 4 (4%) | 1 (1%) | 0 (0%) | 0 (0%) |
| testB | 120 | 3,114 | 4,459 | 9,681 | 4 (3%) | 1 (1%) | 0 (0%) | 0 (0%) |
| testA | 184 | 3,885 | 13,410 | 31,808 | 48 (26%) | 33 (18%) | 15 (8%) | 0 (0%) |
| val | 915 | 3,172 | 5,306 | 12,552 | 63 (7%) | 18 (2%) | 0 (0%) | 0 (0%) |

### After the DEC-065 trim (cap 7,224 estimated / 7,500 metered tokens)

The same prompts, rebuilt through the cap. **The acceptance check is that `over cap` is 0 on Test A and val**: a prompt still over the cap would be refused by Groq however long we waited. Steps are dropped farthest-from-the-top-k first, and the scorer's top-k steps are never dropped.

| set | runs | trimmed prompts | steps dropped | max after | over cap |
|---|---:|---:|---:|---:|---:|
| promptdev | 30 | 2 (7%) | 12 | 6,854 | **0** |
| routerfit | 100 | 3 (3%) | 15 | 6,893 | **0** |
| testB | 120 | 1 (1%) | 9 | 6,810 | **0** |
| testA | 184 | 37 (20%) | 1,631 | 7,219 | **0** |
| val | 915 | 31 (3%) | 134 | 7,211 | **0** |

Largest runs per set:

| set | run | prompt tokens |
|---|---|---:|
| promptdev | `math_mathchat_0269` | 8,310 |
| promptdev | `math_mathchat_0108` | 8,048 |
| promptdev | `livecodebench_pro_macnet_0047` | 6,396 |
| routerfit | `math_mathchat_0250` | 11,082 |
| routerfit | `math_mathchat_0214` | 7,260 |
| routerfit | `math_mathchat_0200` | 7,239 |
| testB | `scibench_mathchat_0180` | 9,681 |
| testB | `livecodebench_pro_macnet_0020` | 6,305 |
| testB | `livecodebench_pro_macnet_0053` | 6,044 |
| testA | `ww_hc_08cae58d-4084-46` | 31,808 |
| testA | `ww_hc_16d825ff-1623-41` | 29,407 |
| testA | `ww_hc_efc0f3a47e9ed2ec` | 28,983 |
| val | `dsqa_smolagents_0551` | 12,552 |
| val | `dsqa_smolagents_0412` | 12,210 |
| val | `math_mathchat_0250` | 11,082 |

## 6. What the providers actually said

The M1 pilot could not answer this: the fix that stores provider error text landed after it ran. This re-run captured both messages, and each one changes a plan assumption.

### Groq's 413 is a tokens-per-minute limit, not a payload limit

> Request too large for model `openai/gpt-oss-20b` ... service tier `on_demand` on **tokens per minute (TPM): Limit 8000, Requested 8809** — please reduce your message size and try again.

So the free tier allows **8,000 tokens per minute**, and a single request larger than that can never succeed however long we wait. Two consequences:

1. The two oversized prompt-dev traces (8,048 and 8,310 tokens) are **permanently unservable** on this tier, which is why the bigger output budget did not rescue them.
2. **`pacing_seconds.groq = 2.0` was far too fast for this limit — now fixed by DEC-066.** At ~3,000 tokens per prompt, 8,000 TPM allows about 2.6 calls per minute, i.e. roughly 23 s apart. This run survived only because the model's own ~25 s latency paced it by accident. The pacer is now **token-aware**: it waits until the tokens requested in the last 60 s plus this request fit the budget, which is the quantity Groq actually meters.

### Gemini's free tier is 20 requests per day

> Quota exceeded for metric `generate_content_free_tier_requests`, **limit: 20**, model: `gemini-4-hydrogen` — Generate content requests per day limit exceeded on Free Tier. Please retry in 2h21m.

**This fires the fallback rule in ADR-4 and DEC-046 explicitly**, which says to switch to the fallback if the strong model's free quota is under 50 requests per day. It is 20.

Scale of the problem: the plan needs **404 strong calls for A2 and another 404 for A4**. At 20 per day that is about **40 days of calling**, which does not fit the 18–31 Jan final-run window, let alone the 7 Feb freeze.

**Per DEC-058 this is a stop-and-ask, not a decision Claude Code makes.** The options and a recommendation are in `docs/PROGRESS.md` §7.

