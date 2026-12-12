# Prompt iteration (M2 part 2)

Re-ran on 2026-12-12 11:38 UTC after DEC-061 raised the output budgets and added provider pacing.

**No prompt was frozen and `prompts/diagnoser_v0.md` was not edited.** The only changes between the M1 pilot and this run are the output budget (cheap 800 → 2000, strong 800 → 1600), the retry limit (5 → 8), the backoff ceiling (60 → 120 s) and the new per-provider pacing — all DEC-061.

## 1. Results on the 30 prompt-dev traces

| arm | model | runs | step exact | agent | abstain rate |
|---|---|---:|---|---|---|
| A1 | `openai/gpt-oss-20b` | 30 | 63.3 [46.7, 80.0] | 70.0 [53.3, 86.7] | 7% |
| A2 | `claude-sonnet-5-5` | 10 | 40.0 [10.0, 70.0] | 40.0 [10.0, 70.0] | 50% |

⚠️ **A2 is incomplete and its row is not comparable.** It shows 10 runs, not 30, and those predictions are left over from the M1 pilot: the re-run was stopped by Gemini's free-tier daily quota (see §6) before it could store anything. **Do not read A2 against A1 here.**

Percentages are **point estimate [95% bootstrap CI]**, 10,000 resamples of runs, seed 42 (DEC-025). Agent accuracy is over multi-agent runs only. An abstain counts as wrong (DEC-034).

## 2. Call outcomes by error type

| arm | calls | `error_413` | `ok` |
|---|---:|---:|---:|
| A1 | 30 | 2 | 28 |
| A2 | 0 | 0 | 0 |

### Compared with the M1 pilot

| arm | pilot invalid/abstain | now |
|---|---|---|
| A1 | 6/30 = 20% | 2/30 = 7% |
| A2 | 5/10 = 50% | 5/10 = 50% |

DEC-034 caps the invalid rate at 5% before the prompt freeze. Where an arm is still above it, the prompt and budget get fixed rather than the traces dropped.

## 3. Tokens, latency and cost

| arm | ok calls | input (median/mean) | output (median/mean) | thinking | latency ms (median) | list $ | paid $ |
|---|---:|---|---|---:|---:|---:|---:|
| A1 | 28 | 3,278 / 3,807 | 356 / 417 | 0 | 27,263 | 0.0223 | 0.0223 |
| A2 | 0 | 0 / 0 | 0 / 0 | 0 | 0 | 0.0000 | 0.0000 |
| **total** | | | | | | **0.0223** | **0.0223** |

Spent **$0.0223** of the **$1.00** `promptdev` cap (DEC-062). The strong arm costs $0.00 paid because the key is on the free tier (DEC-063), while its list price is still reported in full (DEC-014).

## 4. Failure analysis

- **A1: 2x `error_413`.** Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01m9jsapmce0brk5zrnjnz0afz` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8809, please reduce your message size and try again. Need more tokens? Upgrade to Dev 
- **A2: clean.** All 0 calls returned valid JSON, so the 5 abstains that remain are the model's own judgement, not infrastructure failures.

Provider error text seen for A1:

- `Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01m9jsapmce0brk5zrnjnz0afz` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8809, please reduce your message size and try again. Need more tokens? Upgrade to Dev `
- `Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-20b` in organization `org_01m9jsapmce0brk5zrnjnz0afz` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 9071, please reduce your message size and try again. Need more tokens? Upgrade to Dev `

## 5. The oversized prompts (`error_413`)

Two prompt-dev traces returned HTTP 413 from Groq in the M1 pilot. They are the two largest prompts in the set, and the only two above 8,000 tokens:

| run | prompt tokens | rank in prompt-dev |
|---|---:|---|
| `math_mathchat_0269` | 8,310 | largest of 30 |
| `math_mathchat_0108` | 8,048 | 2nd largest of 30 |

**After the re-run: 2 further `error_413`.** The larger output budget did not help, which is the expected result — 413 is a request-size limit, and the request did not get smaller.

The practical Groq ceiling sits near **8k prompt tokens**, far below `gpt-oss-20b`'s 131k context window, so this is a request-size limit rather than a context limit.

### Why this matters beyond prompt-dev

**Test A is the exposure.** Median 3,885 tokens, p90 13,410, max 31,808. **33 of 184 runs (18%) exceed 8k tokens** and 15 exceed 16k. If the ceiling holds, roughly a fifth of the headline benchmark would fail the cheap arm outright and score as abstains, i.e. as wrong. Who&When Pro is barely affected: `routerfit` and `testB` sit at 1% above 8k.

The cause is documented: Hand-Crafted traces run to a median of 32 steps and a maximum of 130, against 10 for Algorithm-Generated (`reports/week1_checks.md` §3.5).

**Nothing was changed.** `MAX_STEP_CHARS` in `diagnose/view.py` is untouched; what to do about the long traces is Rehman's decision now the numbers are visible.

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
| promptdev | 30 | 2 (7%) | 9 | 7,198 | **0** |
| routerfit | 100 | 3 (3%) | 15 | 7,203 | **0** |
| testB | 120 | 1 (1%) | 9 | 7,095 | **0** |
| testA | 184 | 37 (20%) | 1,631 | 7,219 | **0** |
| val | 915 | 31 (3%) | 131 | 7,219 | **0** |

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

