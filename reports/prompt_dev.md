# Prompt iteration (M2 part 2)

No prompt was frozen and `prompts/diagnoser_v0.md` was not edited in this work.

## The `error_413` calls from the M1 pilot

Two of the 30 prompt-dev traces returned HTTP 413 (request too large) from Groq:

| run | prompt tokens | rank in prompt-dev |
|---|---:|---|
| `math_mathchat_0269` | 8,310 | largest of 30 |
| `math_mathchat_0108` | 8,048 | 2nd largest of 30 |

**The provider's own error text is not available for these two calls.** The fix that stores error text in the ledger (`llm/cache.py`) landed *after* the pilot ran, so those rows carry a status and nothing else. The Part 4 re-run will capture the text if it recurs — that gap is the reason the fix exists.

What the numbers say without it: **the two failures are exactly the two largest prompts in the set**, and they are the only two above 8,000 tokens. Everything at 6,396 tokens and below succeeded. So the practical Groq limit sits near **8k prompt tokens** — far below `gpt-oss-20b`'s 131k context window, which means this is a request-size limit, not a context limit, and a bigger output budget (DEC-061) will not fix it on its own.

### Why this matters well beyond prompt-dev

**Test A is the exposure.** Its prompts have a median of 3,885 tokens but a p90 of 13,410 and a maximum of 31,808. **33 of its 184 runs (18%) are above 8k tokens**, and 15 are above 16k. If the ~8k limit holds, roughly a fifth of the headline benchmark would fail the cheap arm outright and be scored as abstains — which DEC-034 counts as wrong. Who&When Pro is not affected in the same way: its `routerfit` and `testB` prompts sit at 1% above 8k.

The cause is already documented: Who&When Hand-Crafted traces run to a median of 32 steps and a maximum of 130, against 10 for Algorithm-Generated (`reports/week1_checks.md` §3.5). The long tail is Magentic-One orchestrator chatter.

**No change has been made.** `MAX_STEP_CHARS` in `diagnose/view.py` is untouched; what to do about the long traces is Rehman's call now that the numbers are visible.

## Prompt size across the evaluation sets

Measured on the **real** prompt — `build_diagnoser_input` through `diagnoser_v0.md`, few-shot block included — and counted with tiktoken `o200k_base`. Nothing was changed: `MAX_STEP_CHARS` is untouched and no labels were read.

| set | runs | median | p90 | max | > 6k | > 8k | > 16k | > 32k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| promptdev | 30 | 3,002 | 6,196 | 8,310 | 4 (13%) | 2 (7%) | 0 (0%) | 0 (0%) |
| routerfit | 100 | 3,172 | 4,650 | 11,082 | 4 (4%) | 1 (1%) | 0 (0%) | 0 (0%) |
| testB | 120 | 3,114 | 4,459 | 9,681 | 4 (3%) | 1 (1%) | 0 (0%) | 0 (0%) |
| testA | 184 | 3,885 | 13,410 | 31,808 | 48 (26%) | 33 (18%) | 15 (8%) | 0 (0%) |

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

