# The Opus 5.6 side comparison is STOPPED at its cap, by the rule that was written first

**DEC-099's third spending group did not run. The decision was computed, not judged** — and
DEC-099 named this group as the one at risk **before the smoke test existed**, for exactly the
reason that stopped it.

## What the gate found

| | |
|---|---:|
| Cap (DEC-099, approved by Rehman) | **$2.25** |
| Spent on the 5-run smoke test | $0.0858 |
| **Measured projection for the remaining 115 runs** | **$2.3370** |
| **Total if it ran** | **$2.4228** |
| Worst case (full 1,600-token output budget) | $2.6899 |

**$2.4228 against $2.25. The group stops and is reported. The sample was not shrunk.**

## The measured cause, in one number

| Measure | Smoke test (5 runs, `claude-opus-5-6`) |
|---|---:|
| Metered input tokens per call | 5,776 |
| **Output tokens per call — mean** | **560** |
| **Output tokens per call — max** | **877** |
| Cost of the 5 smoke calls | $0.0858 |

Our diagnoser's answer is a small fixed JSON object; on `claude-sonnet-5-5` the same schema has
been measured at roughly 152 tokens. **The other ~400 tokens are thinking**, which on Opus 5.6
**cannot be switched off** — its thinking is adaptive and always on, `thinking: {type: "disabled"}`
is rejected — and which Anthropic reports *inside* `usage.output_tokens`, where it is billed at the
output rate of $10 per MTok on the Batch API.

At 120 runs the input side alone is $1.39 of the $2.25. That leaves about $0.74 for output, which
is roughly 620 tokens a run — and the measured figures sit either side of that line: the **mean**
(560) fits, the **max** (877) does not.

## Why the projection uses the max, and why that was not decided here

DEC-099 fixed the projection method before any of these numbers existed: project input from our
deterministic per-run estimate corrected by the measured metered ratio, and **output from the
measured maximum of the five**, because *a projection built on a mean is wrong half the time by
construction*. Applied here, the max is what stops the group.

It would have been easy, with the numbers in front of me, to argue for the mean instead — it fits,
and the group would have run. **That is precisely the argument the pre-registration exists to
refuse.** A projection rule chosen after seeing which choice lets the spend through is not a
projection rule.

## What was and was not lost

**Not lost: anything the main result depends on.** DEC-099 makes Opus 5.6 a **side comparison on
the calibration set only**. It never enters a router, never enters the choice rule, and never
enters the main result. **Tests 1, 2 and 3 are unaffected** — their inputs are A3, A4 and A6.

**Lost: the side comparison itself**, on 115 of its 120 runs. We can say what 5 Opus 5.6 calls
cost and how many tokens they used. We cannot say how accurate it is, and no accuracy figure for it
appears anywhere.

**Kept: $0.0858 of measurement that answers a real question** — namely how much an always-thinking
model costs per run on this prompt. That is the number a future decision needs, and it now exists.

## What would change this, and what would not

- **Raising the cap is Rehman's call, not a code change.** $2.25 was approved as a limit; the
  honest action on exceeding it is to report, which is this page. 120 runs at the measured mean
  would cost about **$2.06**; at the measured max, about **$2.42**. A cap of **$2.60** would cover
  the worst case with margin.
- ⛔ **Running fewer than 120 runs is not an option.** The brief is explicit — never shrink the
  sample quietly — and a side comparison on an arbitrary subset answers a different question from
  the one DEC-099 asked.
- ⛔ **Switching the projection to the mean is not an option** for the reason above.
- **One thing that would genuinely reduce the cost is not available:** turning thinking off. Opus
  5.6 rejects it. A lower `effort` is already set (`low`).

## Provenance

- Arm **A7** = (`side_opus`, filtered view), `claude-opus-5-6`, Batch API, `effort: low`,
  `max_output_tokens: 1600`, frozen prompt `71f39b0e3c38`.
- Price: **$2 / $10 per MTok batch**, read from the official pricing page on 25 Dec 2026 and
  recorded in `configs/pricing.yaml` with its source and check date.
- Gate: `scripts/run_third_arms.py`, which refuses the group; and `BudgetGuard.check`, which would
  refuse the individual call regardless.
