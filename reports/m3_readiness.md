# M3 readiness: A3, A4 and the schedule to the 7 Feb escalation-policy freeze

Written 2026-12-17 · **dry runs only — no API call, no spend, nothing written to the database.**
Projections come from `agentdoctor arms --dry-run` over the real calibration set (router-fit), Test A and Test B sets;
token counts are our `o200k` estimate of the exact prompt each arm would send (DEC-065's cap and
trim already applied), which is the same unit the pacer and the size survey use.

> **DEC-060 holds.** Nothing here reads a test-set label or reports a test-set metric. A projection
> counts runs and tokens; it does not look at answers.

## 1. Are A3 and A4 actually runnable?

**Yes, as of today, end to end on fake data.** They were not before: `view.py` and `arms.py` both
raised "Milestone 3 work" for any non-full view, so A3 and A4 existed only as rows in the `ARMS`
table.

| piece | state |
|---|---|
| **Filtered view (DEC-011)** | Built: `view.filtered_indices` = step 1 + each top-k step and its **±1** neighbours + the last step, **original indices kept**, with `k = max(2, ceil(0.10·n_steps))` from DEC-067. Hidden steps render as a `[trimmed N steps]` marker in their original position, so a gap is visible rather than silent. |
| **A3** (cheap, filtered) | Runs end to end against a fake provider: 3 runs → 3 calls → 3 `predictions` rows under `system = 'A3'`, and the prompt it sends names the view. |
| **A4** (strong, filtered) | Same, through the strong role's path with the batch flag patched off: 3 calls → 3 rows under `system = 'A4'`. |
| **Cache safety** | A1 and A3 over the same 3 runs produce **6 distinct cache keys**, so a filtered arm can never be served a full-log answer. Tested. |
| **Refusal when unscored** | `arms.require_scored` raises `NotScored` before the dry run prices anything if any run lacks `step_scores`. The filtered view is *defined* by the ranking; with no ranking it degenerates to "first + last step" and would still answer, still cost money, and quietly stop being the arm the paper names. The 16 Dec incident — `step_scores` holding only `testA` — is exactly how that happens unnoticed. |
| **Still missing** | The τ sweep's inputs (A3/A4 answers on the calibration set) and the Anthropic credit. Neither is code. |

Nothing frozen was touched: the DEC-069 prompt text, the DEC-067 width and the four scorer
artefacts are unchanged, and `agentdoctor freeze` still verifies 6 files.

## 2. Dry-run projections

### 2a. A3 on the calibration set — free-tier days, not dollars

Per call: **2,986** input (filtered view, mean over the 100 runs) + **276** template overhead
(DEC-065, measured with zero variance) + **554** output (measured over 196 real A1 arm calls)
= **3,816 metered tokens**. The usable day is **184,000** tokens (200,000 − DEC-074's 16,000
reserve).

| seeds | calls | tokens | free-tier days |
|---:|---:|---:|---:|
| 1 | 100 | 381,600 | 2.07 → **3** |
| 3 (DEC-033) | 300 | 1,144,800 | 6.22 → **7** |

**A3 cannot overlap A1.** They draw on the same 200,000-token Groq day, so these days are
*additional* to the cheap arm's remaining 27.

### 2b. A4 on the calibration set + Test B + Test A — dollars

Batch API list prices, $1 / $5 per MTok (DEC-064). Two columns, because the difference between them
is larger than the figure itself:

| set | runs | mean input | worst case (max_output = 1,600) | measured output (152/call) |
|---|---:|---:|---:|---:|
| router-fit | 100 | 2,986 | $1.0986 | $0.3746 |
| Test B | 120 | 3,059 | $1.3271 | $0.4583 |
| Test A | 184 | 3,528 | $2.1212 | $0.7890 |
| **total** | **404** | | **$4.5468** | **$1.6219** |

The **worst-case** column is what `--dry-run` prints, because it budgets the configured
`max_output_tokens` for every call. The **measured** column uses the strong model's real output
length across 437 completed calls — **152 tokens, not 1,600**. The honest planning figure is the
measured one, and it is consistent with the $1.4621 that §6 of `docs/PROGRESS.md` has carried since
14 December; the earlier figure came from A2's own tokens and a 45%-smaller filtered view, which §3
below shows was optimistic about the view and pessimistic about nothing else.

**Against the credit:** $0.14 remains, and Rehman's $5 top-up (Q-O, due 10–15 Jan) brings it to
**$5.14 — enough for the measured case three times over, and enough for the worst case too.** The
$20 cap is not the constraint: $16.61 of it is unspent.

## 3. The finding this exercise produced: the filter saves much less than assumed

| set | filtered view | full view | saving |
|---|---:|---:|---:|
| router-fit | 2,986 | 3,414 | **12.5%** |
| Test B | 3,059 | 3,291 | **7.0%** |
| Test A | 3,528 | 4,494 | **21.5%** |

Earlier planning assumed the filtered view was roughly **45%** of the full prompt. It is not, and the
reason is structural rather than a bug: Who&When Pro's median trace is **6 steps**, so DEC-067 gives
`k = 2`, and DEC-011's shape — step 1, the two top steps with both neighbours, the last step — keeps
**almost every step of a short trace**. What is left is dominated by the fixed cost of the prompt:
the few-shot block, the instructions and the task text, none of which the filter touches.

**Three consequences, stated now rather than discovered in February:**

1. **A3/A4 are not a cost lever on this data.** Any cost saving in RQ2 has to come from **routing** —
   not calling the strong model at all — and not from sending it less text. The headroom analysis
   already says the same thing: the oracle policy reaches 34.1% of always-strong cost by escalating
   24% of runs, which is a routing effect.
2. **Test A is where filtering does something** (21.5%), because Who&When traces are longer. If the
   filtered arms show any cost benefit, it will be there, and it should be reported per dataset
   rather than pooled.
3. **This is a result worth one paragraph in the paper**, not a footnote: a published filtered-input
   baseline (DuoTrace-style, DEC-009) is cheaper than a full-log one *in general*, but on a
   short-trace benchmark the prompt overhead dominates and the saving nearly vanishes. It is also a
   reviewer-facing honesty point — we measured the thing we assumed.

## 4. Day-by-day schedule to the freeze

Fixed gates (08 §11): **M3 18 Jan–7 Feb**, 🔒 novelty re-check **1 Feb**, 🔒 **escalation-policy freeze 7 Feb**.

| dates | what runs | gate / dependency |
|---|---|---|
| 17 Dec – 12 Jan | **A1 daily runner**, 27 more free-tier days: Test B (47 calls left at seed 0), then Test A, then seeds 1 and 2 | 🔒 **1 Jan checkpoint (DEC-070):** if seed value `1` is not complete, stop and ask about Groq's Dev tier |
| 10 – 15 Jan | **Rehman: $5 Anthropic top-up** | 🔒 **15 Jan:** if it has not happened, A3/A4 waits and M3 slips |
| 13 – 19 Jan | **A3 on the calibration set**, 3 seeds, 7 free-tier days (or 3 days for 1 seed) | needs A1 finished — same daily quota |
| 16 – 18 Jan | **A4 on the calibration set**, one batch, ~$0.37 measured | needs the top-up; batch turnaround is hours, not days |
| 19 – 24 Jan | **τ sweep on the calibration set** — re-reads stored answers, **$0**, no new calls | needs A3 + A4 on the calibration set |
| 25 – 31 Jan | Pre-call and post-call (cascade) escalation-policy baselines; policy fitted; cost–accuracy curve on the calibration set with the random-policy control | $0 |
| 1 Feb | **Novelty re-check** (literature, G1) | 🔒 dated gate |
| 2 – 6 Feb | Freeze candidate: τ fixed, config hashed, dry runs for M4's test-set calls priced and **not** run | DEC-060 still holds |
| **7 Feb** | 🔒 **Escalation-policy freeze** | nothing after this changes τ |

**The schedule's one real risk is the overlap at 12–19 January**: M3 opens on 18 Jan, but A3 needs
seven free-tier days after A1 finishes on 12 Jan, which lands on **19 Jan**. One missed daily run
pushes that past the start of the τ sweep. Two ways out, both available without new money —
**(a)** run A3 at **one seed** (3 days, finishing 15 Jan) and keep the three-seed version for M4 as a
stability check, or **(b)** accept a τ sweep that starts a day or two late, since the sweep itself
costs nothing and has 20 days of slack before 7 Feb. **(a) is the one I would take**, because
DEC-033's three seeds exist to measure the *cheap model's* stability, and the escalation policy only needs one
set of A3 answers to fit τ.

**Not a risk:** the money. A4 is $1.62 measured against $5.14 of credit after the top-up, and the
$20 cap has $16.61 unspent.
