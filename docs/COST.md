# AgentDoctor — cost control in full

The $20 cap is a constraint the code enforces, not an estimate. The front page states that in four
lines; this is the whole of it, moved out of `README.md` on 26 December 2026 and otherwise
unchanged apart from the spend figures, which were refreshed from `agentdoctor budget` the same
day.

Back to the front page: [README.md](../README.md).

---

## Cost control

The budget is a hard constraint, not an estimate.

- **$20 total cap**, enforced in code: every call is projected before it is made and refused if it
  would breach the cap or its per-experiment allowance.
- **One entry point.** All model calls go through a single function that checks the budget, caches
  the response, and writes a row to the ledger whether the call succeeds or fails.
- **List-price accounting.** Reported cost is always the published list price, with dated prices in
  `configs/pricing.yaml` carrying their source URL and check date, so a provider's repricing
  cannot silently rewrite history. Batch-API calls are costed at the batch list price.
- **Spent so far: $11.8136 of $20** across 8,292 calls, leaving $8.1864 — read from
  `agentdoctor budget` on 26 December 2026, which is the live figure and the only one that cannot
  go stale. By model: `claude-sonnet-5-5` $8.1702 (1,364 calls, at the Batch API's half price,
  reconciled against the provider's own figures to the cent), `openai/gpt-oss-20b` $2.7314,
  `openai/gpt-oss-120b` $0.5989, `claude-haiku-5-5` $0.1270, `claude-opus-5-6` $0.0858, plus
  $0.1003 on a model retired in December. Per purpose: `test_arms` $6.3785 of its $8.00 cap,
  `third_main` $2.9370 and `routerfit_arms` $1.6648 of its $3.00. **No per-purpose cap has been
  breached.** Every one of the 2,292 calls that finished the experiment on 23 December was dry-run
  against its cap first, as was every call of the third dataset.
- ⚠️ **The per-purpose caps no longer sum to $20, and that is recorded rather than tidied away.**
  DEC-004's original six do (and still do); DEC-099 added three more worth $7.19 for the third
  dataset, so the column totals $27.19. **A per-purpose cap can only ever refuse a call sooner
  than the global one, never later**, so an over-summing column cannot let money escape — it can
  only make two groups compete for the same dollar, which the $20 global cap then settles. Three
  tests pin all of that. The four *finished* purposes are deliberately not shrunk to make the
  column add up, because a cached replay still projects its worst case before it reaches the
  cache, and a cap trimmed to exactly what was spent would refuse a $0.0000 re-run of a frozen arm.
- **The cheap model's spend was list price on a free tier until 23 December, and is real money
  after it.** Groq's free tier bills $0 and was charged at list price anyway (DEC-014), which is
  conservative in the right direction; the Developer tier that took effect on 23 December (DEC-086)
  bills for real, so the convention and the invoice now agree.
- **The tier is measured, not assumed, and re-measured when it might have changed.** One live
  call's `x-ratelimit-*` headers gave **8,000 tokens per minute** and **100 requests per day** on
  14, 18 and 22 December; on **23 December 2026** the same probe
  (`scripts/groq_tier_probe.py`) read **250,000 tokens per minute** and **500,000 requests per
  day**, so the Developer tier had taken effect (DEC-086). The free tier's
  200,000-tokens-per-day limit appeared in no header and came from the provider's own refusal
  message; the paid tier reports no per-day token limit at all, so the value in
  `configs/models.yaml` is labelled as a **self-imposed** ceiling rather than a measurement, and
  the binding guards are the per-purpose USD caps. While the free tier was in force the cheap arm
  advanced about 40 calls a day and no faster, which is why it took three weeks to get most of the
  way through Test A and one afternoon to finish everything else.

Run `agentdoctor budget` for the live figure and `agentdoctor strong project` for the projection;
neither makes an API call.
