# Escalation headroom on the calibration set (router-fit) — **exploratory, not frozen**

Generated 2026-12-18 10:59 UTC · `agentdoctor router headroom` · **$0.00, no API call**.

> **Nothing in this report is frozen.** No τ is written to `configs/frozen.yaml`, no test set is touched (DEC-060), and the escalation-policy freeze remains the 7 Feb 2027 gate (DEC-045, ADR-5). Every number is on `routerfit` and is reused from predictions that were already paid for.

> **These are the full-log arms A1/A2, not the filtered A3/A4** the frozen design routes between. A3/A4 need the cheap arm to finish. 04 §3.6's stacking check asks for both versions; this is the first.

## 1. What this is built from

- **100 calibration-set (router-fit) runs** with both a cheap (`A1`, seed 0) and a strong (`A2`) answer stored.
- **Cheap arm: 76 of 100 step-exact** (76.0%), with 1 abstention(s).
- **Strong arm: 85 of 100 step-exact** (85.0%).
- **Per-run list price from the ledger (DEC-014): cheap $0.000848, strong $0.006368** — the strong arm costs **7.5x** the cheap one.

## 2. Headroom table (04 §3.6)

Step-exact accuracy with a percentile bootstrap 95% CI over runs (DEC-025, 10,000 resamples). Cost is the mean list price per run.

| policy | step accuracy | escalation rate | $ / run | % of always-strong cost | what it is |
|---|---|---:|---:|---:|---|
| always-cheap | 76.0 [67.0, 84.0] | 0% | $0.000848 | 13.3% | the cheap arm alone; the floor and the cheapest point |
| always-strong | 85.0 [78.0, 92.0] | 100% | $0.006368 | 100.0% | the strong arm alone; what routing is measured against |
| oracle policy | 91.0 [85.0, 96.0] | 24% | $0.002173 | 34.1% | escalates iff the cheap answer is wrong; uses the label, so unreachable |
| random policy @ 24% | 78.0 [70.7, 85.1] | 24% | $0.002173 | 34.1% | 1,000 draws at a matched escalation rate; the control [28] asks for |

### Reading

- **The gap routing has to work with is +9.0 points** (76.0 [67.0, 84.0] cheap vs 85.0 [78.0, 92.0] strong). That gap, not the absolute accuracy, is the whole budget RQ2 can spend.
- **The oracle reaches 91.0 [85.0, 96.0] at 34.1% of always-strong cost**, escalating 24% of runs — +6.0 points *above* always-strong, because the cheap arm gets some runs the strong arm misses. A real policy cannot reach this; it is the ceiling.
- **Random at the same 24% rate reaches 78.0 [70.7, 85.1].** A fitted policy must beat *this*, not always-cheap, or it has spent money to learn nothing (arXiv:2610.07354).
- ⚠️ **The oracle's and the random control's intervals overlap at n = 100**, so the calibration set alone cannot separate a good policy from a lucky one. ADR-5's revisit trigger (val CI width > 20 points → grow the calibration set to 150) is the relevant rule, and this is evidence for it.

## 3. Exploratory escalation models (04 §3.3-3.5) — **not frozen**

L2 logistic regression, target = *is the cheap answer step-exact correct*, 5-fold cross-fitting so every run's p̂ is out-of-fold, τ swept 0 to 1 in steps of 0.01. The operating-point rule is 04 §3.5's: the cheapest τ keeping ≥ 90% of the strong arm's accuracy on this set.

| policy | signals | τ | escalation rate | step accuracy | $ / run | target met? |
|---|---:|---:|---:|---|---:|---|
| pre | 5 | 0.39 | 6% | 77.0% | $0.001179 | yes |
| cascade | 9 | 0.26 | 5% | 77.0% | $0.001167 | yes |

### How much of that is the escalation policy?

- **pre**: the 90%-of-strong bar is 76.5%, and **always-cheap alone already reaches 99.3% of it** (76.0%). This policy clears the bar by escalating 6% of runs for **+1.0 points** over always-cheap. So the rule is satisfied, but almost all of the accuracy is the cheap arm's, not the routing.
  - ⚠️ Its 77.0% sits **inside** the random control's interval (78.0 [70.7, 85.1]), so on this set it is not distinguishable from escalating at random. Treat it as *no evidence that the signals work*, not as evidence that they do.
- **cascade**: the 90%-of-strong bar is 76.5%, and **always-cheap alone already reaches 99.3% of it** (76.0%). This policy clears the bar by escalating 5% of runs for **+1.0 points** over always-cheap. So the rule is satisfied, but almost all of the accuracy is the cheap arm's, not the routing.
  - ⚠️ Its 77.0% sits **inside** the random control's interval (78.0 [70.7, 85.1]), so on this set it is not distinguishable from escalating at random. Treat it as *no evidence that the signals work*, not as evidence that they do.

### What the coefficients say

- **pre**: `scorer_entropy` -0.74, `scorer_margin` +0.21, `n_agents` -0.20, `scorer_top1_prob` +0.19, `n_steps` -0.02 (intercept +2.93)
- **cascade**: `cheap_matches_scorer_top1` +2.72, `cheap_confidence` +0.37, `cheap_abstained` -0.24, `scorer_entropy` -0.11, `cheap_step_distance` -0.09, `scorer_top1_prob` -0.03, `n_agents` +0.02, `scorer_margin` +0.02, `n_steps` -0.02 (intercept -0.37)

A positive coefficient raises P(the cheap answer is correct), i.e. argues *against* escalating.

## 4. Why none of this is frozen

- **n = 100**, one seed, and the operating point is read off a curve built from the same 100 runs the model was cross-fitted on. Cross-fitting removes the in-fold optimism of each p̂; it does not remove the optimism of choosing τ on the same set.
- The arms are **A1/A2 (full log)**, not the **A3/A4 (filtered)** pair the frozen design routes between, so even a good τ here is not the τ the design needs.
- ADR-5 fixes the freeze at **7 Feb 2027** and makes it Rehman's gate. This report exists to show whether the signals carry anything, not to pre-empt that.

## 5. What is still missing before the escalation policy can be fitted for real

1. **A3** — the cheap filtered arm, and now the *only* missing input for a real fit on this set. **A4 was completed on 18 Dec 2026: 100/100, 1 abstention, $0.5718.** A3 needs 3 free-tier days, which cannot overlap the cheap arm's own daily run because they draw on the same Groq quota.
2. **Three cheap seeds** (DEC-033). Everything here is seed 0, so none of it speaks to the cheap arm's stability.
3. ~~`step_scores` rebuilt for every split.~~ **Done 15 Dec 2026 (DEC-073).** The table held only `testA`; it now carries 48,146 rows over all 6,418 runs, rebuilt by **loading** the frozen scorer rather than retraining it, so `trim.py` can build the filtered view. This report does not depend on that table either way — it computes the scorer signals in memory from the same frozen booster.

Wall clock 246.0 s. Cost $0.00.
