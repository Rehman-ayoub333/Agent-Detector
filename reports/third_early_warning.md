# Test 2 on the third dataset: the early-warning rule fires, and no label was read to find out

**DEC-099's Test 2, answered. Cost: $0.00 beyond the A3 arm that was already paid for — and
crucially, answered with the 280 test labels still sealed.**

## The result

| Set | Runs | Frozen policy escalates | half-cost limit 37.0% | break-even limit 87.0% |
|---|---:|---:|---|---|
| `third_cal` (calibration) | 120 | **110 = 91.7%** | **FIRES** | **FIRES** |
| `third_test` (held out) | 280 | **252 = 90.0%** | **FIRES** | **FIRES** |

DEC-093 §(h) fixed both limits before this dataset existed, and neither is re-chosen here. The rule
is about the escalation **rate** a router implies, not about its accuracy: a rate above 37.0% means
the router costs more than half of always-strong, and a rate above **87.0% means it costs more than
always-strong itself**. At 90.0% the frozen policy on this dataset is **more expensive than simply
sending every run to the strong model**, before any question of whether it is more accurate.

> ⚠️ **CORRECTED, and the correction is worth more than the number.** This table first read
> **253 = 90.4%** on the test set. That figure does not reproduce: the authoritative path
> (`eval.m4.load_set`, the same function that produced every Test A and Test B number) gives
> **252**, and so does a faithful re-run of the ad-hoc script that produced the 253, in two
> separate processes. **The cause is a knife edge, and it is measured rather than guessed:
> exactly one of the 280 runs has a `p-hat` sitting 0.000907 away from τ = 0.80.** One run is
> 0.36 percentage points, so the rate can move between 90.0% and 90.4% under any numerical
> perturbation at all. **Test 2's verdict is unaffected — both readings are far above 37.0%
> and far above 87.0%** — but a published figure that does not reproduce is exactly the thing
> this project corrects rather than leaves standing, and a threshold rule with a run balanced
> on it to within a thousandth is a fragility a reader should be told about.

## Why this needed no test label

The frozen cascade policy reads nine signals: three describing the shape of the frozen scorer's
ranking, the run's length and agent count, and four describing the cheap arm's own answer (whether
it matches the scorer's top step, how far from it, its self-reported confidence, and whether it
abstained). **Every one of those is a property of the input and of the cheap model's output. None
is a label.** So the escalation decision — and therefore the rate, and therefore Test 2 — is
computable while `third_test`'s labels sit sealed out of the database.

That is not a loophole. It is the reason DEC-093 called this rule an *early warning* in the first
place: **it is a check you can run before you spend the strong arm's money, and before you spend
a test set.**

## What it means, and what it does not

**This is the second time the rule has fired on real failures, and the first time on a dataset
nobody involved had seen before.** On Test A the same rule fired for the cheap arm and for the
120b arm (88.6%), and Test A's headline was a failure on its own criterion. Here it fires on a
completely disjoint dataset — maximum cosine 0.61 against Who&When and Who&When Pro — at 90.0%.

⚠️ **What it does NOT say is that the frozen policy is inaccurate here.** The rule is a cost alarm,
not an accuracy prediction. Whether the policy's accuracy beats a rate-matched random control on
this dataset is **Test 1**, it needs the strong arm and the sealed labels, and it is not answered
by anything on this page. A reader who takes a fired early-warning as a verdict on accuracy is
reading more than the rule says.

⚠️ **And one mechanism is worth stating plainly rather than leaving to be inferred.** A 90.0%
escalation rate means the policy almost never trusts the cheap answer. The cheap arm on this
dataset abstained on 5 of 400 runs and reported confidence 0.9 on essentially all the rest, so the
signal doing the work is the scorer's ranking and the cheap answer's agreement with it — and on a
dataset the scorer was never fitted to, that agreement is rare. **The same mechanism was measured
on Test A** (`reports/router_v2.md`): agreement between the cheap answer and the scorer's top step
happened on 44 of 181 runs out of domain against a far higher rate in domain, so three quarters
escalated anyway and the saving nearly vanished. This dataset is further out of domain than Test A,
and the rate is higher still.

## Provenance

- Frozen policy: `policy-freeze-v1`, post-call cascade, **τ = 0.80**, coefficients read from
  `configs/frozen.yaml`'s `policy:` block cross-checked against
  `reports/escalation_thresholds.json`. **Applied, never refitted** — the same
  `eval.m4.load_frozen_policy` object that produced the Test A and Test B numbers.
- Cheap arm: **A3** (`openai/gpt-oss-20b`), filtered view, frozen prompt `71f39b0e3c38`, complete
  on all 400 runs (120 + 280), 5 abstentions, $0.3572.
- Scorer: **v1**, loaded from the frozen artefact and never retrained (DEC-073).
- Limits: **DEC-093 §(h)**, 37.0% and 87.0%, fixed before this dataset existed.
