# Escalation calibration on the calibration set — **PROPOSED, NOT FROZEN**

Generated 2026-12-21 16:50 UTC by `agentdoctor router fit` in 86.7 s. **No API call was made**: every point re-reads answers that were already stored and paid for, which is why all four arms are run and stored before any policy exists (ADR-5).

> **Nothing in this file is frozen.** It is the proposal DEC-080 requires Rehman to see
> *before* the freeze. `agentdoctor policy freeze` is what makes a τ binding, and it
> refuses until every precondition in `agentdoctor policy check` holds.

## 1. What was fitted

- **Arms:** `A3` (cheap, filtered view) → `A4` (strong, filtered view) — the pair 04 §3.1 says the policy routes between.
- **Set:** `routerfit`, 100 runs, seed 0, prompt `71f39b0e3c38`. No test set was read (DEC-060).
- **p̂:** L2-regularised logistic regression, 5-fold cross-fitted, fit seed 42. Every τ below is scored on **out-of-fold** probabilities.
- **τ grid:** 0.00 → 1.00 in steps of 0.01, offline.
- **Abstentions count as wrong** (conservative, DEC-034's convention).
- **Costs:** per-run list price from the ledger, grouped **by arm** (DEC-078), list price regardless of what was billed (DEC-014).

| quantity | value |
|---|---:|
| cheap arm (A3) accuracy | 75.0% |
| strong arm (A4) accuracy | 82.0% |
| cheap arm cost per run | $0.000742 |
| strong arm cost per run | $0.005717 |
| cost ratio (strong ÷ cheap) | 7.7x |
| cheap abstentions | 1 of 100 (1.0%) |
| cheap schema 400s in the ledger | 8 |

## 2. Reference points (04 §3.6)

| policy | step accuracy [95% CI] | escalated | $/run | % of always-strong |
|---|---|---:|---:|---:|
| always-cheap | 75.0 [66.0, 83.0] | 0% | $0.000742 | 13% |
| always-strong | 82.0 [74.0, 89.0] | 100% | $0.005717 | 100% |
| oracle policy | 89.0 [83.0, 95.0] | 25% | $0.001986 | 35% |
| random policy @ 25% | 76.8 [69.3, 83.8] | 25% | $0.001986 | 35% |

## 3. The cost–accuracy curve, per policy

### 3.1 The pre-call policy

Signals: `scorer_top1_prob`, `scorer_margin`, `scorer_entropy`, `n_steps`, `n_agents`.

Cost model: the cheap arm **or** the strong arm, never both (04 §3.4) — this policy decides before the cheap call is made.

| τ | escalated | step acc % | $/run |
|---:|---:|---:|---:|
| 0.00 | 0% | 75.0 | $0.000742 **← proposed** |
| 0.05 | 0% | 75.0 | $0.000742 |
| 0.10 | 0% | 75.0 | $0.000742 |
| 0.15 | 1% | 75.0 | $0.000792 |
| 0.20 | 2% | 75.0 | $0.000841 |
| 0.25 | 2% | 75.0 | $0.000841 |
| 0.30 | 4% | 75.0 | $0.000941 |
| 0.35 | 6% | 75.0 | $0.001040 |
| 0.40 | 11% | 75.0 | $0.001289 |
| 0.45 | 15% | 75.0 | $0.001488 |
| 0.50 | 16% | 76.0 | $0.001538 |
| 0.55 | 18% | 76.0 | $0.001638 |
| 0.60 | 20% | 76.0 | $0.001737 |
| 0.65 | 26% | 78.0 | $0.002036 |
| 0.70 | 27% | 78.0 | $0.002085 |
| 0.75 | 30% | 79.0 | $0.002235 |
| 0.80 | 39% | 80.0 | $0.002682 |
| 0.85 | 54% | 82.0 | $0.003429 |
| 0.90 | 87% | 82.0 | $0.005071 |
| 0.95 | 100% | 82.0 | $0.005717 |
| 1.00 | 100% | 82.0 | $0.005717 |

**Proposed τ = 0.00** — cheapest tau reaching 90% of the strong arm's accuracy (73.8%).

- escalates **0%** of runs
- step accuracy **75.0%** against the target 73.8% (90% of the strong arm's 82.0%)
- **$0.000742** per run = 13% of always-strong
- target met: **yes**

**Against the random-escalation control (04 §3.6): the pre-call policy does **NOT** beat chance at the same escalation rate.**

| | step accuracy % [95% CI] | escalated | $/run |
|---|---|---:|---:|
| the fitted pre-call policy at τ = 0.00 | 75.0 [66.0, 83.0] | 0% | $0.000742 |
| random escalation at the same rate (1,000 draws) | 75.0 [66.0, 83.0] | 0% | $0.000742 |

The two 95% intervals **overlap**. That is not a test of no difference: both policies route the same runs, so the comparison is paired and an unpaired interval overlap is the wrong instrument for it. The intervals are shown so that two point estimates are not mistaken for a result.

### 3.2 The post-call cascade policy

Signals: `scorer_top1_prob`, `scorer_margin`, `scorer_entropy`, `n_steps`, `n_agents`, `cheap_matches_scorer_top1`, `cheap_step_distance`, `cheap_confidence`, `cheap_abstained`.

Cost model: the cheap call is **always** paid and the strong arm is added on escalation (04 §3.4), because by the time this policy decides, the cheap answer already exists.

| τ | escalated | step acc % | $/run |
|---:|---:|---:|---:|
| 0.00 | 0% | 75.0 | $0.000742 **← proposed** |
| 0.05 | 3% | 74.0 | $0.000913 |
| 0.10 | 4% | 75.0 | $0.000971 |
| 0.15 | 6% | 75.0 | $0.001085 |
| 0.20 | 9% | 76.0 | $0.001257 |
| 0.25 | 10% | 76.0 | $0.001314 |
| 0.30 | 11% | 76.0 | $0.001371 |
| 0.35 | 14% | 76.0 | $0.001542 |
| 0.40 | 16% | 76.0 | $0.001657 |
| 0.45 | 18% | 78.0 | $0.001771 |
| 0.50 | 22% | 82.0 | $0.002000 |
| 0.55 | 24% | 84.0 | $0.002114 |
| 0.60 | 26% | 86.0 | $0.002228 |
| 0.65 | 27% | 86.0 | $0.002286 |
| 0.70 | 27% | 86.0 | $0.002286 |
| 0.75 | 29% | 86.0 | $0.002400 |
| 0.80 | 30% | 87.0 | $0.002457 |
| 0.85 | 31% | 87.0 | $0.002514 |
| 0.90 | 41% | 87.0 | $0.003086 |
| 0.95 | 97% | 82.0 | $0.006288 |
| 1.00 | 100% | 82.0 | $0.006459 |

**Proposed τ = 0.00** — cheapest tau reaching 90% of the strong arm's accuracy (73.8%).

- escalates **0%** of runs
- step accuracy **75.0%** against the target 73.8% (90% of the strong arm's 82.0%)
- **$0.000742** per run = 13% of always-strong
- target met: **yes**

**Against the random-escalation control (04 §3.6): the post-call cascade policy does **NOT** beat chance at the same escalation rate.**

| | step accuracy % [95% CI] | escalated | $/run |
|---|---|---:|---:|
| the fitted post-call cascade policy at τ = 0.00 | 75.0 [66.0, 83.0] | 0% | $0.000742 |
| random escalation at the same rate (1,000 draws) | 75.0 [66.0, 83.0] | 0% | $0.000742 |

The two 95% intervals **overlap**. That is not a test of no difference: both policies route the same runs, so the comparison is paired and an unpaired interval overlap is the wrong instrument for it. The intervals are shown so that two point estimates are not mistaken for a result.

## 4. The proposal

**The pre-call policy at τ = 0.00** — meets the pre-registered accuracy target at the lower cost per run.

| field | value |
|---|---|
| policy | pre-call (`pre`) |
| τ | **0.00** |
| escalation rate | 0% |
| step accuracy | 75.0% |
| cost per run | $0.000742 |
| target met | yes |
| beats the random control | NO |

⚠️ **One judgement here is not fixed by 04 §3.** That section fixes τ *per policy* and §3.7 reports both AD-pre and AD-cascade, but the freeze contract pins a single τ, so the procedure has to name one. The rule it applies — cheapest operating point among those meeting the accuracy target, ties to the pre-call policy — is stated in `select_policy` and is **a question for the advisor**, not frozen protocol. Both policies' thresholds are in the JSON either way.

τ alone does not define the policy: p̂ comes from the fitted logistic model, so the coefficients are in `reports/escalation_thresholds.json` beside it, and `policy freeze` hashes that file.

## 5. Does the proposal meet the project's success criterion?

08 § asks for **≥ 90% of the strong model's step accuracy at ≤ 50% of its cost**, counted as non-inferior only if the **lower 95% CI bound of Δ is above −5 points** (03 §8.1). That is a **different bar** from 04 §3.5's operating-point rule, which takes the cheapest τ above 90% *of* the strong arm's accuracy — a floor of 73.8% here, which tolerates a deficit 08 § would call a failure. Δ is **paired**: both arms answered the same 100 runs.

| policy | proposed τ | Δ vs always-strong [95% CI] | non-inferior? | best τ at ≤ 50% cost | its Δ [95% CI] | non-inferior? |
|---|---:|---|---|---:|---|---|
| pre-call | 0.00 | -7.0 [-16.0, +2.0] | **NO** | 0.80 | -2.0 [-9.0, +5.0] | **NO** |
| post-call cascade | 0.00 | -7.0 [-16.0, +2.0] | **NO** | 0.80 | +5.0 [+0.0, +10.0] | **yes** |

> ⛔ **The proposed operating point does NOT meet the project's success criterion, and this report is therefore NOT a basis for freezing.**
>
> 04 §3.5's rule selected **τ = 0.00** because it is the cheapest point above the 73.8% floor. At that point the policy escalates **0%** of runs, so it is not a router at all, the random-escalation control DEC-080 requires is **identical to it by construction** rather than a comparison, and Δ against always-strong is **-7.0 points [-16.0, +2.0]** — a lower bound far below the -5-point margin.
>
> **The same pre-registered τ grid contains a point that passes, on the other policy.** The **post-call cascade** policy at **τ = 0.80** scores **87.0%** — *above* the strong arm's 82.0% — escalating only **30%** of runs, at **$0.002457** per run = **43%** of always-strong, with Δ **+5.0 [+0.0, +10.0]**. So the escalation signals do carry something; it is the *selection rule* that discards it.
>
> Whether to amend the operating-point rule is **Rehman's decision and must be pre-registered before any τ is frozen** — no test label has been read, so that is still possible. Note that `cascade` is **not** what DEC-081 would pin, because DEC-081 ranks by cost among points meeting 04 §3.5's floor and τ = 0.00 is the cheapest point there is.

## 6. What happens next

1. Rehman reads this file (DEC-080 delegated the *date* of the freeze, not the operating point).
2. `agentdoctor policy check` must show every mechanical precondition green.
3. `agentdoctor policy freeze` writes the `policy:` block into `configs/frozen.yaml`, hashes both artefacts and tags `policy-freeze-v1`.
4. Only then do Tests A and B get the policy applied — **unchanged** (04 §3.5).

*Fit seed 42; re-running this command on the same database reproduces every number in this file byte for byte apart from the timestamp.*
