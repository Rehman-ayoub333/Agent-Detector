# The third dataset: does the frozen router transfer to real tau2 failures?

**TrajErrBench, tau2-bench part, English edition — 400 real, human-labelled agent failures.** Source `THU-KEG/TrajDebug` at commit `5b04f98`, paper [arXiv:2608.06346](https://arxiv.org/abs/2608.06346). Every test, the choice rule, the measure and the stop condition were fixed in **DEC-099 and committed before the first paid call**; `reports/trajerrbench_check.md` has the free checks and `reports/third_mde.md` the detectable-effect calculation.

## 0. The headline

On **280 held-out runs**, grouped into task groups for every interval:

| | escalation rate | accuracy | cost/run | **Δ vs rate-matched random** | verdict |
|---|---:|---:|---:|---:|---|
| **Test 1** — frozen policy, applied unchanged | 90.0% | 33.9% | $0.006651 | +0.29 [-1.44, +2.06] | **underpowered** (CI contains zero) |
| **Test 3** — Test 3 (a): escalate iff A3 and A6 disagree | 58.2% | 32.1% | $0.004942 | +2.81 [+0.01, +5.59] | **not established** (CI excludes zero, but +2.81 is below the 3.4-point detectable effect) |
| always-cheap | 0.0% | 21.4% | $0.000896 | — | — |
| always-strong | 100.0% | 35.0% | $0.007291 | — | — |
| oracle (ceiling, not achievable) | — | 41.1% | — | — | — |

⚠️ **A CI containing zero is reported as *underpowered*, not as "no effect".** `reports/third_mde.md` puts the smallest detectable gain at **3.4–5.4 points** over 280 runs, recomputed on the real group sizes; an effect smaller than that cannot be separated from zero by this test however real it is.

### What this says, in three sentences

**1. The frozen router does not transfer.** It reaches 33.9% where always-strong reaches 35.0%, at 91% of always-strong's cost — so it is both **less accurate and barely cheaper** — and its routing adds +0.29 points over escalating the same number of runs at random, with an interval that contains zero. **It is paying almost the full price of the strong model for none of the benefit of choosing.** That is the Test A finding reproduced on a completely disjoint set of real failures.

**2. The new router is better but not established.** Candidate (a) gets 32.1% at **68% of always-strong's cost**, and its routing adds +2.81 points over a rate-matched control — about ten times the frozen policy's point estimate. But +2.81 is **below the 3.4-point effect this test was powered to detect**, and its interval's lower bound of +0.01 is a hair from zero. **280 runs cannot establish it.** Under DEC-099 that is where this stops: there is no second candidate set and no re-tuned threshold.

**3. A third of the test set is unroutable in principle.** On **85 of 280 runs (30%) both models blame the same wrong step.** No router that works by comparing two models can help there, and no threshold on either model's confidence can either — the two agree, confidently, and are both wrong. That is the ceiling candidate (a) is working under, and it is a property of the two models rather than of the router.

**Why Test 3's accuracy is *lower* than Test 1's while its Δ is higher, which looks contradictory and is not.** Δ is measured against a control escalating **at the same rate**. At 90% escalation the frozen policy is nearly always-strong, so its accuracy approaches always-strong's while its *choosing* is worth nothing; at 58% candidate (a) is making real choices and makes slightly better ones than chance. The two columns answer different questions: accuracy asks how good the answers are, Δ asks whether the router earned them.

### The headline checked a second way

The main measure has a closed form — `Δ = e × (mean gain inside the escalated set − mean gain overall)` — and the report also recomputes it by **drawing the random control 2,000 times** and subtracting its mean accuracy. Two different arithmetics on the same data:

| test | closed form | by sampling the control | difference |
|---|---:|---:|---:|
| test1_frozen_policy | +0.29 | +0.29 | 0.007 pts |
| test3_chosen | +2.81 | +2.78 | 0.032 pts |

## 1. Test 2 — the early-warning rule

DEC-093 §(h)'s rule, at the two limits it fixed before this dataset existed. The frozen policy escalates **90.0%** of the test set.

| limit | threshold | fires? |
|---|---:|---|
| half-cost | 37.0% | **YES** |
| break-even | 87.0% | **YES** |

## 2. The failure breakdown

DEC-099's four failure categories, plus the cell where the router actually worked — a breakdown with no success row reads as a worse router than the data shows.

| category | test1_frozen_policy | test3_chosen |
|---|---:|---:|
| escalated and it helped (cheap wrong, strong right) | 50 | 40 |
| both wrong (escalated, neither arm had it) | 149 | 103 |
| missed help (not escalated, strong would have fixed it) | 5 | 15 |
| wasted escalation (cheap was already right) | 38 | 10 |
| made worse (escalated, cheap right, strong wrong) | 15 | 10 |
| not escalated, cheap right (correct and free) | 7 | 40 |
| not escalated, both wrong | 16 | 62 |

**The cheap arm alone is right on 60 of 280 runs** and the strong arm on 98. **Both models blame the same wrong step on 85 runs** — the figure DEC-099 asks for, and the one that bounds what any disagreement-based router can do: where two models agree on a wrong answer, no amount of comparing them can tell.

## 3. How Test 3's router was chosen — on calibration, by a rule fixed first

Both candidates were scored on the **120 calibration runs** by the same main measure, and DEC-099's choice rule was applied mechanically. **Winner: candidate (a)** — candidate (a) has the larger point estimate, by 3.78 points.

| candidate | escalation rate | Δ on calibration | 95% CI | cost/run |
|---|---:|---:|---:|---:|
| (a) escalate iff the two cheap models disagree — 0 fitted parameters | 60.8% | +5.51 | [+1.98, +9.03] | $0.005221 |
| (b) policy refitted on calibration, grouped out-of-fold CV | 54.2% | +1.74 | [-2.78, +5.66] | $0.004462 |

Candidate (a)'s cost includes **$0.000323 a run for the second cheap model, charged on every run** — a disagreement needs both answers, so it is paid for on runs that are never escalated too. Leaving that out would make the candidate with an extra model call look like the cheap one.

⚠️ **Candidate (b) is scored out-of-fold and candidate (a) directly, and that asymmetry is deliberate** (DEC-099 states it). (a) has no parameters to hold out; scoring (b) in-fold would set a fitted number against an unfitted one, which is the comparison that flatters the thing being tested.

## 4. What these numbers cannot say

1. **One agent with tools and a simulated user — not a multi-agent team.** Every run has `n_agents = 1`, so the "which agent" half of failure attribution does not exist here and only step attribution is measured.
2. **The labels were produced with model-assisted pre-annotation, and the authors measured the anchoring.** Annotators saw pre-annotations from GPT-5.4, Gemini-3.1-Pro and Claude-Opus-4-6, each given the full trajectory, the gold task specification and the benchmark's own failure information. The paper's Table 4, **on this exact 400-run subset**: Gemini 3.1 Pro **76.8%**, Claude Opus 4.6 **64.5%**, GPT-5.4 **53.2%** exact match with the final human label. **The strongest anchoring points at Gemini, not Claude** — which is worth saying because the natural worry, with a Claude strong arm, runs the other way. The Claude-family concern is still real: 64.5% is far above chance. It is simply not the largest effect present.
3. **Those pre-annotators saw gold outcomes and failure details our arms never see**, so 64.5–76.8% is not a ceiling our arms should be expected to approach.
4. **The English edition is not the edition the paper evaluates** (the source's own `data/README.md`), so no number here is comparable with the paper's, and none is compared.
5. **100 of 400 runs exceed the prompt cap and lose context** (median 10 steps dropped, max 43). Both arms see the same trimmed view, so cheap-against-strong stays like-for-like, but absolute accuracy is bounded by it.

