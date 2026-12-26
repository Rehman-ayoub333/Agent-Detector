# AgentDoctor — results in full

Every number here comes from a file in `reports/`, which is generated from the database rather than
from a transcript. This file holds the detail that used to sit in `README.md`; the front page keeps
the headline table and links here. Section text is moved **unchanged** apart from two image paths,
which gained a `../` so they resolve from `docs/` — where a sentence says "this README" or "above",
it means this page.

Back to the front page: [README.md](../README.md).

---

## Results

> **The test sets were opened on 23 December 2026 (DEC-084), and the headline result is split.**
> The project's own rules held every test metric back until the escalation policy was frozen
> (`policy-freeze-v1`, 22 December) **and** until all twelve pre-specified analysis inputs
> existed. Both conditions were met on 23 December; DEC-084 was recorded and committed *before any
> metric was computed*, so its position in git history is checkable. The frozen policy was
> **applied, never refitted**, and nothing — τ, the margin, the baselines, the selection rule — was
> changed after the numbers were seen.

### RQ2: the frozen escalation policy on both test sets

Post-call cascade, **τ = 0.80**, frozen on the calibration set before any test label was read.
Source: `reports/m4_results.md`. Seed 0 is the headline because τ was selected on seed 0; the other
two seeds agree to within 1.6 points and change no verdict.

| | **Test B** (WWP-test, n = 120) | **Test A** (Who&When, n = 184) |
|---|---|---|
| cheap arm (A3) | 75.8% [68.3, 83.3] | 23.4% [17.4, 29.9] |
| strong arm (A4) | 79.2% [71.7, 85.8] | 35.9% [28.8, 42.9] |
| **AD-cascade (frozen)** | **90.0% [84.2, 95.0]** | **33.7% [27.2, 40.8]** |
| escalation rate | 25% | 90% |
| cost as % of always-strong | **38.1%** | **103.1%** |
| Δ vs always-strong | **+10.8 [+5.0, +16.7]** | **−2.2 [−4.9, +0.0]** |
| beats random escalation at the same rate? | **yes** (90.0% vs 76.7%) | **no** (33.7% vs 34.6%) |
| pre-specified criterion | **PASS** | **FAIL (non-inferior)** |

**On Test B the method works**: 10.8 points *more* accurate than always calling the strong model, at
38% of its cost. **On Test A it fails its own criterion** — it escalates 90% of runs, ends up more
expensive than always-strong, and does not beat a random control at that rate, which is a null and
is reported as one.

### The third dataset: the frozen router fails again (DEC-099, 25 December 2026)

A third benchmark asks whether Test A's failure is a property of *that benchmark* or of the
*method*. **400 human-labelled failures from a tool-use agent benchmark disjoint from both of the
others** — maximum cosine **0.61** against Who&When and against Who&When Pro — split **120
calibration / 280 held out** by task group, with the held-out labels **sealed out of the database**
behind a committed sha256 until the analysis was frozen and tagged. Every test, the choice rule,
both tie-breaks, the measure, the detectable effect and a stop condition were **committed before the
first paid call** (DEC-099). Source: `reports/third_dataset.md`.

| On 280 held-out runs | escalation | accuracy | cost/run | Δ vs rate-matched random |
|---|---:|---:|---:|---:|
| **Test 1** frozen policy, applied unchanged | 90.0% | 33.9% | $0.006651 | **+0.29 [−1.44, +2.06]** |
| **Test 3** locally fitted rule (chosen on the 120) | 58.2% | 32.1% | $0.004942 | **+2.81 [+0.01, +5.59]** |
| always-cheap | 0% | 21.4% | $0.000896 | — |
| always-strong | 100% | 35.0% | $0.007291 | — |
| oracle (not achievable) | — | 41.1% | — | — |

**The frozen router fails again, in the same expensive direction**: 33.9% against always-strong's
35.0% at **91% of its cost**, with routing worth +0.29 points over escalating as many runs at random
and an interval containing zero. **Two benchmarks of natural failures, two failures of the same
frozen artefact** — which is what moves the claim from "it failed on Who&When" to "it did not
transfer".

**Test 2 fires, from the inputs alone and before any label is read.** The rate-based early-warning
rule (37.0% half-cost, 87.0% break-even, both fixed in advance) flags at 90.0% that this policy
costs more than always-strong. Every signal it reads is a property of the input or of the cheap
model's own output, which is why it can be computed on a sealed test set.

⚠️ **Test 3 is reported as NOT ESTABLISHED, not as a win.** Its +2.81 points is roughly ten times the
frozen policy's, at two-thirds of always-strong's cost — but it is **below the 3.4-point effect the
pre-specified power calculation says 280 runs can detect** (`reports/third_mde.md`, computed before
any arm ran), and its lower bound of +0.01 is a hair from zero. **Local tuning moved the number in
the right direction and proved nothing.** Under DEC-099 that is where it stops: no third candidate,
no re-tuned threshold.

**One number bounds any method of this shape: on 85 of 280 runs (30%) both models blame the same
wrong step.** They agree, confidently, and are both wrong — a property of the two models, not of the
router.

**Both headline figures were recomputed by different arithmetic** — closed form, and by drawing the
rate-matched control 2,000 times — agreeing to 0.03 points.

**What this dataset cannot say** is in `reports/third_dataset.md` §4 in full: one agent with tools
rather than a team; labels produced with model-assisted pre-annotation whose measured anchoring
points at **Gemini (76.8%)** rather than at the Claude family our strong arm belongs to (64.5%); the
English rather than the evaluated Chinese edition; and **100 of the 400 runs over the prompt cap**,
with the strong arm abstaining on 11 of 120 calibration runs and naming the trimmed steps as the
reason. ⛔ **A planned side comparison with a larger model stopped at its spending cap and has no
accuracy figure** (`reports/third_opus_stopped.md`).

**The cause is measured, not guessed.** The frozen step scorer's recall@3 is 97.0% [95.8, 98.1] on
validation and 96.0% [92.0, 99.0] on the calibration set, but **35.4% [28.2, 42.5] on Test A**, and
five of the nine escalation signals depend on that scorer. An escalation policy inherits the
distribution shift of whatever it escalates on.

**The cue-controlled baselines say the same thing about RQ1, and we report it.** On Test A the
frozen scorer's recall@1 is **5.5% [2.2, 8.8]**, *below* the trivial always-first-step baseline at
**11.0% [6.6, 16.0]**. Our RQ1 claims are in-domain claims and do not transfer.

**The headline has been independently recomputed.** `scripts/verify_m4.py` re-derives both test
sets from the database and the frozen coefficients **without importing the analysis code**, and
every figure above agrees to its published precision.

![Cost against accuracy on both test sets](../reports/figures/f1_cost_accuracy.png)

### Why it failed out of domain (post-hoc, exploratory, **not pre-specified**)

Computed after the sets were opened and after the headline was known; it diagnoses the result and
revises nothing. Source: `reports/m4_exploratory.md`.

⚠️ **The diagnosis is partial, and the headline of this section is a signal-set claim, not a scorer
claim.** The frozen scorer's collapse is the one component failure we measured — but a policy built
only from the four signals that **never touch** the scorer also fails to beat its own rate-matched
control on Test A (23.9% against 25.9%). **What the evidence supports is that the escalation signal
set as a whole did not transfer**, with the scorer the part of it we can put a number on. It does
**not** establish the scorer as the cause.

| | in domain | Test A (out of domain) |
|---|---|---|
| guilty step in the **last** third of the log | 69.7% (val) · 66.7% (Test B) | **23.8%** |
| guilty step in the **first** third | 9.3% (val) · 10.8% (Test B) | **45.3%** |
| median `p̂` (the policy's own confidence) | 0.925 (Test B) | **0.389** |
| frozen scorer recall@3 | 96.0% (calibration) | **35.4%** |

* **The threshold is not the problem.** Swept across the whole pre-specified grid, the best τ on
  Test A scores 35.9% — which is just always-strong. **No threshold recovers the result.**
* **Removing the scorer makes it worse**, not better: −9.8 points on Test A, −10.8 on Test B — so
  dropping it is not a repair. **It is not evidence that the signals work out of domain either, and
  an earlier version of this bullet said it was.** The two policies escalate 20.1% and 89.7% of Test
  A runs, and against random escalation **matched to its own rate** the frozen policy clears the
  control at **0 of the 101** pre-specified τ values on Test A (33.7% against 34.6% [32.6, 37.0] at
  τ = 0.80, p = 0.859) and at **71 of 101** on Test B (90.0% against 76.7% [72.5, 80.8], +13.3
  points). +8.7 of those 9.8 points are what the rate alone buys; held to the same 37 escalations
  the two policies score **identically** on Test A (23.9% each, +0.0 [−2.2, +2.2]), both *below*
  chance. The AUROC of `p̂` for the target that decides whether escalating pays — *strong right and
  cheap wrong*, where **below** 0.5 is informative — is **0.091** [0.044, 0.149] on Test B and
  **inverted at 0.624** [0.527, 0.721] on Test A: out of domain the policy escalates the runs least
  likely to benefit.
* **It is a targeting failure, not an impossible set.** The frozen policy's own 33.7% was reachable
  by escalating **10.3%** of runs at 23.8% of always-strong cost, against the 89.7% and 103.1% it
  spent — identical accuracy for **4.3× the money**. The real ceiling is the benchmark: **107 of
  184 Test A runs are answered wrongly by both arms.**

* **A third of Test A was unanswerable before any model was called.** Both arms read the
  scorer-filtered view, and on Test A the guilty step is inside that view for only **65.7%** of
  runs, against 96-97% in domain. (Confirmed with the frozen scorer by
  `scripts/verify_filter_visibility.py`, after a separate diagnostic run with a 24-feature proxy
  scorer put it at 62.4%.) **But measured, the filter's cost is small and not
  distinguishable from zero**: both arms were also run on the *full* log, and the strong arm
  reaches **38.0%** there against **35.9%** filtered, a paired **-2.2 [-7.6, +3.3]**. Filtering
  destroys ~10 answerable runs and *gains* ~5 points where the guilty step survives, and the two
  nearly cancel. The benchmark, not the filter, is the binding constraint.
* **A SECOND CHEAP MODEL DOES NOT RESCUE IT** (`reports/second_cheap_model.md`, DEC-093,
  post-hoc, $0.5989). Re-running the cheap arm with `openai/gpt-oss-120b` - same frozen prompt,
  same filtered view, one seed, strong answers reused - makes it a **better diagnoser on its
  own (+6.0 / +7.1 / +8.3 points** on calibration / Test A / Test B) at about **1.9x the price
  per run**, and **changes neither verdict**: out of domain the no-fit rule reaches **34.2%
  [27.7, 41.3] at 112.0% of always-strong and still does not beat a rate-matched random
  control** (-1.0 points, p = 0.900), while in domain it reaches 90.0% and beats its control by
  +6.8. ⚠️ Both cheap models are `openai/gpt-oss-*` on one provider, so this answers *does the
  SIZE matter* and **not** *does the CHOICE matter*.
* **There is still nowhere clean to test the transfer question, and we checked all three
  candidates** (`reports/fresh_dataset_check.md`, `reports/traceelephant_check.md`; metadata only,
  no model scored, $0). **TraceElephant** has the right labels and reuses **135 of its 220
  questions** from Who&When verbatim. **SymFail**'s WebArena half (462 of 536 trajectories) is
  genuinely fresh, but **31 of the 33 AssistantBench dev questions it also uses are verbatim in
  Test A**, it carries **no responsible-agent label at all**, and 18% of its labels sit on a
  `final_result` node rather than a step. **AgentFail** has **no licence of any kind** and is
  low-code platform workflows rather than agent conversations.
* ⚠️ **A correction to our own data description, found by that check: Who&When Test A is not
  GAIA-only.** **31 of its 142 distinct questions (21.8%), covering 56 of 184 runs (30.4%), are
  AssistantBench *dev* tasks**, verbatim. It changes **no result** — Test A is held out and Who&When
  Pro is measurably clean of both AssistantBench splits (0 verbatim, max cosine 0.251) — but it
  changes what counts as a *fresh* set, and `docs/03_data_spec.md` §2 and the paper's §3.1 now say
  so.
* **Natural failures are rankable — the frozen scorer's failure is consistent with its training
  source, not with an impossible task** (exploratory, DEC-089). Cross-validated *on* natural
  failures - folds grouped by question, PCA fitted inside each training fold, fixed settings, 10
  repeats - the same features reach **30.7% recall@1** against the frozen scorer's **5.5%**, which
  is **below chance (9.5%)**. It does **not** isolate "planted against natural" as the cause:
  changing the training corpus also changes log length, agent count, format and harness, and this
  experiment moves all of them at once. These are cross-validated numbers on an opened test set and
  are **not** a performance claim; scorer v1 is unchanged and still the only scorer in the pipeline.
* **There is nowhere clean to test the fix yet.** TraceElephant, the obvious fresh natural-failure
  benchmark, reuses **135 of its 220 questions verbatim from Who&When**, leaving 41 fresh
  question-answering traces - too few for a pre-specified headline
  (`reports/traceelephant_check.md`).

![Where the guilty step falls, in domain against out of domain](../reports/figures/f2_label_position.png)

### Earlier, in-domain results

What follows is: diagnosis results on 30 prompt-development traces, step-scorer results on the
validation split, and the calibration the policy was fitted on. All in-domain, and all labelled as
such.

Every result below, at a glance — **split, size and what it is allowed to support**:

| Result | Split | n | Status |
|---|---|---:|---|
| Diagnosis accuracy, both arms | prompt-dev (a sample of validation) | 30 | in-domain, **not test** |
| RQ1 step-scorer ranking | validation | 915 | in-domain, **not test** |
| Escalation headroom | calibration set (router-fit) | 100 | exploratory, full-log arms, **not test** |
| The escalation calibration (frozen τ) | calibration set (router-fit) | 100 | fitted on this set, **not test** |
| **RQ2 escalation result, frozen policy applied** | **Test B** (WWP-test) | **120** | **test set, opened 23 Dec 2026 under DEC-084** |
| **RQ2 escalation result, frozen policy applied** | **Test A** (Who&When) | **184** | **test set, opened 23 Dec 2026 under DEC-084** |
| **RQ1 scorer vs DEC-071 baselines** | **Test A** (Who&When) | **184** | **test set, out of domain** |

Diagnosis on the 30 prompt-development traces, with 95% bootstrap confidence intervals
(`reports/prompt_dev.md`):

| System | Step exact | Agent | Invalid / abstain |
|---|---|---|---|
| Cheap arm (`gpt-oss-20b`) | 66.7% [50.0, 83.3] | 73.3% [56.7, 90.0] | 0% |
| Strong arm (`claude-sonnet-5-5`) | 80.0% [63.3, 93.3] | 86.7% [73.3, 96.7] | 0% |
| B1 heuristic baseline | 26.7% [10.0, 43.3] | 40.0% [23.3, 56.7] | — |
| B0 last-step prior | 23.3% [10.0, 40.0] | 36.7% [20.0, 53.3] | — |
| B0r random step | 10.0% [0.0, 23.3] | 30.0% [13.3, 46.7] | — |

### RQ1: the step scorer against cue-controlled baselines

Validation split, 915 runs, no LLM calls and no cost. Recall@1 with a 95% bootstrap confidence
interval over runs. Every row is a ranking over the run's steps, measured with the same code, so
the rows are comparable. Reported twice: on all runs, and on the 840 runs whose text carries no
injection-harness marker (see Research integrity below). Source: `reports/rq1_baselines.md`.

| Row | recall@1 (all runs) | recall@1 (leak-free) |
|---|---|---|
| Always-first step (arXiv:2610.16661) | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Always-last step (arXiv:2610.16661) | 36.3 [33.2, 39.4] | 39.6 [36.2, 42.8] |
| B0, position prior | 37.1 [34.0, 40.2] | 40.4 [37.1, 43.6] |
| B1, rules then B0 | 38.1 [35.0, 41.2] | 40.5 [37.2, 43.7] |
| Scorer without text features (14 of 44) | 58.4 [55.1, 61.7] | 59.1 [55.8, 62.3] |
| Length-only ablation (3 features) | 62.8 [59.7, 65.9] | 64.6 [61.4, 67.8] |
| **Step scorer (LightGBM, 44 features)** | **84.6 [82.2, 86.9]** | **86.4 [84.0, 88.7]** |
| TF-IDF plus logistic regression (arXiv:2610.17747) | **90.5 [88.5, 92.3]** | **90.1 [88.1, 92.1]** |

Three findings are reported here rather than left for a reviewer to notice:

1. **A TF-IDF bag of words beats the step scorer**, 90.5 against 84.6 at recall@1, with
   non-overlapping intervals. No position, no embeddings, no gradient boosting. The published
   audit arXiv:2610.17747 predicts exactly this on Who&When Pro and it reproduces here. The
   scorer's recall is therefore not evidence that the scorer understands the failure.
2. **Most of the recall survives with no text at all.** Position, agent and step-kind features
   alone reach 58.4, which is 69% of the full scorer's recall@1. Reading the text is worth at most
   26 points on top of trace shape, and that is an upper bound rather than a measurement, because
   position is itself a cue.
3. **These are in-domain numbers.** The same B0 baseline that reaches 36.9% on this validation
   split reaches 2.7% on Who&When, so the out-of-domain figure will be substantially lower.

### Headroom for escalation (calibration set (router-fit), 100 runs, no marker present)

What escalation could gain, measured from answers already paid for, at ledger list prices. The
escalation decision is per run. Source: `reports/router_headroom.md`.

| Reference policy | Step accuracy | Escalation rate | $ per run | Share of always-strong cost |
|---|---|---|---|---|
| Always cheap | 76.0 [67.0, 84.0] | 0% | $0.000848 | 13.3% |
| Always strong | 85.0 [78.0, 92.0] | 100% | $0.006368 | 100% |
| Oracle policy (uses the label; unreachable) | 91.0 [85.0, 96.0] | 24% | $0.002173 | 34.1% |
| Random policy at the same 24% rate | 78.0 [70.7, 85.1] | 24% | $0.002173 | 34.1% |

The strong model costs 7.5 times the cheap one per run, and the gap escalation has to work with is
9.0 points. The oracle sits 6.0 points above always-strong, because the cheap model gets some runs
the strong model misses. At 100 runs the oracle's interval and the random control's interval
overlap, so the calibration set alone cannot distinguish a good policy from a lucky one. **An exploratory
fit was run and is reported as no evidence that the signals work**: it clears the project's
threshold rule only because always-cheap is already at 99.3% of that threshold, it gains 1.0 point
by escalating 5 to 6% of runs, and it lands inside the random control's interval.

### The escalation calibration (calibration set (router-fit), 100 runs) — FROZEN 22 December 2026

The filtered arms the policy actually routes between, A3 → A4, fitted by `agentdoctor router fit`.
Offline, no API call, no test label read. Source: `reports/escalation_calibration.md`.

| Policy | Step accuracy | Escalation rate | $ per run | Share of always-strong cost |
|---|---|---|---|---|
| Always cheap (A3) | 75.0 [66.0, 83.0] | 0% | $0.000742 | 13% |
| Always strong (A4) | 82.0 [74.0, 89.0] | 100% | $0.005717 | 100% |
| Oracle policy (uses the label; unreachable) | 89.0 [83.0, 95.0] | 25% | $0.001986 | 35% |
| Random policy at the same 25% rate | 76.8 [69.3, 83.8] | 25% | $0.001986 | 35% |
| **Post-call cascade at τ = 0.80 (FROZEN)** | **87.0 [80.0, 93.0]** | **30%** | **$0.002457** | **43%** |
| Random policy at that same 30% rate | 77.2 [70.0, 84.2] | 30% | $0.002457 | 43% |

**The escalation signals work on this set: the cascade at τ = 0.80 scores 5 points above the strong
model while spending 43% of its cost** (Δ vs always-strong **+5.0 [+0.0, +10.0]**, paired, so it
clears the −5 point non-inferiority margin), and it beats random escalation at the same rate
(87.0 against 77.2).

**The policy is frozen** — `policy-freeze-v1`, 22 December 2026, commit `a0b0cd6`. The `policy:`
block in `configs/frozen.yaml` pins τ = 0.80, `cascade: true`, and the sha256 of both calibration
artefacts, so τ stays re-derivable from bytes a reader can check. Test metrics come next, and not
before (DEC-060).

**One deviation is disclosed with it.** Two of the project's own frozen documents specified the
operating point differently, and on this data they chose differently. The system specification's
rule (04 §3.5: the cheapest τ scoring at least 90% *of* the strong arm's accuracy) selects
**τ = 0.00** — escalate nothing — because 90% of 82.0% is a 73.8% floor the cheap arm clears on its
own at 75.0%. That point is not a router, its random-escalation control is identical to it by
construction, and its Δ of **−7.0 [−16.0, +2.0]** fails the project's own non-inferiority bar. The
master specification's success criterion — most accurate τ at ≤ 50% of always-strong cost, required
to beat the random control — selects the cascade at τ = 0.80 instead. **DEC-082 resolved the
conflict in favour of the master specification, before any test label was read, and nothing was
refitted:** both points were already on the pre-specified τ grid. Both rules and both policies are
reported in `reports/escalation_thresholds.json` and in the paper's §9.

## Research integrity

Two things found in this project's own data are reported here because a reader should not have to
find them in a decision log.

**A label marker inside the model's input.** The string `'is_injected': True` appears in the step
text that both the scorer and the language models are shown, on the labelled step, in the `debate`
and `dylan` frameworks - those serialise the fault-injection harness's own flags into a step's
content. It was found by printing the strongest coefficients of the TF-IDF baseline above. Counts
from `agentdoctor leak-scan`, a pure string match that reads no labels:

| Set | Runs | Carrying the marker | Share |
|---|---|---|---|
| train | 4,376 | 420 | 9.6% |
| val | 915 | 75 | 8.2% |
| Who&When Pro test | 943 | 102 | 10.8% |
| calibration set (router-fit), prompt-dev, Test A, Test B | 434 | 0 | 0% |

**Both test sets are clean by construction, not by luck.** Test A is Who&When, a different dataset
with natural failures and no injection harness. Test B is the Who&When Pro multi-agent sample, and
every `debate` and `dylan` run in the database is single-agent, so the two affected frameworks are
structurally excluded from it. The marker is deliberately **not** stripped, because removing it
would change the text a frozen prompt renders and invalidate completed, paid-for runs for no
test-set benefit; instead every affected metric is reported twice, as above.

**And the honest correction:** removing the marked runs makes the scorer *better*, not worse
(84.6 to 86.4). The scorer was not leaning on the marker. What survives is the first finding in
RQ1 above, which is about surface cues in general and not about this one string.

