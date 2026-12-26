# AgentDoctor

**When is a cheap model enough? Cost-aware escalation for failure attribution in LLM multi-agent systems.**

[![CI](https://github.com/Rehman-ayoub333/Agent-Doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/Rehman-ayoub333/Agent-Doctor/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Prompt freeze](https://img.shields.io/badge/prompt%20freeze-v1-informational.svg)](configs/frozen.yaml)
![Status](https://img.shields.io/badge/status-active%20research-orange.svg)

## The result

AgentDoctor works out which agent, and at which step, a failed LLM agent run went wrong, and it
prices that diagnosis instead of reporting accuracy alone. **On planted errors the escalation policy
works**: on the Who&When Pro test set it is 10.8 points more accurate than always calling the strong
model, at 38% of its cost. **On two separate sets of real, human-labelled errors it fails** — on
Who&When and again on a disjoint tool-use benchmark it is *less* accurate than always-strong while
costing about as much, and its routing is worth no more than escalating as many runs at random.

| Test set | Errors | Runs | Router | Always strong | Always cheap | Random, same rate | Cost vs always-strong |
|---|---|---:|---:|---:|---:|---:|---:|
| **Test B** — Who&When Pro | planted | 120 | **90.0%** | 79.2% | 75.8% | 76.7% (at 25%) | **38.1%** |
| **Test A** — Who&When | real | 184 | 33.7% | 35.9% | 23.4% | 34.6% (at 90%) | 103.1% |
| **Test 3** — TrajErrBench (tau2) | real | 280 | 33.9% | 35.0% | 21.4% | 33.6% (at 90%) | 91.2% |

Step-attribution accuracy, one escalation policy frozen before any test label was read and applied
unchanged to all three sets. Confidence intervals, costs per run and the pre-specified verdicts are
in [`reports/m4_results.md`](reports/m4_results.md) (Tests A and B) and
[`reports/third_dataset.md`](reports/third_dataset.md) (Test 3).

## Abstract

When a multi-agent LLM system fails, someone has to work out which agent went wrong and at which
step. Published methods answer that question with large language models and report accuracy while
leaving the cost of the diagnosis itself unmeasured. AgentDoctor treats cost as a first-class
result: a free gradient-boosted step scorer narrows a trace to a handful of candidate steps, a
cheap model diagnoses most runs, and an **escalation policy** sends a run to a strong model only
when the evidence says the cheap answer cannot be trusted. Every number is reported on a cost–accuracy curve rather
than as a single accuracy figure, and the whole study runs under a hard $20 budget with a
list-price ledger behind every call. The work is a BS Computer Science final year project at
Government College University Faisalabad, with a paper draft due March 2027.

> ⚠️ **Novelty correction, 24 December 2026.** An earlier version of this README and of the paper
> claimed that no published study routes between a cheap and a strong judge for failure attribution.
> **That is not true.** [arXiv:2612.08485](https://arxiv.org/abs/2612.08485) (5 December 2026) gates
> an LLM judge behind a rule-based debugger on the same 184 Who&When runs we use, and its §5.5.5
> adds an exploratory **cheap-judge-to-strong-judge cascade**, its §5.5.4 a **random gate** at equal
> call budgets, and its §3.3 a **threshold fixed in advance**. We make **no priority claim**. What
> is particular to this project is narrower and is the only thing we now assert: a **learned**
> policy rather than a constant, **both** models priced in dollars rather than compared by call
> count, and **planted and natural** errors rather than natural alone. That paper could not price
> its cheap judges ("we could not price the cheap judges, so we compare calls") and evaluates
> natural failures only. Full sweep: `reports/novelty_check_2026-12-24.md`.

## Why this matters

Failure attribution is the step between "the agent system failed" and "here is what to change", and
right now it is expensive enough that nobody runs it twice. The published methods reach about
50-55% exact-step accuracy on Who&When by spending *more* frontier-model calls, and several report
no cost at all — so a practitioner cannot tell whether a method is better or merely more expensive,
and a team running a thousand failed traces a week cannot act on any of it. The cheap model here
costs **7.5x less per run** than the strong one and is only **9.0 points** behind it on the
calibration set. If an escalation policy can tell which runs fall in that 9-point gap, diagnosis
becomes something you run on every failure instead of on the ones you can afford. If it cannot,
that is worth knowing too, and this repository is set up to report that outcome with the same care
as a positive one.

## Research questions

| | Question | Measured by |
|---|---|---|
| **RQ1** | How well can a cheap step scorer, with no LLM calls, narrow down the failing step? | recall@k against position-only and rule-based baselines, and against a length-only ablation |
| **RQ2** (main) | Using the scorer's confidence and the cheap model's answer to decide when to escalate, what cost–accuracy trade-off is reachable, compared with cheap-only, strong-only and fixed top-k filtering? | dollars per run against step and agent accuracy, swept over the escalation threshold |
| **RQ3** | On a re-runnable test application, do attribution-guided fixes repair failures more often than simply re-running the task? | fix success rate on the project's own app only |

RQ1 and RQ2 belong to the March 2027 paper. RQ3 belongs to the June 2027 final report.

## Method overview

```mermaid
flowchart LR
    T["Failed run<br/>task + agent steps"] --> S["Step scorer<br/>LightGBM ranker<br/>44 features, no LLM"]
    S --> F["Top-k filter<br/>k = max(2, ceil(0.10 n))"]
    F --> C["Cheap model<br/>Groq gpt-oss-20b"]
    C --> R{"Escalation policy<br/>escalate?"}
    R -- "confident" --> O["Diagnosis<br/>agent, step, failure type"]
    R -- "uncertain" --> G["Strong model<br/>Claude Sonnet 5.5<br/>Message Batches API"]
    G --> O
    O --> L["Cost ledger<br/>tokens and list price per call"]
```

The scorer is trained once and costs nothing to run. The filtered view keeps the task, the agent
list, the scorer's top-k steps and their neighbours, with original step numbers preserved so a
filtered answer stays comparable with a full-log answer. Prompts are capped and trimmed to a
measured token budget, identically for both model arms, so the comparison between them is about
the models and not about the prompt. The escalation policy is the subject of RQ2 and is built in
Milestone 3. Two variants are studied: a **pre-call escalation policy**, which decides from the
scorer's signals alone whether to skip the cheap model entirely, and a **post-call (cascade)
escalation policy**, which reads the cheap model's own answer before deciding.

> ML papers call this a *router* [RouteLLM]; it is a software decision rule, not a network device.
> The code, the CLI (`agentdoctor router ...`), the database values and the split file
> `routerfit.txt` keep the shorter name, because those artefacts are frozen for reproducibility.

## Datasets

| Dataset | Role here | Size used | Source | Licence |
|---|---|---|---|---|
| Who&When | **Test only.** Never trained on, never tuned against. | 184 runs, 4,092 steps | [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) | See the dataset card; not independently recorded in this repository |
| Who&When Pro (text split) | Train, validation, the calibration set (router-fit), prompt development | 6,257 runs, 44,212 steps | [Leoxx/whowhen_pro](https://huggingface.co/datasets/Leoxx/whowhen_pro) | CC BY 4.0 (confirmed on the card, `reports/week1_checks.md` §1.9) |
| ResearchDesk | The project's own re-runnable app, for RQ3 | **Built 24 Dec 2026 (DEC-090); the clean-run pilot has run twice (DEC-094, re-run under DEC-095) — 120 dev-seed runs, no fault injection and no diagnosis yet.** | This repository (`src/agentdoctor/researchdesk/`) | MIT, as the code |
| **TrajErrBench (tau2-bench part, English)** | **The third dataset (DEC-099, 25 Dec 2026): real, human-labelled agent failures, used to ask whether the frozen router transfers.** 120 calibration / 280 test. | 400 runs, 11,709 steps | [THU-KEG/TrajDebug](https://github.com/THU-KEG/TrajDebug) @ `5b04f98`, [arXiv:2608.06346](https://arxiv.org/abs/2608.06346) | **Two, recorded separately:** MIT for TRAJDEBUG's code and its *annotations* (our label); the tau2-bench *task text and trajectories* are **not relicensed** and stay under upstream terms. Research reproduction only; nothing is redistributed (`reports/trajerrbench_check.md` §1) |

Splits are grouped by seed task and stratified by benchmark, so no task appears on both sides of
a split: `train 4376 · val 915 · test 943 · routerfit 100 · promptdev 30 · testB 120 · testA 184`,
plus the third dataset's `third_cal 120 · third_test 280` over 232 task groups.
Raw data is not committed; `data/raw/MANIFEST.json` records every file's size, SHA-256 and the
Hugging Face (or git) commit it came from. 23 runs were excluded for GAIA overlap with the test
benchmark; **the third dataset needed no exclusions — its overlap with both existing datasets is
zero at every band, maximum cosine 0.61.**

> ⚠️ **One agent, not a team.** Every TrajErrBench run is a single LLM agent with tools talking to
> a simulated user, so `is_multi_agent` is False on all 400 and the "which agent" half of failure
> attribution does not exist there. Only step attribution is measured on it.

## Current status

| Milestone | Scope | Share done |
|---|---|---|
| M1 | Data foundation, schema, splits, LLM client, cost ledger, first baselines | 100% |
| M2 | Step scorer, prompt iteration, frozen all-at-once baselines | 100% |
| M3 | Escalation policy and threshold sweep (RQ2) | 100% |
| M4 | Final runs and results | 90% |
| M5 | Paper draft (due 26 March 2027) | 70% |
| M6 | RQ3 and ResearchDesk | 30% |
| M7 | Dashboard | 0% |
| M8 | Final submission | 0% |

**Overall 67.0%; paper track (M1-M5) 91.4%.** `docs/PROGRESS.md` is the authoritative status file. (DEC-059 rule 3's weights: M1 10, M2-M5 15 each, M6-M8 10 each. **This table is the authority**: two prose bullets below it had drifted to 35% for M6 and 60% for M5 and were corrected to match it on 25 December 2026. Nothing in the 25 December session moved a percentage - a withdrawn claim, a dropped experiment and a shortened paper are corrections to work already counted.)

> 🆕 **A third dataset is in flight (DEC-099, 25 December 2026).** 400 real, human-labelled tau2
> agent failures, disjoint from both existing datasets, split 120 calibration / 280 test by task
> group, with the 280 test labels **sealed out of the database** until the Test 3 router is frozen
> and tagged. All three tests, the choice rule, both tie-breaks, the main measure, the recomputed
> detectable effect and the stop-if-it-fails clause were **committed before the first paid call**.
> It does not move a percentage yet: nothing is a deliverable until the test labels are opened and
> `reports/third_dataset.md` carries a result, good or bad.

What those partial numbers do and do not mean:

- **M2 at 100%** - the step scorer is trained, gated and frozen by hash; the prompt is frozen
  (`prompt-freeze-v1`, 13 December 2026, amended once by DEC-088 in the client-side request rate
  only); the strong arm has run on all three sets; and **the cheap arm is now complete on all three
  sets at all three seeds** (calibration 300/300, Test B 360/360, Test A 552/552). The free-tier
  day-at-a-time schedule that put completion at 15 January 2027 ended when the Groq Developer tier
  took effect on 23 December (DEC-086), which raised the pacer from 8,000 to 250,000 tokens a
  minute and turned three weeks of queued calls into one afternoon.
- **M6 at 30% - the pilot has run twice, and the first run measured the harness rather than the
  app.** The advisor read all ten files of the first practice pack and found that **none was a
  reasoning error**: seven had an agent returning an empty reply and three were correct answers
  marked wrong by exact match. Both causes were measured and fixed under **DEC-095** - every one of
  the 66 empty replies had used the full 800-token output ceiling, and the 618 provider 400s came
  from the prompt rather than the request. **The re-run: 40 questions x 3 clean runs, dev seeds
  only, $0.0356 of its $0.60 limit, 0 crashes, 0 technical failures, 0 provider 400s, and 56.7%
  accuracy against 36.7% under bare exact match on the same runs.** But the number the pilot exists
  to produce is bad news for the paired planted-vs-natural design: **only 1 of 40 questions gives
  both a correct and a wrong run**, because 39 of 40 gave the same outcome on all three runs. At
  temperature 0 the app is very nearly deterministic, so that design cannot rest on run-to-run
  variation. Still no fault injection, no diagnosis and no RQ3 measurement - those stay behind
  DEC-091.
  🚨 **Corrected 25 December 2026: both of those figures describe an app that mostly skipped its own
  search.** Counted over all 120 runs (`reports/researchdesk_search_audit.md`, $0): **79 runs
  (65.8%) made no tool request at all**, 40 made one, 1 made two, and **`READ:` was used zero
  times** - `read_paragraph` needs an exact paragraph title and the prompt never listed the ten
  titles. So the 56.7% is, for two thirds of its runs, a measurement of what `gpt-oss-20b`
  remembers about a HotpotQA entity rather than of what three agents do with ten paragraphs. The
  split (43.0% with no search, 82.5% with one) is **not** evidence that searching helps: the
  Researcher chose when to search, so the two groups differ in their questions as well as in their
  behaviour. **Fixed in the app**: the titles are listed, a finding is refused until a search or
  read has returned a paragraph (two re-asks, then `NO-EVIDENCE`, counted separately), and a
  finding must name the paragraph it used - never checked for being the *right* one.
  ⛔ **And then the last trial ran, and the same-app planted-vs-natural experiment is DROPPED**
  (`reports/researchdesk_trial.md`). **DEC-098 fixed five go/no-go limits in code and committed them
  before the run.** 40 questions x 5 runs at temperature 0.7, $0.1202, 1,173 calls. **Four limits
  pass, one of them by eighteen times: 18 of 40 questions give both a correct and a wrong run,
  against 1 of 40 at temperature 0**, with a 97.8% evidence rate, 73.6% accuracy and a median of 5
  steps. **The fifth fails: technical failures 14.5% against a "under 5%" limit**, caused by 170
  `tool_use_failed` refusals - the model emitting a *native* call against a request that sends no
  tool list at all. DEC-095's prompt fix took that to **zero** at temperature 0; the prompt did not
  change and 0.7 brings it back, so **the same knob that bought the pairs re-opened a format failure
  the prompt alone cannot close.** DEC-098's consequence is applied in full: no sixth run, no amended
  limit, no practice pack.
- **M6's earlier 20% - the app and the whole RQ3 apparatus BUILT with every call mocked**
  (DEC-090, 24 December 2026, build only). Three agents, three local tools, fault injection
  F1-F7, 03 §3.5's five admissibility checks, replay with the fault kept active, the Fixer on
  04 §4.2's fixed guard menu and the re-run verifier of 04 §4.3 - **55 tests, every model call
  mocked, $0 spent, and a test that greps the source to prove no module can reach a
  provider.** No seed has been sampled and no trace exists, so the 80% that remains is the
  measurement. **DEC-091 fixes RQ3's analysis plan and success rule before any of it runs.**
- **M3 at 100% - the escalation policy is FROZEN and has now been APPLIED** (`policy-freeze-v1`,
  22 December 2026): the
  post-call cascade at **τ = 0.80**, written into `configs/frozen.yaml` with the sha256 of both
  calibration artefacts and tagged on the commit that holds it. Everything it needed is in place:
  both filtered arms complete on the calibration set (A4 on 18 December, A3 on 21 December at
  100/100 with 1.0% abstentions), the calibration procedure built to the frozen specification and
  run for real (`agentdoctor router fit`, offline, no test label read), both policies fitted with
  5-fold cross-fitted probabilities, the threshold swept 0 to 1 in steps of 0.01, every point
  priced from the ledger by arm, and each policy matched against a random-escalation control at its
  own rate. The ten mechanical preconditions are checked by `agentdoctor policy check`, not
  recalled (`docs/FREEZE_CHECKLIST.md`). It reached **100% on 23 December**, when the frozen policy
  was *applied* to both test sets without being refitted - which was the one thing still missing.
- **M4 at 90%** - **all twelve arm-by-set cells are ready** (`agentdoctor analysis --dry`), the
  **test sets were opened on 23 December 2026 under DEC-084**, recorded and committed before any
  metric was computed, and the pre-specified analysis has run: `reports/m4_results.md`. The
  headline has since been **independently recomputed** by `scripts/verify_m4.py`, which re-derives
  both test sets from the database and the frozen coefficients **without importing the analysis
  code**, and every figure agrees to its published precision. **F1 and F2 are drawn**
  (`reports/figures/`, PNG + PDF). What remains is the 1 February novelty re-check and the
  28 February M4 freeze.
- **M5 at 70%** - **the draft is complete: all nine sections are written and there are no
  placeholders left.** The abstract and introduction are framed around the split result and the
  transfer lesson; §5.4-§5.6 carry the test-set results; **§5.7 diagnoses the out-of-domain failure
  and is fenced as post-hoc exploratory**; §7 leads with the transfer failure as limitation 1; §8
  is written. All 28 references are in place with every arXiv ID verified against the arXiv API
  (`reports/reference_check.md`), and §9 carries all three disclosed deviations. What remains is
  revision, the supervisor pass and the 26 March gate.

The test sets are open as of 23 December 2026 (DEC-084). Every test-set number in this README comes
from `reports/m4_results.md` and none of it was changed after it was seen.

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

![Cost against accuracy on both test sets](reports/figures/f1_cost_accuracy.png)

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

![Where the guilty step falls, in domain against out of domain](reports/figures/f2_label_position.png)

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

## Cost control

The budget is a hard constraint, not an estimate.

- **$20 total cap**, enforced in code: every call is projected before it is made and refused if it
  would breach the cap or its per-experiment allowance.
- **One entry point.** All model calls go through a single function that checks the budget, caches
  the response, and writes a row to the ledger whether the call succeeds or fails.
- **List-price accounting.** Reported cost is always the published list price, with dated prices in
  `configs/pricing.yaml` carrying their source URL and check date, so a provider's repricing
  cannot silently rewrite history. Batch-API calls are costed at the batch list price.
- **Spent so far: $8.6678 of $20** across 7,057 calls, leaving $11.3322. By model:
  `claude-sonnet-5-5` $5.5938 (964 calls, at the Batch API's half price, reconciled against the
  provider's own figures to the cent), `openai/gpt-oss-20b` $2.3748 and `openai/gpt-oss-120b`
  $0.5989, plus $0.1003 on a model retired in December. Per purpose: `test_arms` $6.3785 of its
  $8.00 cap and `routerfit_arms` $1.6648 of its $3.00. **No per-purpose cap has been breached.**
  Every one of the 2,292 calls that finished the experiment on 23 December was dry-run against its
  cap first.
- ⚠️ **The per-purpose caps no longer sum to $20, and that is recorded rather than tidied away.**
  DEC-004's original six do (and still do); DEC-099 added three more worth $7.19 for the third
  dataset, so the column totals $27.19. **A per-purpose cap can only ever refuse a call sooner
  than the global one, never later**, so an over-summing column cannot let money escape — it can
  only make two groups compete for the same dollar, which the $20 global cap then settles. Three
  tests pin all of that. The four *finished* purposes are deliberately not shrunk to make the
  column add up, because a cached replay still projects its worst case before it reaches the
  cache, and a cap trimmed to exactly what was spent would refuse a $0.0000 re-run of a frozen arm.
- **The cheap model's $2.1280 was list price on a free tier until 23 December, and is real money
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

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies are fully pinned.

```bash
git clone https://github.com/Rehman-ayoub333/Agent-Doctor.git
cd Agent-Doctor
uv sync                        # installs the pinned environment

cp .env.example .env           # then open .env and paste your keys
uv run agentdoctor keys        # reports set / missing / placeholder, never the value

uv run pytest                  # the full suite; live API tests are skipped by default
uv run ruff check .
```

Two keys are needed, and only for the arms that call a model:

| Variable | Used for | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | the cheap arm (`openai/gpt-oss-20b`) | [console.groq.com](https://console.groq.com/keys) |
| `ANTHROPIC_API_KEY` | the strong arm (`claude-sonnet-5-5`, Batch API) | [platform.claude.com](https://platform.claude.com/) |

Keys live only in `.env`, which is git-ignored and never read into a log or a report.

Useful commands, none of which spend money unless stated:

```bash
uv run agentdoctor data download         # fetch both datasets into data/raw/
uv run agentdoctor data build            # parse into SQLite, remove overlap, write splits
uv run agentdoctor scorer run --shift-checks   # train and evaluate the step scorer ($0)
uv run agentdoctor scorer score          # rebuild step_scores from the frozen scorer ($0)
uv run agentdoctor baselines             # the no-LLM baselines ($0)
uv run agentdoctor cue-controls          # the RQ1 cue-controlled baselines ($0)
uv run agentdoctor leak-scan             # the is_injected marker count per split ($0)
uv run agentdoctor router headroom       # reference escalation policies, calibration set ($0)
uv run agentdoctor data backfill-arm     # attribute old ledger rows to an arm ($0)
uv run agentdoctor freeze                # verify the freeze; non-zero on a violation
uv run agentdoctor budget                # spend so far, by purpose and by model
uv run agentdoctor arms run --arm A1 --set promptdev --dry-run   # project a run, call nothing
```

### See one diagnosis

To look at a single trace and the diagnoses already stored for it, with no API call and no cost:

```bash
uv run python scripts/callforge_show_diagnosis.py
uv run python scripts/callforge_show_diagnosis.py bigcodebench_macnet_0005
```

It opens the local database read-only and prints the trace, the scorer's ranking and what each
model arm answered. It needs `agentdoctor data build` to have been run first, because the database
is not committed.

## Repository layout

| Path | Contents |
|---|---|
| `src/agentdoctor/` | the package: data loading, scorer, diagnosis arms, LLM client, cost ledger, CLI |
| `docs/` | the specification and the decision log; `PROGRESS.md` is the status file |
| `configs/` | model roles, dated prices, and `frozen.yaml` (the prompt freeze) |
| `prompts/` | the frozen prompt and its few-shot examples |
| `reports/` | generated reports; every number quoted elsewhere comes from here |
| `tests/` | the test suite, including the freeze hash check |
| `data/` | datasets and the SQLite database (contents git-ignored, manifest committed) |
| `models/` | trained scorer artefacts |
| `results/` | experiment outputs |
| `app/` | reserved for ResearchDesk (RQ3, from April 2027) and the dashboard; empty so far |
| `logs/` | JSONL run logs (git-ignored) |
| `scripts/` | standalone helpers: the daily runner's scheduled task, the diagnosis viewer |
| `.github/` | CI workflow, issue templates, pull-request template |

Repository documentation: [CONTRIBUTING.md](CONTRIBUTING.md) (setup, tests, commit style),
[SECURITY.md](SECURITY.md) (how keys are handled and how to report a problem),
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md) (milestones and the
decisions behind them) and [CITATION.cff](CITATION.cff).

## Reproducibility notes

- **The prompt and the trained scorer are frozen, and the freeze is enforced.**
  `configs/frozen.yaml` records the SHA-256 of both prompt files and all four scorer artefacts; a
  paid run verifies them before spending anything, and the test suite repeats the hashes
  independently of the manifest, so editing a file *and* updating the manifest still fails. The
  output budgets, retry limits, pacing, prompt cap and filter width are frozen alongside, because
  each of them changes what the model sees. Verify with `agentdoctor freeze`.
- **Rebuilding never retrains.** `agentdoctor scorer score` repopulates the stored step rankings by
  loading the frozen model, never by refitting it, and a test reads that module's source to make
  sure it cannot. The frozen hashes still verifying after a rebuild is what proves it.
- **Deterministic where it can be.** Splits use seed 42 and their SHA-256 sums are committed and
  reproduced byte-identically; the scorer's grid search, PCA and scaler are fitted on the training
  split only. `temperature` is **not sent** to the strong model: Claude Sonnet 5.5 rejects a
  non-default sampling parameter, so determinism rests on the lowest effort setting and a strict
  JSON schema instead.
- **Results are not re-run to look better.** Reports are rebuilt from the database rather than from
  a transcript, so any number can be regenerated for free and traced to the calls that produced it.
  Failed calls stay in the ledger at $0 with their provider error text.
- **Test metrics are withheld by rule** until after the escalation-policy freeze, so no modelling choice can be
  made while a test number is visible.

## Roadmap

| Date | Milestone |
|---|---|
| **Done 18 December 2026** | A4, the strong filtered arm, on the calibration set (100/100) |
| ~21 December 2026 | A3, the cheap filtered arm, on the calibration set — **complete 21 December, 100 of 100, 1.0% abstentions** |
| 15 January 2027 | Cheap arm finishes all three seeds on the free tier (estimated, one day at a time) |
| As soon as A3 is complete | Escalation policy fitted and threshold swept; **the policy freeze now happens when its inputs exist, not on a fixed date** (DEC-080), with **7 February 2027** kept as the deadline. `docs/FREEZE_CHECKLIST.md` lists the preconditions; `agentdoctor policy check` verifies them |
| 1 February 2027 | Novelty re-check against new publications |
| 8 – 28 February 2027 | Final runs on Who&When and Who&When Pro; **results frozen 28 February** |
| **26 March 2027** | **Paper draft (RQ1, RQ2)** |
| April–May 2027 | ResearchDesk and the fix-and-rerun loop (RQ3) |
| May 2027 | Dashboard |
| **June 2027** | **Final report and submission** |

## Citation

The paper is in preparation and is not yet citable. Until it appears, please cite the software.
GitHub reads [`CITATION.cff`](CITATION.cff), so the *Cite this repository* button on the sidebar
gives you APA or BibTeX directly; that file is the authoritative metadata and the BibTeX below is
kept in step with it by hand.

```bibtex
@misc{ayoub2027agentdoctor,
  author       = {Ayoub, Rehman},
  title        = {AgentDoctor: Cost-Aware Escalation for Failure Attribution
                  in LLM Multi-Agent Systems},
  year         = {2027},
  note         = {BS Computer Science final year project,
                  Government College University Faisalabad. Paper in preparation.},
  howpublished = {\url{https://github.com/Rehman-ayoub333/Agent-Doctor}}
}
```

## Licence

Code is released under the [MIT Licence](LICENSE). The datasets keep their own licences; see the
Datasets table above.

## Author

**Rehman Ayoub** — BS Computer Science, Government College University Faisalabad (2026–27).
GitHub: [@Rehman-ayoub333](https://github.com/Rehman-ayoub333) ·
Repository: [Agent-Doctor](https://github.com/Rehman-ayoub333/Agent-Doctor)

---

*History: the strong arm originally used a Gemini model. It was replaced in December 2026 because
the free tier allowed 20 requests per day and the paid tier required a prepayment larger than the
project's entire budget (DEC-064).*
