# PROPOSAL (DROPPED) — planted vs natural errors inside ResearchDesk

> ⛔ **DROPPED on 25 December 2026 under DEC-098. This document is kept as the record of a design
> that was tested and did not survive its own go/no-go limits. It was never a decision, was never
> locked, and must not be cited as one.**
>
> **Why the file is called this.** It used to be `PROPOSED_DEC-093_same_app_experiment.md`, which
> clashed with the real **DEC-093** — Rehman's 24 December decision to run a second cheap model,
> an entirely different thing. Renamed on 25 December 2026 so that the two cannot be confused;
> **every reference to "PROPOSED DEC-093" in a dated report or decision entry is left exactly as
> written**, because those record what was said on the day they were written.
>
> ### What killed it, in the order the evidence arrived
>
> 1. **The first pilot (DEC-094) measured 4 of 40 questions with both outcomes**, which §4.1a below
>    already records as thin.
> 2. **The DEC-095 re-run measured 1 of 40**, because at temperature 0 the app is very nearly
>    deterministic: the pair rate was a property of the sampling setting, not of the questions.
> 3. **The 25 December audit found that 79 of those 120 runs never requested a paragraph at all**
>    (`reports/researchdesk_search_audit.md`), so the app was not even doing the retrieval the
>    design assumes. That was fixed: the prompt lists the paragraph titles, a finding is refused
>    until a search or read has returned one, and a finding must name the paragraph it used.
> 4. **DEC-098's trial then ran with five pre-committed go/no-go limits, and the pair supply
>    problem was SOLVED: 18 of 40 questions give both outcomes at temperature 0.7**, with a 97.8%
>    evidence rate, 73.6% accuracy and a median of 5 steps — four of the five limits passed.
> 5. ⛔ **The fifth failed. Technical failures reached 14.5% against a "under 5%" limit**, caused by
>    170 `tool_use_failed` provider refusals: at temperature 0.7 the model emits a *native* tool call
>    against a request that sends no tool list at all. The temperature-0 run logged **zero** of
>    these with the same prompt. **So the same knob that bought the pairs re-opened a format failure
>    the prompt alone cannot close**, and nothing measured separates the two.
>
> **DEC-098 fixed those limits before the trial ran precisely so that this result could not be
> re-read as a pass, and it has not been.** No sixth run, no amended limit, no third temperature.
> `reports/researchdesk_trial.md` has the figures.
>
> **What a future version of this would need**, if Rehman ever wants one — and it would need a new
> dated decision from him, because DEC-098 forbids another attempt under this one: a source of
> run-to-run variation that does **not** also destabilise the output format. Raising the
> temperature is the only lever this app currently has, and it does both at once.

**Proposed:** 24 December 2026 · **Dropped:** 25 December 2026 (DEC-098) · **Supersedes:** nothing ·
**Depends on:** DEC-090 (M6 build-only) and DEC-091 (RQ3 plan). This is a *different* experiment
from RQ3 and does not change either.

---

## 1. The question, and why this is the right instrument for it

§5.7 of the paper says the exploratory scorer-v2 result is **consistent with** the training source
being the cause of the out-of-domain failure, but **does not establish it**, because changing corpus
also changes log length, agent count, trace format and harness — everything moves at once. §7's
limitation 1 says the transfer question cannot be settled until a genuinely independent
natural-failure benchmark exists, and four dataset checks have now found none that qualifies
(`reports/traceelephant_check.md`, `reports/fresh_dataset_check.md`, `reports/aftraj_check.md`).

**ResearchDesk can hold everything fixed except the fault's origin.** One app, three agents, one
task distribution, one trace format, one harness, one step schema — and two kinds of failure inside
it. That is the controlled comparison no public dataset gives us, and it is the only version of this
experiment available at $0 risk to the existing results.

**The question:** *does the frozen escalation policy behave differently on planted errors than on
natural ones, when the corpus, the agents, the tools and the trace format are identical?*

**The policy is applied exactly as frozen** — `policy-freeze-v1`, post-call cascade, τ = 0.80, the
pinned coefficients. **Nothing is refitted, no threshold moves, and `reports/m4_results.md` is not
touched.** This is a new measurement on new data, not a revision of an old one.

---

## 2. What counts as each kind of error, and how the two are matched

| | definition | label |
|---|---|---|
| **Planted** | a **correct** clean run of a question, with a fault injected at a known step by the F1–F7 machinery (03 §3.3–3.4) | `step = t` by construction, `agent` = owner of step *t* |
| **Natural** | a **wrong** clean run of **the same question** — no injection, no intervention | **must be annotated by hand (§3)** |

The planted side needs no new design: it is the pipeline built under DEC-090, already tested.
**The natural side is the whole difficulty**, because "the run came out wrong" does not tell you
*which step went wrong*, and that is exactly the label the experiment needs.

### 2.1 Matching on the question — **this is the change that makes the comparison mean anything**

**The unit of analysis is a question, not a run.** A question enters the experiment only if the
clean app produced **both a correct and a wrong run** of it. Then:

* the **natural** failure of that question is its wrong clean run;
* the **planted** failure of that question starts from one of its **correct** clean runs, with a
  fault injected.

**Why this matters more than the sample size.** An unmatched comparison confounds the fault's
origin with **question difficulty**, and in the worst possible direction. Natural failures only
exist on questions the app finds hard; planted failures are made from runs the app got right, which
are by definition the easier questions. An unpaired planted-vs-natural difference would therefore
measure *"hard questions are harder"* and report it as *"natural faults are harder to attribute"* —
a confound of exactly the shape as §(b)'s withdrawn escalation-rate claim, which is the error this
project has now made twice and should not make a third time.

Pairing removes it by construction: **both arms of a pair are the same question, the same ten
paragraphs, the same agents and the same tools.** What differs within a pair is only whether the
failure was injected or occurred on its own.

**Residual difficulty effects this does NOT remove, stated plainly.** Within a pair the two runs
still differ in *which* run they came from, and a question that fails sometimes is not the same as
one that fails always. The design therefore also reports, as a secondary stratification, the
question's clean accuracy (1 of 3 correct versus 2 of 3), so a reader can see whether the effect
sits in the marginal questions.

**And it has a hard precondition: enough questions must produce both outcomes.** That number was
unmeasured when this proposal was first written. **DEC-094's pilot measures it**
(`reports/researchdesk_pilot.md`), and §4.1's sample sizes are expressed against the measured rate.

---

## 3. Labelling guide for two annotators working separately

**Two people, independently, with no discussion until both have finished.** Agreement is measured
and reported; it is not used to reconcile labels silently.

### 3.1 What each annotator is given

The question, the reference answer, the full numbered trace, and the tool results. **Not** given:
the other annotator's labels, the frozen scorer's ranking, any model's diagnosis, or whether the run
was planted or natural. The last one matters — an annotator who knows a run is natural may hunt
harder — so **planted and natural runs are shuffled together and the annotator is not told which is
which.** This also yields a free sanity check: agreement with the *known* planted labels is a direct
measure of how well a human can do this task at all.

### 3.2 The rule, in order

1. Read the question and the reference answer. Write down, in one line, **what the run needed to get
   right** to answer correctly (e.g. "needed the 1815 birth date from the Lovelace paragraph").
2. Walk the trace **forwards**. Mark the **first** step at which the run could no longer produce the
   correct answer without a later step undoing it. That step is the candidate.
3. **The decisive-step test:** *if this one step had been correct and everything after it behaved
   the same way, would the final answer have been right?* If yes, it is the decisive step. If no,
   the real cause is earlier — go back.
4. Record `(step, agent)`, plus a one-sentence reason and a confidence of **high / medium / low**.
5. Where the step is a tool result, the responsible agent is **the agent that made the call**, not
   the environment (03 §3.4's convention, kept so the labels are comparable with the other sets).

### 3.3 The rule for runs with no single guilty step — **this is the part that must not be fudged**

Some runs fail without a decisive step: the evidence was never available, two independent errors
each sufficed, or the failure is diffuse. **Forcing a label on those would manufacture agreement and
corrupt the comparison.** So each annotator may return, instead of a step:

| code | meaning |
|---|---|
| `NO-SINGLE-STEP` | the failure is diffuse, or two or more independent errors each suffice |
| `NOT-ANSWERABLE` | the needed evidence is absent from all ten paragraphs, so no step could have fixed it |
| `AMBIGUOUS` | a decisive step probably exists but the annotator cannot identify it from the trace |

**Rules of use, fixed now:**

* A run both annotators code as `NOT-ANSWERABLE` is **excluded from the comparison and reported as
  an excluded count** — it is a property of the task sample, not of the agents.
* A run both code as `NO-SINGLE-STEP` is **kept and reported as its own category**. Its share is a
  result in itself: if natural failures are substantially more often diffuse than planted ones,
  **that alone partly answers the paper's question**, because a policy trained to find one decisive
  step cannot find one that does not exist.
* A run where the two disagree about *whether* a decisive step exists goes to **adjudication** (§3.4)
  and is reported in the disagreement count whatever the outcome.
* **No run is dropped for being hard.** Exclusions are only ever `NOT-ANSWERABLE` by both.

### 3.4 Agreement, measured and reported

* **Primary:** exact-step agreement on runs where both named a step — raw agreement **and**
  Krippendorff's α (nominal over step index), reported with the n it rests on.
* **Secondary:** agent agreement, and agreement on the three-way "step / no-single-step /
  not-answerable" decision.
* **Calibration:** agreement with the **known planted labels** on the planted runs, which bounds how
  well this task can be done by a human at all. If two annotators cannot agree on planted runs,
  where the answer is known by construction, the natural labels are not worth collecting.
* **Adjudication:** a third pass by both together, recorded as adjudicated. **The pre-adjudication
  figures are the ones reported**; adjudicated labels are used for scoring, and both numbers appear.
* **Pre-registration of the bar:** if raw exact-step agreement on natural runs is **below 0.50**, the
  natural labels are declared **too noisy to score a headline on** and the experiment reports the
  agreement figure as its result rather than an accuracy. Fixed now, before any annotation.

---

## 4. Sample size, comparison and success rule

### 4.1 Sample size — three options, with power and labelling hours

**The unit is a PAIR** (§2.1): one question contributing one natural failure and one planted
failure. Every pair is labelled twice, once per annotator, so **labelling work is 2 × 2 × pairs**
traces. Power is for the **paired** comparison (exact McNemar / paired bootstrap), at a baseline
accuracy of 45% — roughly what the cheap filtered arm reached in domain — and an assumed
within-pair correlation of 0.5, which is the figure a reader should push back on hardest because it
is an assumption and not a measurement.

| option | pairs | traces to label (each annotator) | power at 10 pts | at 15 pts | at 20 pts | smallest effect at 80% power | **hours per person** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A, minimum** | 40 | 80 | 0.25 | 0.51 | 0.77 | **22.0 points** | **~5–7 h** |
| **B, recommended** | 80 | 160 | 0.45 | 0.80 | 0.97 | **15.6 points** | **~10–13 h** |
| **C, comfortable** | 150 | 300 | 0.71 | 0.97 | 1.00 | **11.4 points** | **~19–25 h** |

**Where the hours come from.** 4–5 minutes per trace: read the question and reference answer, walk
a median-11-step trace forwards, apply the decisive-step test, record `(step, agent)` plus a reason
and a confidence. Practice traces and adjudication are extra — add about **1 hour** for the
practice pack (`data/exports/practice_pack`, produced by DEC-094's pilot) and **1–3 hours** for
joint adjudication of the disagreements.

**What each option can and cannot show.** **Option A cannot detect anything below about 22 points**,
which is larger than most plausible effects here, so a null from option A would be
**uninformative rather than evidence of no difference** — and reporting it as the latter is exactly
the error §4.3 forbids. **Option B is the smallest that can detect a 15-point effect**, which is
the size §5.7's story would predict if fault origin mattered at all. **Option C buys 11 points for
roughly double the human time.** If only one annotator is available (§7), halve the traces and say
so — do **not** keep the pair count by dropping the second labelling pass, because then the
agreement figure that bounds the whole exercise does not exist.

### 4.1a ⚠️ The pilot has now measured the pair supply, and it is thin: **4 of 40 (10%)**

DEC-094's pilot ran on 24 December 2026 (40 questions × 3 clean runs, $0.0792,
`reports/researchdesk_pilot.md`) and **only 4 of 40 questions produced both a correct and a wrong
run**. The run-level accuracy is 31.7%, and the reason the pair rate is so low is visible in the
split: **11 questions were correct on all three runs** and **25 were wrong on all three**. The app
is mostly consistent per question; it is the *questions* that are easy or hard, not the runs.

**What that does to each option.** At a 10% pair rate:

| option | pairs | questions to sample | clean runs | projected clean-run cost |
|---|---:|---:|---:|---:|
| **A, minimum** | 40 | **~400** | 1,200 | **~$0.79** |
| **B, recommended** | 80 | **~800** | 2,400 | **~$1.58** |
| **C, comfortable** | 150 | **~1,500** | 4,500 | **~$2.97** |

*(From the pilot's measured $0.000660 per clean run. Money is not the obstacle; the budget has
$12.09 left. Wall-clock and the pair rate are.)*

**And a design question this raises, which Rehman should decide rather than me.** The pilot shows
**25 natural-only questions and 11 planted-only questions in the same 40** — so an **unpaired**
design has roughly nine times the material a paired one does. The trade is now explicit:

* **Paired** removes the difficulty confound (§2.1) and needs ~800 questions for option B.
* **Unpaired** uses ~36 of every 40 questions but **cannot separate fault origin from question
  difficulty**, which is the confound this project has already published twice and withdrawn twice.

**The recommendation is paired, and sampling more questions.** Money is not the constraint, and an
unpaired result here would be a third instance of the same error. But if wall-clock forces the
choice, **an unpaired design reported honestly as confounded is better than a paired one that runs
out of pairs halfway** — and that is a decision about the project's calendar, not about statistics.

⚠️ **One further caveat the pilot exposed.** The app is **not perfectly reproducible**: re-running
the same 40 questions gave 30.8% then 31.7% accuracy, because provider 400s and their repair
retries do not recur identically. The pair *set* was stable at 4 both times, but a question's
membership of it is not guaranteed across reruns, so **the pair set must be fixed once and stored**,
not re-derived per analysis.

### 4.2 Main comparison — **paired within the question**

**Step-exact accuracy of the frozen cascade on the planted member of each pair against the natural
member, paired on the question**, tested with an **exact McNemar** on the discordant pairs and a
**paired bootstrap over pairs** (10,000 resamples, seed 42) on the difference — the same convention
as every other interval in this project. The unpaired two-proportion comparison is reported
**beside** it, so a reader can see how much of any difference the pairing removed; where the two
disagree, **the paired figure is the result** and the unpaired one is the illustration.

**Both arms are scored twice, against two different label sets, and both are reported.**

| label set | planted arm | natural arm | what it is good for |
|---|---|---|---|
| **by construction** | `step = t` from the injector | *(does not exist)* | the planted arm only; exact and free |
| **human** | the annotators' adjudicated label, **re-derived blind** | the annotators' adjudicated label | **the only label set both arms share**, so it is the one the headline comparison uses |

⚠️ **Scoring the planted arm only against its by-construction label would make the two arms
incomparable**, because one label is exact and the other is a human judgement with known noise
(§3.4). The annotators label the planted runs too — blind, shuffled in with the natural ones — and
**the headline comparison uses the human labels on both sides**. The by-construction label is then
used for one thing only: measuring how far human labelling falls short of a known answer, which
bounds what the natural-side labels can be worth.

The comparison also reports:

* 95% bootstrap CI over runs (10,000 resamples, seed 42) on each arm and on the difference;
* the **escalation rate** on each arm, which §5.8 shows is the quantity that actually moves;
* **cost per run** on each arm, since a cascade's cost is a function of its escalation rate;
* the matched **random-escalation control** on each arm, as §5.3 requires of any escalation claim
  here;
* the same breakdown for the **cheap arm alone** and the **strong arm alone**, so a difference in
  the policy can be separated from a difference in the underlying models.

### 4.3 Success rule, fixed before any run

This experiment has **no "pass"** — it is a measurement, not a method being tested, and writing a
pass condition would invite exactly the result-shopping DEC-091 exists to prevent. What is fixed is
**what each outcome would mean**:

| outcome | reading |
|---|---|
| **Worse on natural** (paired CI excludes zero, natural lower) | The fault's **origin** matters even with question, corpus, agents, tools and format held fixed. The strongest available support for §5.7's "consistent with", and would let that sentence be strengthened — **in a new paper, not retrofitted into this one.** |
| **No detectable difference** (paired CI includes zero) | The origin is **not** what our out-of-domain failure was about, and §5.7's explanation is weakened. The likelier cause becomes what travels with the corpus — log length, agent count, format — which §5.2 already measured moving. **As publishable as the other and reported with equal prominence.** |
| **Worse on planted** | ⚠️ **A possible real result, not automatically a bug.** Check first: do the injected steps pass 03 §3.5's admissibility checks, is the fault actually active on replay, and does the by-construction label agree with the blind human label? **If those checks pass, the honest reading is that our injected faults are genuinely harder to attribute than natural ones** — which would mean injected-fault benchmarks *understate* attribution difficulty, a finding worth reporting in its own right and one that cuts against our own §5.7. Only if a check fails is it a machinery problem. |
| **Fails on BOTH arms** (both accuracies near the floor) | ⚠️ **The app itself is a distribution shift.** ResearchDesk's traces differ from both training corpora in agents, tools, length and format, so a policy that fails on planted *and* natural here has told us about the **app**, not about fault origin. **The planted-vs-natural question is then unanswered and must be reported as unanswered** — with the comparison against our two test sets' accuracies given, so a reader can see it is a floor effect rather than a null. This is the outcome a reader should suspect first, and the design cannot distinguish it from "origin does not matter" without the floor being visible. |
| **Works on BOTH arms** (both accuracies high, CI includes zero) | The policy transfers to this app in both conditions. That **weakens** §5.7's shift story and strengthens the reading that the out-of-domain failure was specific to the natural benchmark's length and format rather than to natural faults as such. Equally publishable. |
| **Natural runs mostly `NO-SINGLE-STEP`** | Partly answers the question on its own: the metric, not the model, is the problem out of domain. Report the category share as the primary finding. |
| **Annotator agreement below 0.50** | Report the agreement figure and stop. No accuracy number is published. |

**In every case the escalation rate and the cost are reported beside the accuracy**, because §4.4 of
the paper showed that a policy can be non-inferior and still cost more than the model it exists to
avoid.

---

## 5. Dry-run cost — nothing run, measured token counts, dated list prices

Priced from the **measured** per-call token counts in the ledger (`A3` filtered view: 3,624.7 in /
609.1 out on the test sets, 3,264.2 / 494.0 on calibration; `A4`: 5,540.8 / 154.6) and from
`configs/pricing.yaml`. The strong model is priced at the **Batch API's half price** (DEC-014/064).

### 5.1 The same-app experiment

| stage | model | basis | USD |
|---|---|---|---:|
| clean runs to harvest 100 natural failures | `gpt-oss-20b` | 286 runs × 5 calls (assumes ~35% of clean runs end wrong) | **$0.3844** |
| inject and continue 100 planted failures | `gpt-oss-120b` + `gpt-oss-20b` | 200 rewrites + 400 continuations (≈50% kept) | **$0.1982** |
| cheap diagnosis, all 200 runs | `gpt-oss-20b` | measured filtered-view tokens | **$0.1671** |
| **strong diagnosis, escalated only** | `claude-sonnet-5-5` (batch) | **60 runs at the calibration-set escalation rate (30%)** | **$0.3788** |
| | | **total** | **$1.1285** |

⚠️ **The strong-arm line is the one that can move, and it is the line to watch.** At the
calibration-set rate of 30% it is $0.3788. **If the policy escalates at the Test A rate of 90% it
becomes $1.1365 and the total becomes $1.8861** — and §5.8's early-warning rule says that would be
knowable **after ten runs**, before the money is spent. **Proposed condition: run §5.8's rule live
during this experiment and stop if it fires.** That is the first chance to use it prospectively
rather than retrospectively, which is worth more than the experiment's own result.

### 5.2 A second cheap model, as §6 limitation 8 asks for

Limitation 8 says a second cheap model is "the first robustness check a reviewer will ask for, and
we do not have one". **`openai/gpt-oss-120b` is the only non-forbidden alternative already priced in
`configs/pricing.yaml`** (every Gemini model is `forbidden` under DEC-064). On the filtered view, one
seed:

| set | runs | USD |
|---|---:|---:|
| calibration | 100 | $0.1428 |
| Test A | 184 | $0.2997 |
| Test B | 120 | $0.1954 |
| **total, 1 seed** | **404** | **$0.6379** |
| total, 3 seeds (DEC-033's convention) | 1,212 | $1.9137 |

**One seed is proposed, not three.** This answers "does the pair matter?", which is a robustness
question, not a headline, and three seeds would triple the cost for a precision the question does
not need. **It is the cheapest unanswered criticism in the paper**, and at $0.6379 it is cheaper
than the same-app experiment.

### 5.3 Against the budget

**$12.1779 remains of the $20 cap.** Both items together are **$1.7664** at the expected escalation
rate (14.5% of what is left), or **$2.5240** worst case (20.7%). Neither threatens the cap. **Both
must be dry-run against the cap again at the time**, per DEC-004.

---

## 5.4 Could this go in the current paper?

**Yes, on two conditions, and only together.** Rehman's instruction is that it **may** appear in this
paper if it is **locked before any run** and **finished by 28 February 2027**.

1. **Locked first.** This file becomes DEC-093 in `docs/decisions.md`, with the approval date, before
   a single clean run is harvested or a single fault injected. A design finalised after seeing a
   result is not a design, and the paper's whole argument rests on that distinction being
   observable in git history.
2. **Finished by 28 February 2027**, which is the M4 results-freeze date. Working back: labelling is
   the long pole, so option B's ~10–13 hours per person must be scheduled, not hoped for.

**If either condition slips, it goes in the next paper instead** — not into this one late, and not
as a partial result. **A half-finished controlled comparison is worse than none**, because the
temptation to report the half that came out tidily is exactly what pre-specification exists to
remove.

**If it does go in**, it is a new numbered section reporting a **pre-specified** comparison, and it
does not touch §5.7's "consistent with" wording unless its own result supports changing it.

## 6. What this proposal does NOT do

* **It does not touch anything frozen.** τ stays 0.80, the coefficients stay, the prompt stays,
  `reports/m4_results.md` stays. The frozen policy is *applied*, never refitted.
* **It is not RQ3.** DEC-091 governs the repair experiment; this is a measurement of the policy on
  two kinds of failure and produces no fix, no patch and no re-run.
* **It does not retrofit a result into the current paper.** Whatever it finds belongs in a new
  write-up with its own pre-specification. §5.7 keeps saying "consistent with" until a *published*
  controlled comparison says otherwise.
* **It authorises no spending.** DEC-090 is build-only. Approving this proposal would be a separate
  decision about money, and §5's figures are what that decision should be made against.

## 7. For Rehman to decide

1. **Run it at all?** The design is sound and the cost is small, but it is M6 work competing with
   the 26 March paper gate.
2. **Annotators: Rehman and Umair — Umair to be confirmed.** The whole natural side depends on
   there being two people. **Umair's confirmation is a precondition, not a detail**: if he is not
   available, the honest options are to report single-annotator labels **as such** (with no
   agreement figure, and §3.4's 0.50 bar therefore unenforceable), or not to run the natural arm.
   Umair has already done error-analysis work on this project (`docs/team/UMAIR_TASKS.md`), so the
   task is not new to him, but **the blind planted/natural shuffle of §3.1 is**, and he should do
   the practice pack first.
3. **One seed or three** for the second cheap model (§5.2).
4. **Run the early-warning rule live** during the experiment (§5.1)? Recommended — it is the only
   prospective test of §5.8 available.
5. **Approve, amend or reject.** If approved, this becomes DEC-093 in `docs/decisions.md` with the
   approval date, and this file is deleted so there is only one copy.
