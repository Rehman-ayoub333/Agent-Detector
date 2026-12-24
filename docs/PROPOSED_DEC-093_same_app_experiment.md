# PROPOSED DEC-093 — planted vs natural errors inside ResearchDesk, frozen policy applied as is

> ⚠️ **THIS IS A PROPOSAL, NOT A DECISION. Nothing here is locked and nothing has been run.** It is
> written as a decision entry so that Rehman can approve, amend or reject it as one. Until he does,
> it must not be cited, must not appear in `docs/decisions.md`, and no call may be made against it.
> **$0 spent writing it; the costs below are projections from measured token counts.**

**Proposed:** 24 December 2026 · **Status:** awaiting Rehman · **Supersedes:** nothing ·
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

## 2. What counts as each kind of error

| | definition | label |
|---|---|---|
| **Planted** | a clean, stable seed run with a fault injected at a known step by the F1–F7 machinery (03 §3.3–3.4) | `step = t` by construction, `agent` = owner of step *t* |
| **Natural** | **a clean run that ends with a wrong answer** — no injection, no intervention | **must be annotated by hand (§3)** |

The planted side needs no new design: it is the pipeline built under DEC-090, already tested.
**The natural side is the whole difficulty**, because "the run came out wrong" does not tell you
*which step went wrong*, and that is exactly the label the experiment needs.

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

### 4.1 Sample

| arm | n | why |
|---|---:|---|
| **planted** | **100** (F1–F7, stratified, ≥ 12 per hard type) | matches the RQ3 scale, and 03 §3.6's machinery already targets ≥ 25 per type |
| **natural** | **100** clean runs that ended wrong | the binding cost is the clean runs needed to harvest them (§5) |
| **human-labelled subset** | **all 200**, both annotators | the comparison is only as good as its labels |

**Detectable effect.** At n = 100 per arm, a two-proportion comparison detects a difference of about
**13–14 points** at 80% power. **That is coarse and is stated as a limitation, not hidden**: this
experiment can detect a large difference between planted and natural, and cannot detect a small one.
If the measured difference is small, the honest output is a confidence interval that includes zero,
not a null dressed as equivalence.

### 4.2 Main comparison

**Step-exact accuracy of the frozen cascade on planted runs against natural runs, paired by nothing
and compared as two independent proportions**, with:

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
| **Policy clearly worse on natural** (difference CI excludes zero, natural lower) | The fault's **origin** matters even with corpus, agents, tools and format held fixed. This is the strongest available support for §5.7's "consistent with" and would let that sentence be strengthened — **in a new paper, not retrofitted into this one.** |
| **No detectable difference** (CI includes zero) | The origin is **not** what our out-of-domain failure was about, and §5.7's explanation is weakened. The more likely cause becomes what travels with the corpus — log length, agent count, format — which §5.2 already measured moving. **This outcome is as publishable as the other and must be reported with equal prominence.** |
| **Policy clearly worse on planted** | Something is wrong with the injection machinery or the admissibility checks, not with the policy. Investigate before reporting. |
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
2. **Who is the second annotator?** The whole natural side depends on there being two people. If
   there is only one, the honest options are to report single-annotator labels **as such**, or not
   to run the natural arm.
3. **One seed or three** for the second cheap model (§5.2).
4. **Run the early-warning rule live** during the experiment (§5.1)? Recommended — it is the only
   prospective test of §5.8 available.
5. **Approve, amend or reject.** If approved, this becomes DEC-093 in `docs/decisions.md` with the
   approval date, and this file is deleted so there is only one copy.
