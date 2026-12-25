# AgentDoctor: When Is a Cheap Model Enough? Cost-Aware Escalation for Failure Attribution in LLM Multi-Agent Systems

**Rehman Ayoub** · Government College University Faisalabad

**Target venue:** TMLR (rolling submission, planned April–June 2027), after the 26 March 2027
draft gate. **Status: draft. Nothing has been submitted.**

---

> **Reading notes for every co-author and reviewer of this draft.**
>
> 1. **The draft is complete: all nine sections are written, and §5.7 adds post-hoc diagnosis of
>    the out-of-domain failure, clearly fenced as exploratory.** The test sets
>    were opened on **23 December 2026** under DEC-084, after the escalation policy was frozen
>    (`policy-freeze-v1`, 22 Dec) and after all twelve analysis inputs existed — DEC-060's gate was
>    every input existing rather than a date (DEC-080). Every table still carries its **set** and
>    its **status** in the heading. Nothing in §5.4–§5.6 was changed after the numbers were seen.
>    **§5.7 and anything drawn from it is post-hoc and is labelled as such wherever it appears**,
>    including in the abstract; it diagnoses the result and never revises it.
> 2. **Every number in this file comes from a file in `reports/` or from the publication file**
>    (`docs/paper/AgentDoctor_publication_file.pdf`, literature checked 14 Dec 2026). The source
>    is named beside each one. No number has been estimated, rounded from memory, or carried over
>    from an earlier draft.
> 3. **Section 6 reports other authors' numbers as they report them.** None of them was re-run.
> 4. Every 2026 citation that is still a preprint is marked **(preprint)**.

---

## Abstract

When an LLM multi-agent system fails, attributing the failure to a step and an agent is useful
enough to be worth paying for and expensive enough to be worth not overpaying for. We ask when a
cheap model is enough, and we answer it with a **pre-specified** escalation policy: a step scorer
produces per-run signals, a logistic model turns them into `p̂`, the probability that the cheap
model's answer is step-exact correct, and a run escalates to the strong model iff `p̂ < τ`. The
policy, its signals, its coefficients, the threshold τ = 0.80 and the prompt were frozen and tagged
on a calibration set before any test label was read, and the analysis plan was written and
unit-tested on synthetic data before the data existed.

**The result is that the same frozen policy wins in distribution and fails out of it, and we report
both with equal weight.** On the in-domain test split (n = 120) it scores **90.0% [84.2, 95.0]**
step-exact accuracy against **79.2% [71.7, 85.8]** for always calling the strong model — **+10.8
points [+5.0, +16.7]** — at **38.1% of its cost**, escalating 25% of runs and beating a matched
random-escalation control by 13.3 points. On a different failure benchmark (n = 184) the same
policy escalates **90%** of runs, costs **103.1%** of always-strong, scores 2.2 points below it
(**−2.2 [−4.9, +0.0]**, technically non-inferior but at no saving), and does **not** beat the random
control at that rate.

**The cause is not the threshold, and everything in this paragraph is post-hoc.** The frozen
scorer's recall@3 falls from 96.0% on the calibration set to 35.4% out of domain, and five of the
nine escalation signals depend on that scorer; the guilty step sits in the *last* third of the log
for 69.7% of in-domain runs but in the *first* third for 45.3% of out-of-domain runs, and the median
`p̂` falls from 0.925 to 0.389, which puts τ above almost the entire out-of-domain distribution.
Sweeping τ across the whole pre-specified grid, no threshold recovers the result, and at **none** of
the 101 thresholds does the policy beat random escalation matched to its own rate out of domain,
while in domain it does so at 71 of them; the AUROC of `p̂` for the target that decides whether
escalating pays — *strong model right and cheap model wrong* — is 0.091 in domain and **inverted at
0.624** out of it, so the policy escalates the runs least likely to benefit. **We stop short of
naming the scorer as the cause**: a policy built only from the four signals that never touch it
fails to beat its own rate-matched control too, so what we can show is that **the escalation signal
set as a whole did not transfer**, with the scorer the one part of it whose collapse we measured. We
also report the cue-controlled baselines this benchmark family requires, and they are sobering: out
of domain the frozen scorer's recall@1 (5.5% [2.2, 8.8]) is *below* the trivial always-first-step
baseline (11.0% [6.6, 16.0]), so our scorer claims hold in domain and do not transfer.

**The lesson generalises past this system.** A cost-aware escalation policy inherits the
distribution shift of whatever it escalates on; validating it on the data it was fitted on measures
the wrong thing, and a policy that saves 62% of the budget in distribution can cost *more* than the
model it was meant to avoid once the signal stops transferring. **We make no priority claim**: a
December 2026 gating study [34] already reports an exploratory cheap-to-strong judge cascade on the
same natural-failure benchmark, against a random gate, at a threshold fixed in advance (§2.8). What
is particular to this study is a **learned** policy rather than a constant, **both** models priced
in dollars rather than compared by call count, and **planted and natural** errors rather than
natural alone.

---

## 1. Introduction

When a multi-agent LLM system fails, somebody has to work out *which agent* made the decisive
mistake and *at which step*. Doing this by hand does not scale, and doing it with a frontier model
is expensive: the diagnosis can cost more than the run it is diagnosing. The published methods are
also not very good at it yet. On Who&When [1], the first failure-attribution benchmark, the best
reported exact-step accuracy is about 50–55% [8, 9], and the methods that reach it do so by
spending more LLM calls, not fewer.

One response follows directly from this: **send the easy failures to a cheap model and escalate
only the hard ones to a strong model.** Model routing is established for general queries [25, 26]
and for *running* agent tasks [27]. For *diagnosing* them it has begun to be studied: most
cost-aware attribution papers use one judge per run [17, 18] or cascade *stages* rather than
*models* [19], but a December 2026 gating study [34] includes an exploratory cheap-judge-to-strong-
judge cascade on this task, with a random-gate control and a threshold fixed before its judge
results existed. **It is the closest prior work and it is described in §2.8.** This study is not
the first to gate a judge by cost; what it adds is a learned policy, both models priced, and
planted as well as natural errors.

**What we found, stated at the top because the shape of it is the point.** We pre-specified such a
policy — signals, coefficients, threshold and prompt frozen and tagged before any test label was
read — and then evaluated it on two test sets: a held-out split of the benchmark family it was
calibrated on, and a *different* failure-attribution benchmark. **In distribution it works well
enough to matter: 90.0% step-exact accuracy against 79.2% for always calling the strong model, at
38% of the cost.** **Out of distribution the identical frozen policy fails its own pre-specified
criterion: it escalates 90% of runs, costs 103% of always-strong, and does not beat a random
escalation control at that rate.** The cause is not the threshold — no value on the pre-specified
grid recovers the result — but **the escalation signals as a group**. Post-hoc (§5.7), the policy
beats a rate-matched random control at **none** of the 101 thresholds out of domain against 71 of
101 in domain, and its `p̂` inverts on the target that decides whether escalating pays. **The one
component whose collapse we measured is the step scorer** — 96% recall@3 in domain to 35% out of it,
and five of the nine signals depend on it — **but that does not make it the cause**: a policy built
only from the four signals that never touch the scorer *also* fails to beat its rate-matched control
out of domain (23.9% against 25.9%). The claim we can support is that **the signal set as a whole
did not transfer**, with the scorer the part of it we can put a number on.

> **What "pre-specified" means here, and what it does not.** The analysis plan, the success
> criterion, the statistics protocol and the operating-point rule were fixed in **our own
> version-controlled decision log** (`docs/decisions.md`) and dated in its git history before any
> test label was read. **They were not lodged with an external registry**, so a reader is being
> asked to trust a repository's commit history rather than a third party's timestamp. We write
> **pre-specified** rather than *pre-registered* throughout for that reason, and §9 records every
> point at which the plan was amended.

We think the negative half is the more useful half, and we have tried to report it as carefully as
the positive one. A cost-aware router is a *claim about which runs are hard*, and that claim is
exactly as portable as the evidence it rests on. Validating a router on the distribution it was
fitted on measures the wrong thing; the failure mode it hides is not "we saved a little less than
hoped" but "we paid more than the model we were trying to avoid, and reported non-inferiority while
doing it".

### 1.1 The gap

**G1, as amended on 24 December 2026.** It was recorded as *"no study of cheap-to-strong model
routing or escalation for failure attribution"*. That is **no longer true**: [34] appeared on 5
December 2026 and does exactly that, exploratorily, on the same benchmark (§2.8). The amended gap
is narrower and is the one the rest of this paper addresses: *cheap-to-strong escalation for failure
attribution has been explored after the fact, but not with a learned policy fixed before testing,
with both models priced, and on planted as well as natural errors.* The original wording is left in
`docs/decisions.md` with a dated note rather than rewritten, so what we believed and when is
checkable. Three further weaknesses in current evaluation shape our design:

- **G2.** Accuracy gains are bought with more LLM work, and several leading methods report no cost
  at all. The current best step result [9] gives no token or dollar figures; LongRCA Bench [6]
  states that its own comparisons do not hold under matched cost.
- **G3.** Where cost *is* reported, it is a single operating point, never a cost–accuracy curve
  with confidence intervals. DuoTrace [17] shows tokens and accuracy in separate figures; CoLFA
  [18] reports Cost-of-Pass at one point; TRIAGE [19] gives one dollar figure per trace.
- **G4.** These benchmarks can be gamed by position and surface cues, and most papers do not
  check. Simple position rules match several published methods [20], and on Who&When Pro a TF-IDF
  classifier recovers the injected step 95–100% of the time in some systems [21].

### 1.2 Contributions

1. **A cost-aware escalation study for failure attribution, pre-specified and reported both ways.**
   A learned escalation policy decides, per run, whether to keep a cheap model's diagnosis or pay
   for a strong one. We report the full cost–accuracy curve, not one point, and fix the success
   criterion before seeing the test data: the escalation policy must keep at least 90% of the
   strong model's step accuracy at no more than 50% of its cost, with the lower bound of the 95% CI
   on the difference above −5 points. **This is not the first cost-aware gating study for failure
   attribution** — [34] precedes it (§2.8) — and the three qualifiers above (learned policy fixed
   before testing, both models priced, planted and natural errors) are the whole of what is new.
   **The policy passes that criterion in distribution and fails it out of distribution, and both
   verdicts are reported from the same frozen artefact** (§5.4).
2. **Evidence that an escalation policy inherits the distribution shift of its signal.** This is
   the finding we expect to outlast the specific numbers. The policy's accuracy, its escalation
   rate and its *cost* all move the wrong way out of domain, in a way that is invisible if the
   policy is only validated where it was fitted — and we trace it to a measurable collapse in one
   upstream component rather than to the choice of threshold (§5.4, §5.7). Practically: **a router
   must be validated on the target distribution, and a cost-aware router must report cost on the
   target distribution too**, because the escalation rate is what makes the saving and the
   escalation rate is what shift destroys.
3. **A free step scorer, honestly audited.** A LightGBM ranker over 44 cheap features ranks a
   run's steps with no LLM call. We report it next to position rules, a length-only ablation, a
   text-free ablation and a TF-IDF probe — and we report that **the TF-IDF probe beats it** on
   validation.
4. **A label leak in Who&When Pro.** The literal string `'is_injected': True` appears inside the
   step text of 9.6% of our train split and 8.2% of our validation split, always on the labelled
   step. This is not a stylistic cue; it is the ground truth inside the model's input. We quantify
   it, report what it does and does not explain (§5.2, §7), and name a second and weaker
   instance of the same kind — a fault annotation written into the trace by the generator — that
   our flag does not cover (§7, limitation 3a).
5. **Full cost accounting under a hard budget.** Every API call is logged with tokens, list price
   and billed amount, and the total is capped at USD 20 in code. The study is reproducible by
   anyone with the same budget.

**This caveat has already been cashed, which is why the claims above are weaker than they were.**
This field moves weekly: CoLFA [18] appeared in November 2026 and the gating study [34] on 5
December 2026, three weeks before this draft, and it broke three "to our knowledge" claims we had
written. Those are withdrawn in §2.8 rather than quietly softened. "We found no such paper" was
never proof that none existed, and a search on any single date is a statement about that date only;
`reports/novelty_check_2026-12-24.md` records the 24 December sweep and the next re-check is
scheduled for 1 February 2027.

---

## 2. Related work

Failure attribution for LLM multi-agent systems became a busy field during 2026: at least 20
methods and 6 benchmarks now exist, and the best exact-step accuracy on Who&When is still only
about 50–55%. All claims below are **each paper's own**, as recorded in our literature review of
14 December 2026. None was re-run by us.

### 2.1 Benchmarks and datasets

**Who&When** [1] (ICML 2025) introduced the task: 184 failed runs from 127 multi-agent systems,
each labelled with the guilty agent and the decisive step. Its own best method finds the agent
53.5% of the time but the exact step only 14.2%, and the authors report that o1 and R1 are "not
practically usable" for it. The benchmark is small, carries one label per run, and its logs show
outputs rather than full inputs.

**Who&When Pro** [2] (preprint, arXiv:2607.09996; oral at the ICML 2026 workshop *Failure Modes in
Agentic AI*) scales this up to 12,326 failed runs built by replaying a successful run and then
injecting a fault, across 3 modalities, 26 benchmarks, 15 frameworks and 18 error modes. Best
reported step accuracy reaches 73.9% on the text subset, while error-mode macro-F1 is only 22.2%.
Its faults are injected rather than natural, and [21] shows its labels are partly guessable from
surface cues — a limitation we confirm and extend in §5.2.

**TraceElephant** [3] (ACL 2026) contributes 220 failures with full execution context — inputs,
configs, tool logs and a replayable environment — and reports that full traces raise agent
accuracy by about 22% and step accuracy by up to 76% relative to output-only logs. It covers only
3 systems.

Three further benchmarks bound what any method can achieve. **TRAIL** [5] (preprint) has 148
traces from GAIA and SWE-Bench with 841 human-marked errors, on which the best model
(Gemini 2.5 Pro) scores about 11% overall. **LongRCA Bench** [6] (preprint) has 1,140 long failed
runs with a median of 145 steps, where the best method reaches 24.1% exact root step, and its
authors state that the results do not show an advantage under matched cost. **MP-Bench** [7]
(preprint) has 289 logs each labelled by three experts, and finds that **only 16.2% of failing
steps were chosen by all three** — direct evidence that a single "true" step is often not
well defined, which bounds every exact-step number in this literature including ours.

**MAST** [4] (NeurIPS 2025, spotlight poster) is a taxonomy of 14 failure modes in 3 groups,
derived from over 1,600 traces, with expert agreement of κ = 0.88. It classifies failure *types*
rather than localising the step, so it is complementary to this work.

### 2.2 LLM-based attribution methods

This family buys accuracy with LLM calls. **CHIEF** [8] (preprint) turns logs into a causal graph
and backtracks, reporting 76.8% agent / 52.0% step on the algorithm-generated subset and
77.6% / 29.3% on the hand-crafted one; it has a cost section but no cost–accuracy trade-off.
**Adaptive Influence Graphs** [9] (preprint) builds an influence graph read by an agent, reporting
55.2% step / 71.2% agent on the algorithm subset with Opus-5 — the best step result we are aware
of — but gives no token or dollar figures and notes that it costs more than reading the raw log.
**FALAT** [10] (preprint) runs a dependency-guided search over the trajectory for 46.0% step on
the algorithm subset and 29.1% on hand-crafted, with no cost in the main text. **FAMAS** [11]
(preprint) uses spectrum analysis over repeated re-runs for 29.35% step-level overall, which
requires re-running the system under study.

**TRIAGE** [19] (AACL-IJCNLP 2026, short papers) is the closest of these to our concern: it ranks
steps by severity and replays only the top 3, reaching top-1 42.4% and top-5 73.9% with Kimi K2.5,
and it does report cost — about USD 0.09 per trace, USD 15.53 for 178 traces. It cascades
*stages*, however, not *models*.

### 2.3 Trained and lightweight scorers

This family is the one our step scorer belongs to. **AgenTracer** [12] (ICLR 2026) trains an 8B
model with RL on counterfactual and injected failures and reports beating Gemini 2.5 Pro and
Claude 4 Sonnet by up to 18.18% on Who&When. **StepFinder** [13] (KDD 2026) pairs a small
embedding model with a BiLSTM step scorer for 29.6% / 23.0% on the two Who&When subsets at 0.61 s
per run. **AFANet** [14] (preprint, venue not confirmed) uses a 65K-parameter graph network that
runs in about 1 s per run against 199–367 s for fine-tuned 7B/14B models, with weak accuracy, and
its authors report that out-of-domain shift is hard. **ReCast** [15] (preprint) trains an encoder
on a frozen 27B model's hidden states for Hit@1 45.4% on the Who&When algorithm subset and
**91.4% on Who&When Pro** — a figure above our own scorer, which is why we present the scorer as a
cheap component rather than a headline. **MASPrism** [16] (ASE 2026) reads prefill-stage signals
only, with no generation, for 27.6% top-1 on hand-crafted at 6.69× the speed of its baseline.

### 2.4 Cost-aware methods

Four 2026 papers do report cost, which is why we do **not** claim that "few papers report cost".
**DuoTrace** [17] (preprint) keeps the top 20% of steps and lets any judge read them, reporting
average gains of +11.2 agent / +7.7 step points with up to 73% fewer tokens and a best of 72.3%
agent / 50.0% step. **CoLFA** [18] (preprint) reorganises the log using hand-off cues for +1.8 to
+3.3 step points and 66–90% fewer tokens, reporting Cost-of-Pass at a single operating point.
TRIAGE [19] cuts replay calls by more than 80%. What none of them does is route between *models*:
each uses one judge per run, or cascades stages. That is the gap this paper addresses, and
DuoTrace is the closest prior work — its filter-then-judge design is the direct ancestor of our
A4 arm, which we run as a baseline.

### 2.5 Benchmark audits

Two 2026 audits are load-bearing for how we evaluate RQ1, and we treat them as requirements rather
than as related work to be mentioned once. **Structural Baselines Matter** [20] (preprint,
arXiv:2610.16661) shows that simple position rules — always-first, always-last — score close to
several published methods, and that many methods do not clearly beat them: it reports always-last
correct **67–96%** of the time. ⚠️ **Its own abstract links that range to how the labels were
written**, so the figure is a statement about label construction as much as about benchmark
difficulty, and we cite it that way throughout: on our sets the same rule reaches 36.3 in domain and
**3.9** out of it. **Auditing Failure
Attribution** [21] (preprint, arXiv:2610.17747) shows that on Who&When Pro a TF-IDF classifier
finds the injected step 95–100% of the time in some systems, because injection leaves a "reasoning
stops here" cue, and that fine-tuned judges drop 31–99 points when that cue is removed. The same
paper reports a classifier that is right on 65.7% of injected failures but only 20.0% of natural
ones. We implement the baselines these two papers imply (§4.3), and we report that one of them
beats our scorer.

### 2.6 Repair after diagnosis

**AgentDebug** [22] (ICML 2026 workshop, poster) trains a 4B debugger model reporting +24%
all-correct and +17% step accuracy over its best baseline, with feedback lifting task success by
26%. **AgentDebugX** [23] (preprint) is an open-source toolkit reaching 28.8% exact agent+step on
Who&When with a 9B model and fixing 13 of 73 GAIA failures, with no cost numbers. **Repair or
Resample?** [24] (preprint) finds that targeted repair at a suspicious step fixes 20.2% of
failures against 6.9% for a plain re-run. None of the three prices the diagnosis that picks the
step, which is the question our RQ3 adds — and which is out of scope for this paper.

### 2.7 Model routing outside failure attribution

**FrugalGPT** [26] (TMLR 2024) shows a cascade of models matching GPT-4 at up to 98% lower cost.
**RouteLLM** [25] (ICLR 2025) learns a router from preference data that cuts cost by over 2×
without losing quality. **TACIT-Switch** [27] (preprint) learns when an agent should hand a task
to a stronger model, reporting +7.4 to 11.1 points of task success at similar cost — about
*running* tasks, not diagnosing failures. **Evaluating Escalation Signals for LLM Routing** [28]
(preprint, arXiv:2610.07354) sets out the controls a routing study needs; we follow it in
reporting always-cheap, always-strong, oracle and random-at-a-matched-rate references (§4.4) so a
reader can see how much routing could ever save.

### 2.8 Gating a judge by cost — the closest prior work [34]

**"When Should the Judge Be Asked? Gating LLM Judges in Rule-Based Root-Cause Attribution for Agent
Failures"** (Narayanan Nair and Naveen Babu Nair, arXiv:2612.08485, 5 December 2026, preprint) is
the nearest work to this paper and it arrived three weeks before this draft. It is described here
on its own terms first, because three of our own novelty claims did not survive it.

**What it does.** Holding a rule-based debugging engine (*Tracedown*, their own open-source tool)
and an LLM judge fixed, it compares **nine policies for when to consult the judge** on **184 failed
Who&When runs**, 499 tau-bench runs and 106 TraceElephant runs. It is framed explicitly as "a
cost-and-trust study, not a new method". Asking the judge only when the rules are unsure (66 of 126
algorithm-generated runs) **doubles exact-step accuracy on the algorithm-generated subset, 21.4% →
42.9%, at 0.52 calls per run**, but lifts the hand-crafted subset only 19.0% → 24.1%; asking every
time adds 2.4–4.0 points for 1.9× the calls and is not significant after correction. On tau-bench
the rules alone reach 73.6% and the judge never exceeds them. On TraceElephant the gate lifts step
accuracy 8.5% → 24.9%.

**The three things that break our claims.** Its **§5.5.5** adds an *"exploratory cheap-judge-to-
strong-judge cascade"* — Haiku 5.5 or Gemini 3.5 Flash-Lite answering every run and escalating to
Sonnet 5.5 where the cheap judge's step differs from the rules' — so cheap-to-strong escalation
*for failure attribution* has been published. Its **§5.5.4** compares selection by rule score, log
length, **random** and an oracle **at equal call budgets**, so the matched-control comparison has
been published too. And its **§3.3** records that *"the default τ = 0.8 was set as a constant when
the judge was first added to Tracedown (30 October 2026), before any judge results existed"*, so a
threshold fixed in advance has been published as well.

**Where it stops, quoted rather than characterised.** It states *"we could not price the cheap
judges, so we compare calls"* and *"we could not verify a price for Haiku 5.5, so we state cascade
costs in calls only"*. Its cascade result is therefore reported in call counts: on the
algorithm-generated subset the Gemini cascade is right on 56–59 of 126 runs for 90 Sonnet plus 126
Gemini calls against the gate's 66 Sonnet calls, and the Haiku cascade on 52–54 runs for 63 Sonnet
plus 126 Haiku calls. Each cheap judge ran once, so it reports no interval and no test for them.
Its evaluation is on **naturally occurring** failures; Who&When Pro's injected faults appear only in
its related work.

**So our remaining difference is three narrow things, and only these.** (i) **A learned policy, not
a constant:** nine signals, a logistic model with 5-fold cross-fitted probabilities, a threshold
selected by a stated rule on a calibration set and hash-frozen together with its coefficients —
against a constant on a rule score and a disagreement trigger. (ii) **Both models priced**, in
dollars at dated list prices, which is what makes a cost–accuracy curve possible at all. (iii)
**Planted and natural errors**, which is what produces this paper's in-domain/out-of-domain
contrast. **We claim no priority of any kind**, and we note that it reaches a conclusion close to
§5.7's: that the gate's benefit may track **log length** rather than the rule score, and that
"builders should test a gate on labeled failures first".

**It also reports a gate that did not transfer, and it does so on one of the benchmarks our own
third dataset is drawn from.** Its nine gating policies help on some distributions and not others:
on **τ-bench** it states that *"the rules alone reach 73.6% and the judge never exceeds them (68.9%
to 73.1%, five runs)"*, and its gate on the hand-crafted subset *"lifts hand-crafted runs only from
19.0% to 24.1%"* against larger gains elsewhere. Its advice to practitioners — *"Builders should
test a gate on labeled failures first: it may track log length, not the rule score"* — is the
conclusion §5.8 reaches by a different route and on a different benchmark. **Two studies arriving at
the same place independently is stronger evidence than either alone**, and we read it that way
rather than as a question of priority.

---

## 3. Method

The design was frozen before any test set was touched. Every component below cites the decision
record (`docs/decisions.md`) that fixes it.

### 3.1 Data and splits

We train and validate on the **text subset of Who&When Pro** [2] and hold **Who&When** [1] back as
an untouched natural-failure test set (DEC-002). Who&When Pro's faults are injected; Who&When's
are not, so this split is the paper's in-domain / out-of-domain axis.

Loading all 184 Who&When runs (4,092 steps) and all 6,257 Who&When Pro text runs (44,212 steps)
produced 0 parse failures. Of the Who&When Pro text runs, **2,073 (33.1%) are multi-agent**, which
is why the title keeps "Multi-Agent Systems" (DEC-021). We removed GAIA question overlap between
the two datasets by embedding cosine (DEC-023): **23 runs excluded** — 0 exact matches, 12 at
cosine ≥ 0.95 and 11 in a 0.90–0.95 human-review band, all of them `gaia` + `magentic-one`.

**Test A's task provenance, corrected.** Who&When is usually described — including by us, in an
earlier draft — as a GAIA set. It is not only GAIA: **31 of its 142 distinct questions (21.8%),
covering 56 of its 184 runs (30.4%), are tasks from AssistantBench's dev split**, verbatim, split
28/28 across the Algorithm-Generated and Hand-Crafted subsets. We found this while checking a
candidate fresh benchmark and we report it because a reader comparing our Test A numbers against
either benchmark needs to know. **It changes no number here**: Test A is held out, its questions are
never trained on, and Who&When Pro is measurably clean of both AssistantBench splits (0 verbatim
matches, maximum cosine 0.251), so no leakage path exists. It does change what counts as a *fresh*
out-of-domain set — any candidate drawn from AssistantBench dev is already in Test A (§7).
Measured by `scripts/check_fresh_datasets.py`.

Splitting is **by `group_id`**, where a group is a seed task, because 6,257 traces come from only
2,599 distinct task queries and a row-level split would leak. Splits are stratified by benchmark;
all 16 benchmarks reach all 3 splits. Seed 42, and the split files are committed with a
`SHA256SUMS` manifest that a full rebuild reproduces byte-identically.

| split | runs | role |
|---|---:|---|
| `train` | 4,376 | scorer and escalation-policy training; few-shot examples |
| `val` | 915 | all RQ1 numbers in this paper |
| `test` | 943 | held back (DEC-060) |
| `routerfit` | 100 | escalation model and τ, drawn from `val` |
| `promptdev` | 30 | prompt development only, before the freeze |
| `testB` | 120 | Who&When Pro multi-agent test sample, held back |
| `testA` | 184 | all of Who&When, held back |

### 3.2 Step scorer

A **LightGBM LambdaRank** model (query = run) ranks a run's steps with no LLM call (ADR-6 /
DEC-030). It uses 44 features per step in four groups: **position** (6: index, relative position,
run length, is-first, is-last, steps-remaining), **agent** (5), **step kind** (3), **text
statistics** (7: character and line counts, length relative to the run median, digit count,
question marks, hedging and negation word counts), **rule flags** (3: tool-error regex, empty
output, exact duplicate of an earlier step), and **semantic** (20: four cosine similarities
against the task, the final step, the previous step and a novelty term, plus 16 PCA components) —
the last from `model2vec` static embeddings of `potion-base-8M` (DEC-032). **The PCA and the
feature scaler are fitted on the train split only.**

Hyperparameters were chosen by an 8-point grid (2 × 2 × 2 over leaves, learning rate and minimum
child samples) with early stopping on validation NDCG@3. The selected setting is 31 leaves,
learning rate 0.05, minimum child samples 30, stopping at iteration 178. Training takes 24 s on a
laptop CPU with no GPU.

### 3.3 Relative filter width

The filtered view keeps `k` steps per run, and **`k` is relative to the run's length**:
`k = max(2, ceil(0.10 × n_steps))` (DEC-067). A fixed `k` is the wrong width across these
datasets: Who&When's hand-crafted subset has a median of 32 steps and a p90 of 123, against a
median of 6 on the Who&When Pro validation split, so a fixed `k = 2` would keep 38.6% of a typical
Who&When Pro trace but only 8.3% of a Who&When one. The relative width keeps 13.3% of a
hand-crafted trace, giving `k = 4` at its median and `k = 13` at its p90.

The filtered view itself (DEC-011) is the task, the agent list, step 1, the top-`k` scored steps
each with their ±1 neighbours, and the final step. Omitted spans are replaced by a marker line,
and **steps keep their original indices**, so an answer is always in original step numbers.

How much this actually removes from the prompt is a measured quantity and not an assumption: on a
benchmark whose median trace is 6 steps, the shape above keeps almost every step, and what remains
is dominated by the fixed cost of the instructions and the few-shot block. The measurement, per
dataset, is in `reports/m3_readiness.md`, and §7 states the consequence for the cost claim.

### 3.4 Prompt, cap and trimming

Both LLM arms receive the **same prompt**, so RQ2 compares models and not prompts. The prompt asks
for one JSON object naming the guilty agent, the decisive step, an error family and a
self-reported confidence; it carries few-shot examples drawn **only from the train split**. The
prompt and the few-shot file were frozen on 13 December 2026 (DEC-069) and are hash-checked before
any spend; §9 gives the hashes.

The cheap provider meters 8,000 tokens per minute, so prompts are capped at **7,500 metered
tokens** (DEC-065). Over-cap prompts are trimmed by dropping the steps farthest from the top-`k`
set first, protecting the top-`k` steps, inserting `[trimmed N steps]` markers and keeping the
original step numbers. After trimming, **0 prompts exceed the cap**, and **9 of 184 Test A
prompts (4.9%) are trimmed**. A trimmed prompt has had context removed, so it is a different
question; every metric is therefore also reported split by trimmed / untrimmed.

Two measurements underpin the cap. Over 28 successful calls the provider's own `prompt_tokens`
equalled our local `o200k` estimate **plus exactly 276, with zero variance**. The cap cannot by
itself prevent a rate-limit refusal, however: the limit is a *rate*, and two trimmed, under-cap
prompts were still refused with the provider counting 8,301 and 8,111 tokens — an excess over our
estimate of 843 and 1,026, which is not constant. A per-minute refusal is therefore retried as the
rate limiting it is, while a request that exceeds the limit on its own is permanent.

### 3.5 The two arms

- **Cheap arm (A1 full log, A3 filtered view):** `openai/gpt-oss-20b` on Groq's free tier. Because
  that tier allows 200,000 tokens per day — about 45 calls — the cheap arm is run **one day's
  quota at a time** by a resume-safe daily runner that stops *before* a call it cannot pay for
  (DEC-070). Three seeds (DEC-033).
- **Strong arm (A2 full log, A4 filtered view):** `claude-sonnet-5-5` on the Anthropic Message
  Batches API (DEC-064), one seed. The Batches API removes the throughput problem — the queue is
  server-side — at half the token price. Thinking cannot be disabled on this model, so the setting
  closest to our specification is adaptive thinking at `effort: low`; `temperature` is recorded in
  the configuration but deliberately not sent, because the model rejects a non-default sampling
  parameter.

An invalid JSON reply gets exactly one repair retry; a second failure is recorded as an abstention
and **counted as wrong** (DEC-034). An arm is only usable if its invalid-plus-abstain rate is below
5%.

### 3.6 Escalation policy

> **A note on naming.** ML papers call this a *router* [25]; it is a software decision rule, not a
> network device. We write **escalation policy** throughout, and **pre-call** and **post-call
> (cascade)** for its two variants. The code, the command-line interface, the database values and
> the split file `routerfit.txt` keep the shorter name, because those artefacts are frozen and
> renaming them would break reproducibility.

Escalation is **per run**, between the filtered arms A3 and A4 (ADR-5 / DEC-010). An L2-regularised
logistic regression predicts `p̂ = P(the cheap answer is step-exact correct)`, and the rule is
**escalate to the strong arm iff `p̂ < τ`**.

Two escalation policies differ in what they may look at, which is what makes their cost models
differ:

| signal | pre-call | post-call (cascade) |
|---|---|---|
| scorer softmax top-1 probability, margin (top1 − top2), entropy | ✅ | ✅ |
| run length, number of agents | ✅ | ✅ |
| cheap answer == scorer top-1?, \|cheap step − scorer top-1\| | — | ✅ |
| cheap self-reported confidence | — | ✅ |
| cheap abstained / invalid JSON | — | ✅ (forces escalation) |

The **pre-call escalation policy** may only use what is known before paying for the cheap call, so
it can skip that call; its cost is `cost(A3)` when it keeps and `cost(A4)` when it escalates. The
**post-call (cascade) escalation policy** has already paid for the cheap call, so its cost is
`cost(A3)` always, **plus** `cost(A4)` when it escalates.

Both models are fitted on the 100-trace calibration set (router-fit) with **5-fold cross-fitting**, so every
trace's `p̂` is out-of-fold and the τ sweep never sees an in-fold probability. τ is swept from 0
to 1 in steps of 0.01 **offline**, with no API call: all four arms are stored in advance, so every
curve point is a re-reading of answers already paid for. The operating point is the **most accurate
τ costing at most 50% of always-strong that also beats a random-escalation control at the same
rate**, and it is then **frozen and applied unchanged** to the test sets.

> **Deviation, disclosed (DEC-082, 22 December 2026).** The pre-specified design named a
> *different* selection rule — the **cheapest** τ whose calibration step accuracy is at least 90%
> *of* A4's — and on the real calibration data that rule selected **τ = 0.00**, which escalates
> nothing. The rule above is the project's own success criterion (§4.6) used as the selection rule
> instead. Both rules, both policies and both selected operating points are reported in §5.4, and
> §9 states what was changed, when, and why it is still a pre-specification: **the decision was made
> before any test label was read**. Nothing was refitted.

Four reference policies bracket the result (§4.4): always-cheap, always-strong, an **oracle**
that escalates exactly when the cheap answer is wrong, and a **random policy at a matched
escalation rate** averaged over 1,000 draws.

### 3.7 Cost ledger

Every API call is logged with provider, model, purpose, run, seed, input/output/thinking tokens,
list price, billed amount, free-tier flag, latency and status. **Reported cost is tokens × list
price regardless of what was billed** (DEC-014), because the cheap arm's free tier bills USD 0 and
a cost–accuracy curve drawn against zero would make routing look free. A hard **USD 20 cap** is
enforced in code with per-purpose sub-caps, and a call that would breach a cap is refused before
it is sent (DEC-004).

---

## 4. Experimental setup

### 4.1 Datasets and splits

As in §3.1. All numbers reported in this draft are on `val` (915 Who&When Pro runs) or `routerfit`
(100 runs drawn from `val`). `testA` (all 184 Who&When runs), `testB` (120 Who&When Pro
multi-agent runs) and the 943-run Who&When Pro `test` split are **untouched**: DEC-060 forbids any
metric on them until the escalation policy is frozen, and the scorer's evaluation code raises an exception
rather than scoring a test split.

### 4.2 Baselines

| baseline | what it is |
|---|---|
| **B0** | position prior: steps ranked by distance from the label position learned on train |
| **B0r** | random order within a run, seeded |
| **B1** | first tool-error step, else first exact-duplicate step, else B0 |
| **length-only** | the same LightGBM ranker on three length features only (DEC-068) |
| **A1 / A2** | the cheap and strong LLM on the full log |
| **A3 / A4** | the cheap and strong LLM on the filtered view; **A4 is the DuoTrace-style [17] baseline** |
| **B4** | published numbers from other papers, quoted and not re-run (§6) |

### 4.3 Cue-controlled baselines (added December 2026)

The two benchmark audits of §2.5 imply four more baselines, which we added before claiming
anything about RQ1 (DEC-071):

1. **always-first** and **always-last** position rules [20].
2. A **TF-IDF + logistic-regression step classifier** over each step's text, fitted on the
   Who&When Pro train split only [21]. 1–2 grams, sublinear term frequency, minimum document
   frequency 3, 50,000 features, balanced class weights.
3. A **scorer ablation with every text-derived feature removed** — keeping the 14 position, agent
   and step-kind features and dropping all 30 features computed from the step's own text (the
   length/hedging/negation counts, the three regex rules, the four cosines and the 16 PCA
   components). Whatever recall survives this is not cue reading.
4. A **label-leak detector**, described in §5.2.

Every baseline is expressed as a *ranking* over the run's steps and measured with the same
`recall@k` code and the same bootstrap CI as the scorer, so the rows are comparable.

**[21]'s "reasoning stops here" cue detector is deliberately not implemented.** Our literature
source states only *that* the cue exists and that a TF-IDF classifier exploits it; it does not
define the cue's surface form, the window it is measured over, or the decision rule. Building a
detector from that description would mean inventing a method and attributing it to [21]. It is
recorded as pending until that paper itself is read.

### 4.4 The reference escalation policies

Following [28], the escalation result is reported against four references rather than against
always-cheap alone:

- **always-cheap** — never escalate; the accuracy floor and the cheapest point.
- **always-strong** — always escalate; the point the escalation policy must be non-inferior to.
- **oracle policy** — escalate exactly when the cheap answer is wrong. It needs the label, so it
  is unreachable; its accuracy is `cheap OR strong`, which can exceed always-strong whenever the
  cheap model gets a run the strong model misses.
- **random policy at a matched rate** — escalate a uniformly random share of runs equal to the
  measured escalation rate, averaged over 1,000 draws. A policy that does not beat this has spent
  money without learning anything.

### 4.5 Metrics and confidence intervals

The primary metric is **step-exact accuracy**: the predicted step equals the labelled step.
Secondary metrics are agent accuracy, step accuracy within ±1, recall@k for the scorer,
`recall@k_rel` at the production width of §3.3, MRR, abstention rate, dollars per run and
escalation rate.

Metrics are computed **per run and then averaged over runs**, with a **percentile bootstrap 95%
CI resampling runs** (10,000 resamples, seed 42) — runs, because a run is the unit of the research
question (DEC-025). Paired comparisons use an exact **McNemar** test with **Holm** correction over
a family of comparisons declared in advance: each escalation-policy variant against always-strong and against
always-cheap. The bootstrap of a difference resamples the two systems with the **same** run
indices, since both answered the same runs. A run whose label cannot be resolved to a step is
excluded from training and counted as wrong for every system, so no method can profit from it.

The analysis is implemented and unit-tested on synthetic data **before** the test results exist
(`src/agentdoctor/eval/analysis.py`), so the margin, the test, the correction and the comparison
family are fixed in code rather than in prose. `agentdoctor analysis --dry` reports which inputs
are present without reading a label.

### 4.6 Pre-specified non-inferiority test

Fixed before any test data was seen: the escalation policy is **non-inferior** to always-strong
if the **lower bound of the 95% CI on Δ (policy − strong) step accuracy is above −5 points** on the
pooled test set, at **no more than 50% of always-strong's cost**. With n = 184 on Who&When only
differences of roughly 6–11 points are detectable, which is precisely why the margin, the test and
the correction were fixed in advance rather than chosen after the fact.

### 4.7 Seeds and budget

Three seeds for the cheap arm, one for the strong arm (DEC-025, DEC-033). The strong model is not
deterministic even at a fixed configuration, and with one seed we cannot separate its run-to-run
variance from a real difference — stated as a limitation in §7 rather than worked around.

**Total budget: USD 20, enforced in code.** Almost all of the spend to date is the strong arm's
batch calls; the cheap arm contributes a small fraction of it and the cap is nowhere near reached.
The running total moves with each daily cheap-arm run, so the figure is not frozen in this draft:
the ledger is the source, and `docs/PROGRESS.md` §6 carries the current total with its date. Both
arms are counted at **list price** in the ledger's reported and billed columns alike, which means
Groq's free tier is charged against the cap as though it were paid — conservative in the only
direction that matters.

---

## 5. Results

> **Every table below carries its set and its status in the subsection heading.** §5.1 is
> validation, in-domain. §5.2 is validation and train (plus the input-side counts for every other
> split). §5.3 is calibration-set only and exploratory, with no τ frozen. **§5.4–§5.6 are test-set
> results**, computed on 23 December 2026 after DEC-084 opened the sets and after the policy was
> frozen on 22 December. The frozen policy was **applied, never refitted**, and the analysis plan
> was written and unit-tested on synthetic data on 17 December, before any test label existed.
> Source for every test-set number: `reports/m4_results.md`.

### 5.1 RQ1 — step scorer and cue-controlled baselines (**validation, in-domain**)

Who&When Pro validation split, **915 runs, of which 840 are leak-free**. Recall@k averaged over
runs with a percentile bootstrap 95% CI over runs (10,000 resamples, seed 42). `k_rel` is the
production width of §3.3. Source: `reports/rq1_baselines.md` and `reports/scorer_v1.md`.
**Status: validation, in-domain, not frozen as a result — the scorer artefact is frozen, the
comparison is not a test-set claim.**

**Every row is reported twice** (§5.2): on **all** runs, and on the **leak-free** subset — the runs
whose step text carries no `is_injected` / `is_replayed` flag. The marker is deliberately **not**
stripped; both columns come from one code path so they cannot drift.

| row | recall@1 (all) | recall@1 (leak-free) | recall@3 (all) | recall@3 (leak-free) | recall@k_rel (all) | recall@k_rel (leak-free) |
|---|---|---|---|---|---|---|
| B0 (position prior) | 37.1 [34.0, 40.2] | 40.4 [37.1, 43.6] | 75.8 [73.1, 78.6] | 74.5 [71.5, 77.5] | 65.1 [62.0, 68.2] | 67.5 [64.2, 70.6] |
| B0r (random order) | 20.4 [17.8, 23.0] | † | 59.4 [56.3, 62.6] | † | 38.8 [35.8, 42.0] | † |
| B1 (rules + B0) | 38.1 [35.0, 41.2] | 40.5 [37.2, 43.7] | 76.4 [73.5, 79.1] | 75.1 [72.1, 78.1] | 65.1 [61.9, 68.3] | 66.9 [63.8, 70.0] |
| always-first step [20] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 36.9 [33.8, 39.9] | 31.2 [28.1, 34.3] | 12.0 [10.0, 14.2] | 8.6 [6.7, 10.5] |
| always-last step [20] | 36.3 [33.2, 39.4] | 39.6 [36.2, 42.8] | 75.8 [73.1, 78.6] | 74.5 [71.5, 77.5] | 65.1 [62.0, 68.2] | 67.5 [64.2, 70.6] |
| length-only scorer | 62.8 [59.7, 65.9] | 64.6 [61.4, 67.8] | 88.5 [86.4, 90.6] | 87.5 [85.2, 89.6] | 81.7 [79.2, 84.2] | 80.9 [78.3, 83.6] |
| scorer without text features | 58.4 [55.1, 61.7] | 59.1 [55.8, 62.3] | 87.2 [85.0, 89.3] | 86.1 [83.7, 88.3] | 81.5 [79.0, 83.9] | 79.9 [77.0, 82.5] |
| cue detector of [21] | pending | pending | pending | pending | pending | pending |
| label-leak detector (§5.2) | 45.3 [42.1, 48.5] | 40.4 [37.1, 43.6] | 76.6 [73.7, 79.3] | 74.5 [71.5, 77.5] | 70.1 [67.2, 73.1] | 67.5 [64.2, 70.6] |
| **TF-IDF + logistic regression [21]** | **90.5 [88.5, 92.3]** | **90.1 [88.1, 92.1]** | 97.6 [96.5, 98.6] | 97.4 [96.2, 98.5] | 96.3 [95.0, 97.5] | 95.9 [94.5, 97.3] |
| LogReg scorer | 62.9 [59.7, 66.0] | † | 89.6 [87.5, 91.6] | † | 82.9 [80.4, 85.3] | † |
| **full scorer (LightGBM, v1, frozen)** | **84.6 [82.2, 86.9]** | **86.4 [84.0, 88.7]** | 97.0 [95.8, 98.1] | 96.8 [95.5, 97.9] | 94.7 [93.2, 96.2] | 94.3 [92.7, 95.7] |

† B0r and the LogReg scorer come from `reports/scorer_v1.md`, which is outside the two-column code
path, so no leak-free figure exists for them. Marked rather than estimated.

‡ **"Leak-free" means free of the `is_injected` / `is_replayed` marker only.** A second, weaker leak is known and **not** covered by that flag — the trace harness writes *"Repetitive loop: repeating …"* into the observation text — so those runs are counted as leak-free here: **5 of 839 decisive leak-free validation steps (0.6%) against 0 of 5,453 others, and both test sets are unaffected** (§7, limitation 3a; `reports/rq1_surface_cues.md`).

**What the second column does, and it is the opposite of what we expected.** Removing the leaked
runs moves the frozen scorer **up 1.8 points** (84.6 → 86.4) and the TF-IDF probe **down 0.4**
(90.5 → 90.1), so the probe's advantage narrows to 3.7 points but survives with non-overlapping
intervals. The leak detector **collapses onto B0 exactly** (45.3 → 40.4 against B0's 40.4), which
is the internal consistency check: with the flagged runs gone it has nothing left but position.
**The scorer was therefore not leaning on the marker.** Any statement that the leak inflates our
recall by "up to 8.2 points" is an upper bound on what a *cheating* detector could gain and must
not be read as an estimate of contamination.

Three readings, all of which must appear beside any quotation of the 84.6%:

1. **The TF-IDF probe beats our scorer.** 90.5 [88.5, 92.3] against 84.6 [82.2, 86.9] at recall@1,
   with non-overlapping intervals — and **90.1 against 86.4 on the leak-free subset**, where the
   intervals still do not overlap. A bag of words over each step's text — no position, no agent,
   no embeddings, no boosting — localises the decisive step better than the 44-feature ranker.
   [21] reported this pattern on Who&When Pro and it reproduces here. Our scorer's recall is
   therefore not evidence that it understands the failure.
2. **Most of the recall survives with no text at all.** Position, agent and step-kind features
   alone reach 58.4 [55.1, 61.7], 69% of the full scorer's recall@1. Reading the text is worth at
   most 26.1 points on top of trace shape — an upper bound, not a measurement, because position is
   itself a cue [20].
3. **Position alone is strong on this benchmark, in one direction.** always-last reaches 36.3 and
   always-first 0.0, because the Who&When Pro label prior sits at relative position 0.975.

On the 100-run calibration set (router-fit) the same ordering holds with wider intervals: full scorer
85.0 [78.0, 92.0], TF-IDF 81.0 [73.0, 88.0], text-free 65.0 [56.0, 74.0], always-last
21.0 [13.0, 29.0].

**Which words the probe reads (validation, in-domain).** Because reading 1 above requires
knowing what the cue *is*, we inspected the probe's strongest coefficients on the leak-free
validation subset (840 runs, 6,292 steps; `reports/rq1_surface_cues.md`), excluding the leak
bigrams of §5.2. The top 30 n-grams fall into eight groups. The largest is a **reasoning frame** —
`thought ll`, `thought to`, `thought since`, i.e. the trace printing *"Thought: I'll …"* — which
marks a step as *having a written rationale at all* rather than as being wrong (`thought since`:
4.6% of decisive steps against 0.0% of others, lift 127). Next come **justification connectives**
(`since`, `so`, `already`), **conclusion verbs** (`yields`, `suggestion`, `identified`) and, the
cleanest signal in the table, **stated confidence**: `confident` and `am confident` occur in 7.0%
of decisive steps and in **none** of the 5,453 others, so declaring certainty predicts being wrong.
Three groups are framework- or task-specific and cannot be expected to transfer — agent names
(`websurfer`), domain tooling (`df`, `code web_search`) and a **harness-written annotation**
(`repetitive loop`, from observation text the generator itself labelled; §7). Six of the 30 terms
are function words (`the`, `that`, `in`) whose large coefficients come with lift ≈ 1: with
`sublinear_tf` the fit compensates for small dense values, so a coefficient ranking without
occurrence counts would have reported the regulariser as a finding.

### 5.2 A label leak in Who&When Pro (**validation and train**)

The literal string `'is_injected': True` appears in the step text that both the scorer and the LLM
arms are shown. In the `debate` and `dylan` frameworks, a step's content is a serialised
per-agent turn list that still carries the injection harness's own flags.

| split | runs | runs carrying the flag | first flagged step **is** the labelled step | share of split |
|---|---:|---:|---:|---:|
| `train` | 4,376 | 420 | 420 (100%) | 9.6% |
| `val` | 915 | 75 | 75 (100%) | 8.2% |
| WWP `test` (pool) | 943 | 102 | 102 (100%) | 10.8% |
| `routerfit` | 100 | 0 | — | 0.0% |
| `promptdev` | 30 | 0 | — | 0.0% |
| **Test B** (WWP sample) | 120 | **0** | — | **0.0%** |
| **Test A** (Who&When) | 184 | **0** | — | **0.0%** |

Every split is listed, including the two test sets, because the flag is a **string match over text
the model is shown and reads no label at all** — knowing whether an *input* is contaminated is not
a test-set metric, and not knowing would have been the worse failure (§4.3).

**Both test sets are clean, and by construction rather than by luck.** Test A is Who&When, a
different dataset with natural failures and no injection harness at all. Test B is the Who&When Pro
**multi-agent** sample, and every `debate` and `dylan` run in the corpus is single-agent (445 and
152 runs), so the only two affected frameworks are structurally excluded from Test B, the calibration set
and prompt-dev. **The leak touches training and validation data only, and no headline test number
in this paper can be contaminated by it.**

‡ **"Leak-free" means free of the `is_injected` / `is_replayed` marker only.** A second, weaker leak is known and **not** covered by that flag — the trace harness writes *"Repetitive loop: repeating …"* into the observation text — so those runs are counted as leak-free here: **5 of 839 decisive leak-free validation steps (0.6%) against 0 of 5,453 others, and both test sets are unaffected** (§7, limitation 3a; `reports/rq1_surface_cues.md`).

The precision is 100%, not approximately: every run that carries the flag carries it on the
labelled step and on no earlier step. A detector that greps for one fixed string is a perfect
oracle on that slice, worth **+8.2 points over B0** on validation (table in §5.1). This was found
by printing the TF-IDF probe's strongest coefficients, two of which were the bigrams
`is_injected true` and `true is_replayed`.

This is distinct from the surface cue [21] describes: it is not a stylistic regularity left by
injection, it is the ground-truth label inside the input. **The +8.2 points is what a detector that
greps for the string gains over B0 — it is a measure of the oracle, not of how much our own numbers
are inflated.** The second column of §5.1 answers that question directly and the answer is *none*:
the scorer gains 1.8 points when the flagged runs are removed.

We **do not strip the flag**. Stripping it would alter the text a frozen prompt renders, requiring
a new prompt freeze, and would invalidate completed strong-arm runs — to correct a contamination
that no test set has and that is not inflating the validation numbers either. We report both
columns instead, which costs nothing and is checkable by re-running the scan. §7 states what
follows for every number in this paper.

### 5.3 Headroom for escalation (**calibration set only, leak-free, exploratory, not frozen**)

The calibration set (router-fit), 100 runs, cheap arm seed 0 against the strong arm, priced at
ledger list prices. Source: `reports/router_headroom.md`. **All 100 calibration-set runs are
leak-free** (§5.2), so this table has no second column — the all-runs and leak-free figures are
the same numbers.

‡ **"Leak-free" means free of the `is_injected` / `is_replayed` marker only.** A second, weaker leak is known and **not** covered by that flag — the trace harness writes *"Repetitive loop: repeating …"* into the observation text — so those runs are counted as leak-free here: **5 of 839 decisive leak-free validation steps (0.6%) against 0 of 5,453 others, and both test sets are unaffected** (§7, limitation 3a; `reports/rq1_surface_cues.md`).
**Exploratory: no τ is frozen and these are the full-log arms A1/A2, not the filtered A3/A4 the
escalation policy chooses between. Nothing here is a test-set result.**

| policy | step accuracy | escalation rate | $ / run | % of always-strong cost |
|---|---|---:|---:|---:|
| always-cheap | 76.0 [67.0, 84.0] | 0% | $0.000848 | 13.3% |
| always-strong | 85.0 [78.0, 92.0] | 100% | $0.006368 | 100.0% |
| oracle policy | 91.0 [85.0, 96.0] | 24% | $0.002173 | 34.1% |
| random policy @ 24% | 78.0 [70.7, 85.1] | 24% | $0.002173 | 34.1% |

The strong model costs **7.5×** the cheap one per run, and the gap escalation has to work with is
**9.0 points**. The oracle reaches 91.0% at 34.1% of always-strong cost — 6.0 points *above*
always-strong, because the cheap model gets some runs the strong model misses. At n = 100 the
oracle's and the random control's intervals overlap, so the calibration set alone cannot separate
a good policy from a lucky one; the exploratory fits land inside the random control's interval and
are reported as *no evidence that the signals work*.

### 5.4 RQ2 — cost–accuracy curve and escalation result (**test sets, frozen policy applied**)

The test sets were opened on 23 December 2026 under DEC-084, which was recorded and committed
before any metric was computed; the escalation policy was frozen the day before
(`policy-freeze-v1`, post-call cascade, **τ = 0.80**). The policy is **applied, not refitted**:
`p̂ = σ(intercept + Σ coefᵢ·xᵢ)` from the coefficients pinned in the freeze, escalating iff
`p̂ < τ`. Source for every number in this subsection: `reports/m4_results.md`.
**Status: test set, frozen policy, pre-specified analysis. Nothing was changed after seeing it.**

**The result is split between the two test sets, and we report it that way.**

| | Test B (WWP-test, n = 120) | Test A (Who&When, n = 184) |
|---|---|---|
| cheap filtered arm (A3) | 75.8% [68.3, 83.3] at \$0.000762 | 23.4% [17.4, 29.9] at \$0.000892 |
| strong filtered arm (A4) | 79.2% [71.7, 85.8] at \$0.005818 | 35.9% [28.8, 42.9] at \$0.006637 |
| **AD-cascade (frozen, τ = 0.80)** | **90.0% [84.2, 95.0]** at \$0.002216 | **33.7% [27.2, 40.8]** at \$0.006844 |
| escalation rate | 25% | 90% |
| cost as % of always-strong | **38.1%** | **103.1%** |
| Δ step accuracy vs always-strong | **+10.8 [+5.0, +16.7]** | **−2.2 [−4.9, +0.0]** |
| McNemar p (Holm-adjusted) | 0.0010 (0.0029) | 0.2188 (0.4375) |
| non-inferior (lower bound > −5)? | yes | yes |
| beats random escalation at the same rate? | **yes**, 90.0% against 76.7% [72.5, 80.8] | **no**, 33.7% against 34.6% [32.6, 37.0] |
| oracle | 91.7% [86.7, 95.8] at 24% | 41.8% [34.8, 49.5] at 77% |
| **pre-specified criterion (§4.6)** | **PASS** | **FAIL (non-inferior)** |

The cost–accuracy curve for both sets, with this operating point circled, is **Figure 1** in §5.7.

**On Test B the policy does what the method was designed to do.** It is **10.8 points more
accurate than always-strong** — not merely non-inferior — at **38.1% of its cost**, escalating a
quarter of runs, and it beats a random escalation control at the same rate by 13.3 points. The
oracle scores 91.7%, so the frozen policy captures almost all of the available headroom (90.0%
against a 75.8% floor and a 91.7% ceiling). The gain over always-strong is possible for the reason
§5.3 anticipated: the cheap model gets some runs the strong model misses, so a policy that keeps
the right cheap answers can beat the strong arm outright rather than merely approach it.

**On Test A it fails its own criterion, and the failure is informative rather than marginal.** The
policy escalates **90%** of runs, which makes it **more expensive than always-strong** (103.1%,
because a cascade pays the cheap call and then the strong one) while scoring 2.2 points *below*
it. It is technically non-inferior — the lower bound of −4.9 clears the −5 margin — but
non-inferiority at 103% of the cost is not a result worth having, and DEC-080's own precondition is
not met either: at a 90% escalation rate a matched random control scores **34.6% [32.6, 37.0]**,
which is *higher* than the policy's 33.7%, so on this set **the learned signals carry no evidence
of working at all**. We report that as a null and do not rescue it with a post-hoc threshold.

**Why the two sets diverge is measurable, and it is not the escalation model.** The frozen step
scorer's recall@3 is **97.0% [95.8, 98.1]** on validation and **96.0% [92.0, 99.0]** on the
calibration set, but **35.4% [28.2, 42.5]** on Test A (T6). **Five of the nine** escalation signals
depend on that scorer — three are its own top-1 probability, margin and entropy, and two more
(`cheap_matches_scorer_top1`, `cheap_step_distance`) are computed against its top-1 step — so a
policy fitted where the scorer is almost always right is being asked, on Test A, to act on evidence
that is wrong about two thirds of the time. The 90% escalation rate is the
visible symptom: `p̂` is below τ almost everywhere, because the features the model trusts have
stopped being trustworthy. This is the train/test shift declared in advance in §4.2 and 03 §8.3 —
injected failures in Who&When Pro against natural ones in Who&When — now with a number attached.

**Both policies, as §3.7 requires, and what the superseded rule would have chosen (DEC-082).** The
pre-call policy at the τ that 04 §3.5's superseded rule selected — **0.00** — escalates nothing and
is therefore *identical to the always-cheap baseline by construction*: 75.8% [68.3, 83.3] on Test B
and 23.4% [17.4, 29.9] on Test A, at 13.1% and 13.4% of always-strong cost, with Δ of
−3.3 [−12.5, +5.8] and −12.5 [−19.6, −5.4] points. On Test A that lower bound of −19.6 is far
outside the −5 margin. So the rule conflict DEC-082 resolved before the freeze was not academic:
the rule we did not follow would have shipped always-cheap as the headline and failed the project's
own success criterion on both sets, while the rule we did follow passes on one set and produces an
honest null on the other.

**Seed stability (DEC-081).** The three seeds of DEC-033 agree closely and neither verdict depends
on which one is read: Test B gives 90.0 / 90.8 / 90.0% at a 25% escalation rate throughout, with Δ
of +10.8 / +11.7 / +10.8; Test A gives 33.7 / 32.1 / 33.2% at 88–90%, with Δ of −2.2 / −3.8 / −2.7.
Seed 0 is the headline because τ was selected on seed 0 of the calibration set; the other two are a
stability check and are not pooled into it.

### 5.5 In-domain versus out-of-domain (**test sets**)

The two test sets are the in-domain/out-of-domain contrast G5 asks for, and §5.4's table is that
comparison: every system scores far lower on Who&When (Test A) than on the Who&When Pro test split
(Test B). The cheap arm falls from 75.8% to 23.4%, the strong arm from 79.2% to 35.9%, the oracle
from 91.7% to 41.8%, and the frozen scorer's recall@3 from 96.0% on the calibration set to 35.4%.
The direction was predicted in the earlier draft from B0's behaviour; the magnitude was not. What
the escalation result adds to it is narrower and more useful: **the policy transfers to the set its
signals transfer to, and not to the set they do not.** An escalation policy inherits the
distribution shift of whatever it escalates on, which is a property of the design rather than of
this particular fit. §7's first limitation — injected faults rather than natural ones — is the
data-side statement of the same problem, declared before these numbers existed; §5.4 is the first
time this project can put a size on it.

**RQ1 out of domain, with the cue-controlled baselines beside it, as §4.3 requires.** The frozen
scorer does not survive the move either, and the cue baselines are what make that visible. On Test A
its **recall@1 is 5.5% [2.2, 8.8]**, which is *below* the trivial **always-first-step** baseline at
**11.0% [6.6, 16.0]** and below **B1 (rules + position prior)** at 11.0% [6.6, 16.0]; at k = 3 it
reaches 35.4% [28.2, 42.5] against always-first's 36.5% [29.8, 43.6] and length-only's
35.4% [28.7, 42.5]. In other words, out of domain the scorer is **indistinguishable from, or worse
than, baselines that read no text at all** — against 97.0% recall@3 in domain (§5.1, T2). We state
this plainly because the published audits of this benchmark family (§2) exist precisely to catch
claims that do not clear such baselines, and on Test A ours does not. The RQ1 claims of §5.1 are
therefore **in-domain claims**, and we do not generalise them. Test A carries **no leak-marked runs
at all** (0 of 184), so DEC-072's all-runs and leak-free columns coincide on this set and the gap
cannot be explained by contamination.

### 5.6 Trimmed versus untrimmed (**test sets**)

DEC-065 trims a prompt that cannot fit the cheap provider's per-request limit, and a trimmed prompt
is a different question, so every metric is reported both ways. On Test A **9 of 184 runs (4.9%)**
are trimmed, and the frozen policy scores **35.4% [28.6, 42.9]** on the 175 untrimmed runs against
**0.0% [0.0, 0.0]** on the 9 trimmed ones. Not one trimmed run is answered correctly. On Test B no
run is trimmed, so the two columns coincide at 90.0%.

Nine runs cannot carry a confidence interval worth quoting, and we do not claim one: the honest
statement is that the trimmed subset is small, that it scored zero, and that 0/9 is consistent with
anything from "trimming destroys the answer" to "these nine were the hardest traces in the set" —
the 95% interval on 0/9 reaches 28% on its own. What it does rule out is the convenient assumption
that trimming is harmless. The earlier draft expected 20% of Test A to be trimmed and 4.9% is what
the frozen cap produced; the subset is therefore smaller than planned *and* worse than planned.


### 5.7 Why it failed out of domain (**post-hoc, exploratory, not pre-specified**)

> **Everything in this subsection was computed after the test sets were opened and after the
> headline was known.** None of it was pre-specified, none of it revises the policy, τ, the margin
> or any baseline, and none of it is offered as a result. It is offered as *diagnosis*: §5.4
> establishes that the frozen policy failed out of domain, and a reader is entitled to ask why.
> Source: `reports/m4_exploratory.md`.

**The threshold is not the problem.** Sweeping τ across the whole pre-specified grid (0.00 to 1.00
in steps of 0.01) on Test A, the best attainable accuracy is **35.9% at τ = 0.93** — which is simply
always-strong, reached by escalating everything. Accuracy is near-flat across the grid while cost
climbs steeply (F1, left panel). **No choice of threshold recovers the result**, which is more
informative than if some other τ had worked: it locates the failure in the signal rather than in
where the line was drawn. On Test B the same sweep has a broad plateau and the frozen τ sits on it,
at the best accuracy available anywhere on the grid (F1, right panel).

**`p̂` is the symptom, and one number carries it.** The median `p̂` is **0.925 on Test B** and
**0.389 on Test A**. The frozen τ = 0.80 therefore sits above almost the entire out-of-domain
distribution of `p̂`, which is precisely why 90% of Test A runs escalate and 25% of Test B runs do.
A threshold calibrated where the model is usually confident becomes an escalate-everything rule
where it is usually not.

**The upstream cause is a distribution shift in where failures occur.** The guilty step falls in the
**last third** of the log for **69.7%** of validation runs, 61.0% of calibration runs and 66.7% of
Test B — but on Test A **45.3%** of guilty steps are in the **first** third and only 23.8% in the
last (F2). The median relative position is 0.833 in domain against 0.400 out of it, and Test A's
logs are longer (median 10 steps against 6; 90th percentile 65 against 11–12). For a ranker whose
features include step position, this is close to an inversion of the pattern it was fitted to, and
it is consistent with the scorer's measured collapse from 96.0% recall@3 on the calibration set to
35.4% on Test A (§5.4) and with always-first-step beating it at recall@1 (§5.5).

**Removing the scorer does not help — but that is not evidence the scorer helps, and an earlier
version of this paragraph drew exactly that wrong conclusion.** The obvious repair is to drop the
five scorer-derived signals and route on the cheap model's own confidence. Fitted on the
calibration set with the same estimator, settings and cross-fitting as the frozen procedure, and
with τ chosen on the calibration set by the same rule, that policy scores **23.9% on Test A** (9.8
points *below* the frozen policy) and **79.2% on Test B** (10.8 below); a confidence-only variant
collapses to always-cheap, because the selection rule hands it τ = 0.00. So dropping the scorer is
not a repair. **It does not follow that the scorer signals carry information out of domain, and we
previously wrote that it did.** The two policies escalate at very different rates — **20.1%**
against the frozen policy's **89.7%** on Test A — and the strong arm is 12.5 points more accurate
than the cheap one there, so the higher-escalating policy wins whether or not any individual
escalation decision is informative.

**Held to the same escalation rate, the frozen policy does not beat chance on Test A at any
threshold on the grid.** We therefore repeated §4.6's random-escalation control at **every** one of
the 101 pre-specified τ values rather than at the frozen point alone, matching the control to each
point's own realised rate over 1,000 draws (`reports/m4_exploratory.md` §(g)).

| set | policy | τ | escalation rate | routed accuracy | random at the same rate | difference | p |
|---|---|---:|---:|---|---|---|---:|
| Test A | AD-cascade (frozen) | 0.80 | 89.7% | 33.7% [27.2, 40.8] | 34.6% [32.6, 37.0] | **−0.9** [−3.3, +1.1] | 0.859 |
| Test A | no-scorer variant | 0.65 | 20.1% | 23.9% [17.9, 30.4] | 25.9% [23.4, 28.3] | **−2.0** [−4.3, +0.5] | 0.942 |
| Test B | AD-cascade (frozen) | 0.80 | 25.0% | 90.0% [84.2, 95.0] | 76.7% [72.5, 80.8] | **+13.3** [+9.2, +17.5] | < 0.001 |
| Test B | no-scorer variant | 0.65 | 23.3% | 79.2% [71.7, 85.8] | 76.6% [72.5, 80.8] | **+2.6** [−1.7, +6.7] | 0.132 |

*The policy's interval is a bootstrap over runs; the control's and the difference's are over the
1,000 draws of chance with the run sample held fixed, which makes p an exact one-sided
randomisation p-value for the null that this escalation set is no better than a random set of the
same size. Post-hoc and exploratory, like the rest of §5.7.*

On **Test A the frozen policy clears its matched control at 0 of 101 τ values** (0 of the 99
where the comparison is not degenerate by construction), and the no-scorer variant at 0 as well.
**Both policies are at or below chance out of domain once the rate is held fixed.** Of the 9.8
points separating them, **+8.7 are what moving a purely random rule from 20.1% to 89.7% buys on
this set** (25.9% → 34.6%); and when the two are held to exactly the same 37 escalations their Test
A accuracy is **identical** (23.9% each, paired difference **+0.0 [−2.2, +2.2]**), both below the
25.9% a coin flip would have returned. On **Test B the frozen policy clears its control at 71 of
101 τ values** including the frozen one, and beats the no-scorer variant by **+9.2 points [+4.2,
+14.2]** when both are held to the same 28 escalations — so the in-domain win is a win of the
*choice* of runs, not of the rate, while the out-of-domain comparison is nothing of the kind.

**AUROC says why, and the two targets disagree.** `p̂` is fitted to rank `cheap answer is correct`,
but escalating only pays on runs where the **strong arm is right and the cheap arm wrong**.

| set | target | AUROC of `p̂` [95% CI] | informative direction |
|---|---|---|---|
| Test B | cheap answer is correct | **0.973** [0.943, 0.995] | above 0.5 |
| Test A | cheap answer is correct | **0.600** [0.513, 0.682] | above 0.5 |
| Test B | strong right and cheap wrong | **0.091** [0.044, 0.149] | below 0.5 |
| Test A | strong right and cheap wrong | **0.624** [0.527, 0.721] | below 0.5 |

*Percentile bootstrap over runs, 10,000 resamples. The second target's informative direction is
*below* 0.5 because the policy escalates on **low** `p̂`.*

Out of domain `p̂` still ranks `cheap correct` slightly above chance — 0.600, with a lower bound
above 0.5 — so it is not literally noise. But on the target that decides whether escalating is
worth anything it is **inverted**, 0.624 with the whole interval above 0.5 where below 0.5 is the
useful direction: the runs the policy is most confident about are disproportionately the ones the
strong model would have rescued, so it spends its escalations on the runs least likely to benefit.
That is a mechanism for landing *below* a random control rather than merely level with it. The two
findings are consistent because most Test A runs the cheap arm gets wrong are runs the strong arm
gets wrong too (107 of 184 are wrong under both arms), so identifying a cheap-arm failure buys
nothing unless the strong arm would have fixed it. **§5.4's statement — that at a 90% escalation
rate the frozen policy does not beat a matched random control — therefore needed no qualification,
and the qualification an earlier draft added to it is withdrawn.** In domain the same `p̂` is
sharply informative on both targets (0.973 and 0.091), which is what the in-domain result rests on.

**A scorer trained on natural failures does far better, which is consistent with the cause being the
training source rather than the task — but does not establish it (exploratory).** Under 5-fold
cross-validation *inside* the
out-of-domain set — folds grouped by question, the PCA fitted inside each training fold, our own
fixed settings, no tuning on held-out folds, 10 repeats — the same feature set reaches **30.7%
[±1.4] recall@1** and **63.8% [±2.8] recall@3**, against the frozen scorer's **5.5%** and
**35.4%**. Two further numbers from the same experiment matter more than the headline one. First,
**the frozen scorer is worse than chance at recall@1 out of domain** — 5.5% against a uniform
ranking's 9.5% — so it is not merely uninformative there, its ordering is actively misleading,
which is what an inverted position prior predicts. Second, a length-only control trained under the
identical protocol reaches 20.8% / 48.8%, so length is a real part of the signal but not most of
it. **This is cross-validated on a test set we have already opened, with the feature set chosen
while those labels were visible: it is evidence about why the frozen scorer failed, and it is not a
performance claim.** **Nor does it isolate "planted against natural" as the operative variable.**
The two sources differ in several ways at once — the fault's origin, but also log length (median 10
steps against 6, 90th percentile 65 against 11–12), the number of agents, the trace format and the
harness that wrote it — and this experiment varies all of them together by changing which corpus
the scorer trains on. What it shows is that **a scorer fitted inside the out-of-domain corpus ranks
its guilty steps far better than one fitted outside it**, which is consistent with the training
source being the cause and rules out "natural failures are unrankable"; it does not separate the
fault's origin from the surface properties that travel with it. Separating them needs natural and
planted failures over logs matched on length and format, which no public dataset we could find
provides. **The nearest published attempt matches on the question instead:** *Same Question,
Different Fault* [35] (preprint, arXiv:2612.30344) builds 339 matched pairs from Who&When Pro — the
same question and the same actor sequence with the fault injected at a different **position** —
locating single injections at 73.8 / 70.4 / 54.8% and both members of a pair at 56.6 / 49.3 / 29.8%.
**Both members of each pair are injected**, so it varies position and not origin, and the comparison
this paragraph asks for remains unmade. **Appendix K.2 tests the nearest remedy and it fails, but it
does not settle the question either** — the outside corpus it trains on is 482 injected runs to 215
natural ones, so natural failures were added to a planted corpus rather than substituted for it.
Even so, it does not rescue the pipeline on its own — under the better
rankings the filtered view would hold the guilty step 73.9% of the time against 65.7%, still
leaving roughly a quarter of runs unanswerable by either arm. Source:
`reports/scorer_v2_exploratory.md`.

**There was something to find, which makes it a targeting failure rather than an impossible set.** A
perfect oracle reaches **41.8%** on Test A — six points above always-strong — so headroom existed.
Sharper: the frozen policy's *own* 33.7% was attainable by escalating **10.3%** of runs at
**$0.001577** per run (23.8% of always-strong), against the **89.7%** and **$0.006844** (103.1%) it
actually spent. **Identical accuracy for 4.3× the money.** That gap is the avoidable cost, and it is
what "the escalation rate is what makes the saving" means in practice. The genuine ceiling on Test A
is the benchmark itself: **107 of 184 runs (58%) are answered wrongly by both arms**, against 10 of
120 (8%) on Test B, and no escalation policy can reach those.

**The pipeline degrades at two points, not one, and the second one bounds everything else.** The
cheap and strong arms both answer from the *filtered* view (§3.3), so a run whose guilty step the
filter drops is unanswerable by either of them. Replaying the stored rankings the arms actually ran
against, with the frozen filter width and kept-set rule, the guilty step is inside the view for
**96.9%** of validation runs, **96.0%** of calibration runs and **96.7%** of Test B — but for only
**65.7%** of Test A. **About a third of Test A was therefore unanswerable before any model was
called**, which caps the always-strong reference at roughly 65.7% however good that model is, and
accounts for a large share of the 107 of 184 runs that both arms get wrong. This is the same root
cause one stage earlier rather than a separate defect: the filter is driven by the same scorer that
does not transfer. **How much that ceiling actually cost is a separate question, and the answer is
"less than it sounds".** Both arms were also run on the **full log** (A1 and A2), so the comparison
is paired and already stored: on Test A the strong arm reaches **38.0% [31.0, 45.1]** with the whole
trace against **35.9% [28.8, 42.9]** filtered — a paired difference of **−2.2 points
[−7.6, +3.3]**, an interval spanning zero. The filter destroys about ten answerable runs (the
full-log strong arm recovers 15.4% of the 65 hidden ones, the filtered arm 0%) and *gains* roughly
five points on the runs where the guilty step survives (55.5% against 50.4%), and on this set the
two effects nearly cancel. **Filtering removes noise and evidence at the same time**; out of domain
its recall falls far enough for the second effect to catch up with the first. It does not excuse the policy's cost failure — escalating 90% of runs at 103.1%
of always-strong cost is a verdict about targeting, and a third of those escalations paid the
strong model to read a view with no answer in it. (This check was prompted by a separate
diagnostic run with a 24-feature proxy scorer, which put the same quantity at 62.4%; the figures
reported here replay the frozen scorer instead.)

**Figure 1 (F1).** Cost against step-exact accuracy on both test sets, with the frozen operating
point circled, both single-model baselines and the oracle ceiling. The τ sweep shown is exploratory;
the circled point is the pre-specified result.

![F1 — cost against accuracy on both test sets](../../reports/figures/f1_cost_accuracy.png)

**Figure 2 (F2).** Where the guilty step falls, in domain against out of domain — the shift that
breaks the scorer, and with it the policy.

![F2 — the label-position shift](../../reports/figures/f2_label_position.png)


### 5.8 A third dataset — the frozen policy again, and whether local tuning repairs it (**pre-specified, DEC-099**)

> **Everything in this subsection was fixed and committed before the first paid call**: the three
> tests, the two candidate rules, the choice rule between them, both tie-breaks, the main measure,
> the smallest detectable effect and a stop condition. The 280 held-out labels were **sealed out of
> the database** behind a published sha256 until the chosen rule had been frozen and tagged, and
> were opened once, which is recorded in the commit history.

**Dataset.** 400 failed trajectories from a tool-use agent benchmark with human-written step labels,
disjoint from both earlier datasets (maximum cosine **0.61** against Who&When and against Who&When
Pro, nothing matching exactly after normalisation, nothing inside our 0.90 review band). Grouped
into **232 task groups** by near-duplicate task description within a domain and split **120
calibration / 280 held out** at a fixed seed, whole groups only, with no group on both sides.

**The three tests.** *Test 1:* the frozen policy — `policy-freeze-v1`, cascade, τ = 0.80,
coefficients and all — applied and never refitted. *Test 2:* the rate-based early-warning rule of
§5.7 at its two fixed limits. *Test 3:* **one** new rule, chosen on the 120 calibration runs from
exactly two candidates — (a) escalate when the two cheap models name a different step, zero fitted
parameters; (b) a policy refitted on calibration with target *"cheap wrong **and** strong right"*,
grouped 5-fold cross-validation over the calibration task groups, every probability out-of-fold.

**Table 9. The third dataset, 280 held-out runs.** Intervals resample whole task groups.

| | escalation | accuracy | cost/run | Δ vs rate-matched random |
|---|---:|---:|---:|---:|
| **Test 1** frozen policy, applied unchanged | 90.0% | 33.9% | $0.006651 | +0.29 [−1.44, +2.06] |
| **Test 3** chosen rule — the two cheap models disagree | 58.2% | 32.1% | $0.004942 | +2.81 [+0.01, +5.59] |
| always-cheap | 0% | 21.4% | $0.000896 | — |
| always-strong | 100% | 35.0% | $0.007291 | — |
| oracle (not achievable) | — | 41.1% | — | — |

**Test 1 fails, in the same expensive direction as §5.4's out-of-domain result.** 33.9% against
always-strong's 35.0% at **91% of always-strong's cost** — less accurate and barely cheaper — with
routing worth **+0.29 points** over escalating the same number of runs at random, interval
containing zero. **Two benchmarks of natural failures, two failures of the same frozen artefact**,
which is what moves the claim from "it failed on Who&When" to "it did not transfer".

**Test 2 fires, from the inputs alone.** The frozen policy escalates 90.0% of the held-out runs,
above both the 37.0% half-cost limit and the **87.0% break-even limit**, so the rule correctly
flags — *before any label is read* — that this policy costs more than always-strong. All nine
signals it reads are properties of the input and of the cheap model's own output, which is why it
can be computed on a sealed test set at all.

**Test 3: chosen by the rule, and not established.** Candidate (a) won on calibration by **3.78
points** (+5.51 against +1.74), outside the 1.0-point tie-break band, so the tie-break never
applied. On the held-out set it reaches 32.1% at **68% of always-strong's cost** with **+2.81
points** of routing value — roughly ten times Test 1's point estimate. **But +2.81 is below the
3.4-point effect the pre-specified power calculation says 280 runs can detect**, and its lower bound
of +0.01 is a hair from zero. We report it as **not established**, not as a win, and the plan stops
here: no third candidate, no re-tuned threshold.

**Why it cannot do much better, in one number.** On **85 of 280 runs (30%) both models blame the
same wrong step** — they agree, confidently, and are both wrong. Neither a disagreement rule nor a
confidence threshold on either model has anything to work with on those runs. It is a property of
the two models rather than of the router, and it bounds any method of this shape.

**Why the fitted rule's accuracy is lower than the frozen policy's while its Δ is higher.** Δ is
measured against a control escalating at the *same* rate. At 90% escalation the frozen policy is
nearly always-strong, so its accuracy approaches always-strong's while its choosing is worth
nothing; at 58% the fitted rule makes real choices and makes slightly better ones than chance.
Accuracy asks how good the answers are; Δ asks whether the router earned them.

**Verification.** Both headline Δ figures were recomputed by different arithmetic — once in closed
form, once by drawing the rate-matched control 2,000 times — agreeing to 0.03 points.

**Five limits travel with every number above.** (i) Each run is **one** agent with tools and a
simulated user, not a multi-agent team, so only step attribution is measured and the "which agent"
question does not exist. (ii) The labels were produced with **model-assisted pre-annotation** from
three frontier models, and the authors measure the anchoring on this exact subset: Gemini 76.8%,
Claude Opus 64.5%, GPT 53.2% exact match with the final human label — **the strongest anchoring is
toward Gemini, not toward the Claude family our strong arm belongs to**, though 64.5% is far above
chance and we report the concern either way. (iii) Those pre-annotators saw gold outcomes and
benchmark failure details our arms never see, so 64.5–76.8% is not a ceiling our arms should be
expected to approach. (iv) We use the **English** edition; the source states the paper evaluates the
Chinese one, so no number here is comparable with the source paper's and none is compared. (v) **100
of the 400 runs exceed our prompt cap and lose context** — and the strong arm says so unprompted,
abstaining on 11 of 120 calibration runs with explanations naming the missing steps. Both arms see
the same trimmed view, so the comparison stays like-for-like, but absolute accuracy is bounded by it.

---

## 6. Comparison with published results

**As reported by the authors; not re-run by us.** Every figure is the paper's own claim, recorded
from our literature review of 14 December 2026. Subset labels are the authors'. Blank cells mean
the paper does not report that number, not that it is zero. These are **not** a leaderboard our
numbers can be inserted into: the methods use different models, prompts, subsets and settings.

### 6.1 Who&When [1]

| work | ref | venue | agent acc. | step acc. | cost reported? |
|---|---|---|---|---|---|
| Who&When (own best) | [1] | ICML 2025 | 53.5% | 14.2% | no |
| CHIEF (algorithm-generated) | [8] | preprint | 76.8% | 52.0% | cost section, no trade-off |
| CHIEF (hand-crafted) | [8] | preprint | 77.6% | 29.3% | as above |
| Adaptive Influence Graphs (algorithm, Opus-5) | [9] | preprint | 71.2% | **55.2%** | **no** |
| FALAT (algorithm) | [10] | preprint | — | 46.0% | none in main text |
| FALAT (hand-crafted) | [10] | preprint | — | 29.1% | none in main text |
| FAMAS (overall) | [11] | preprint | — | 29.35% | not quantified in abstract |
| TRIAGE (Kimi K2.5) | [19] | AACL-IJCNLP 2026 | — | 42.4% top-1, 73.9% top-5 | **yes: ~$0.09/trace, $15.53 / 178 traces** |
| StepFinder (algorithm) | [13] | KDD 2026 | — | 29.6% | 0.61 s/run |
| StepFinder (hand-crafted) | [13] | KDD 2026 | — | 23.0% | 0.61 s/run |
| ReCast (algorithm, Hit@1) | [15] | preprint | — | 45.4% | no $ |
| MASPrism (hand-crafted, top-1) | [16] | ASE 2026 | — | 27.6% | 6.69× faster than its baseline |
| DuoTrace (best) | [17] | preprint | 72.3% | 50.0% | **yes: up to 73% fewer tokens** |
| CoLFA (cheap flash models) | [18] | preprint | — | 44.6–46.7% | **yes: Cost-of-Pass, 66–90% fewer tokens** |
| AgentDebugX (9B, exact agent+step) | [23] | preprint | — | 28.8% (joint) | no |
| AgenTracer (8B, RL-trained) | [12] | ICLR 2026 | \+ up to 18.18% over Gemini 2.5 Pro / Claude 4 Sonnet | — | no |

### 6.2 Who&When Pro [2] and other benchmarks

| work | ref | venue | reported result |
|---|---|---|---|
| Who&When Pro (own best, text) | [2] | preprint / ICML 2026 workshop oral | step accuracy up to 73.9%; error-mode macro-F1 22.2% |
| ReCast | [15] | preprint | **Hit@1 91.4% on Who&When Pro** |
| Auditing Failure Attribution | [21] | preprint | TF-IDF finds the injected step **95–100%** in some systems; fine-tuned judges drop **31–99 points** when the cue is removed; a classifier is right on 65.7% of injected but 20.0% of natural failures |
| Structural Baselines Matter | [20] | preprint | position rules score close to several published methods |
| TraceElephant | [3] | ACL 2026 | full traces raise agent accuracy ~22% and step accuracy up to 76% (relative) over output-only logs |
| TRAIL | [5] | preprint | best model (Gemini 2.5 Pro) ~11% overall |
| LongRCA Bench | [6] | preprint | best method 24.1% exact root step; comparisons do not hold under matched cost |
| MP-Bench | [7] | preprint | only 16.2% of failing steps chosen by all three experts |
| MAST | [4] | NeurIPS 2025 | expert agreement κ = 0.88 |

### 6.3 Routing, outside failure attribution

| work | ref | venue | reported result |
|---|---|---|---|
| FrugalGPT | [26] | TMLR 2024 | matches GPT-4 at up to 98% lower cost |
| RouteLLM | [25] | ICLR 2025 | over 2× cost reduction without losing quality |
| TACIT-Switch | [27] | preprint | +7.4 to 11.1 points task success at similar cost (task execution, not diagnosis) |

### 6.4 How to read §5.1 against this section

ReCast [15] reports **Hit@1 91.4% on Who&When Pro** against our scorer's 84.6% recall@1 on our
validation split. We do not claim our scorer is competitive with it, and the two numbers are not
directly comparable in any case — different splits, different protocols. Our scorer is a free
component that makes the routing study possible, not a contribution to the attribution
leaderboard. Given §5.1 and §5.2, the honest statement is stronger: **on this benchmark, a TF-IDF
bag of words beats our scorer, and 8.2% of the validation split has the label written in its own
input.**

---

## 7. Limitations

**1. The headline result does not transfer, and this is the central limitation of the work.** The
frozen policy passes its pre-specified criterion on Test B and fails it on Test A (§5.4). Out of
domain it escalates 90% of runs, costs **103.1%** of always-strong — more than the model it exists
to avoid — and does not beat a random escalation control at that rate, nor, post-hoc, at any of the
other 100 thresholds on the pre-specified grid (§5.7). Everything we claim about
cost saving is therefore an **in-distribution** claim. We do not know, and this study cannot tell
you, whether the in-domain win would survive on a third benchmark; we know only that it did not
survive the one move we were able to test. §5.7 traces the mechanism post-hoc (the scorer's
recall@3 falls from 96.0% to 35.4%, the median `p̂` from 0.925 to 0.389, no threshold on the
pre-specified grid recovers the result, and the AUROC of `p̂` for *strong right and cheap wrong*
is inverted out of domain at 0.624 [0.527, 0.721] where below 0.5 is the useful direction), but a
mechanism is not a remedy — and the diagnosis is **partial**: a policy stripped of every
scorer-derived signal fails out of domain too, so we established that the signal set as a whole did
not transfer without establishing **which part of it** is responsible. **The honest summary is
that a cost-aware escalation policy is only as portable as the signal it escalates on, and ours was
not portable.** The obvious next study — fitting the policy on a calibration set drawn from both
sources and freezing it again — is new work with a new pre-specification, not a repair of this one,
and we deliberately did not do it here: τ cannot be refitted after the test sets have been read
without destroying the pre-specification that makes the rest of this paper checkable. **Exploratory
evidence suggests that study would be worth running** (§5.7: a scorer cross-validated on natural
failures reaches 30.7% recall@1 where the frozen one reaches 5.5%), **and that it currently has
nowhere clean to be tested.** We checked the four published natural-failure benchmarks available
to us, on metadata alone and without scoring anything, and none of them clears every bar
(`reports/traceelephant_check.md`, `reports/fresh_dataset_check.md`):

* **TraceElephant** has the right label shape — a responsible agent and an integer decisive step —
  and the wrong questions: **135 of its 220 traces reuse a Who&When question verbatim**, leaving 41
  non-overlapping question-answering traces, too few to carry a pre-specified headline.
* **SymFail** (536 human-annotated trajectories over AG2, CrewAI and Magentic-One, CC BY 4.0 on its
  annotations) is the closest: its WebArena-Verified Hard half, **462 trajectories, has zero
  question overlap with either of our sets**. But **31 of the 33 AssistantBench dev questions it
  also draws from are verbatim in Test A** (§3.1), so that subset must be excluded; it localises
  failures to a node in an event graph with **no responsible-agent label at all** and 18% of its
  labels on a `final_result` node rather than a step, so it cannot score our metric without a
  graph-to-step mapping we would have to invent; and it is currently published only as an
  anonymised review artefact.
* **AgentFail** (267 annotated cases) carries **no licence of any kind**, and its failures are
  low-code platform workflows rather than multi-agent LLM conversations, with a platform node id
  in place of a step index.
* **AFTraj-2K** (AgentForesight, arXiv:2605.08715) is the **best-shaped candidate of the four and
  fails on a different axis.** It is the only one carrying an integer `mistake_step`, a
  `mistake_agent` role **and** a planted/natural flag (`unsafe_source`) in one file, under a
  permissive licence, with 1,114 failed trajectories of which **386 are natural**. Two problems.
  **(a) Its natural labels are machine-made:** a *propose-and-verify* ensemble of LLM proposer and
  verifier calls, with **no human verification and no inter-annotator agreement reported** — against
  Who&When Pro's 94% step-label approval, TraceElephant's α = 0.64 and SymFail's three annotators
  plus a reviewer. Scoring **our** LLM diagnoser against labels an LLM ensemble wrote would measure
  agreement between judges, not accuracy. **(b) It overlaps us:** **79 of its 1,114 trajectories
  reuse a Test A question verbatim**, covering **79 of Test A's 142 distinct questions (55.6%)**,
  all in its GAIA-derived `agentic` domain and 59 of them in the natural stream. Excluding those
  leaves **327 natural non-overlapping trajectories** — a workable size, so the labels are the
  problem and not the size. Details in `reports/aftraj_check.md`.

Until a genuinely independent natural-failure benchmark with an *(agent, step)* label exists, the
transfer question cannot be settled, and we would rather say that than imply the next study is
merely a matter of effort. **What four checks have narrowed is the shape of what is missing**, and
it moved once: it is no longer "a benchmark with the right labels" — AFTraj has them — but **"a
benchmark with the right labels whose natural ones a human has checked"**. A human-verified subset
of AFTraj's natural stream, with an agreement figure, would be enough, and it is the one thing worth
asking its authors for.

**1a. Two test sets is a weak basis for a claim about shift.** We observe one in-domain result and
one out-of-domain result. That is enough to establish that transfer *can* fail and to identify a
plausible mechanism; it is not enough to characterise *when* it fails, how large the effect is in
general, or which benchmark properties predict it. A reader should treat "escalation policies
inherit the shift of their signal" as a hypothesis this study supports with one clean case, not as
an established rate.

**1b. A third of Test A was unanswerable by any of our systems, and we did not know that when we
designed the comparison.** Both arms read the filtered view, and on Test A the guilty step is
inside that view for only **65.7%** of runs, against 96–97% on all three in-domain sets (§5.7). The
always-strong baseline every non-inferiority test is measured against is therefore capped at
roughly 65.7% on that set. In practice that ceiling was not what limited it — the same model given
the **full** log reaches only 38.0%, a paired 2.2 points better with an interval spanning zero
(§5.7) — so the honest statement is that the filter is a real design weakness whose measured cost
on this set is small, not an explanation of the result.
We report Test A results as they stand rather than restricting to the answerable subset, because
choosing a subset after seeing the results is exactly the move the pre-specification exists to
prevent — but a reader comparing our Test A numbers with a system that reads whole logs is not
comparing like with like. A pipeline that filters before diagnosing should report this visibility
rate as a matter of course, and we did not plan to.

**2. Injected faults, not natural ones.** Who&When Pro's failures are made by replaying a good run
and injecting a fault. Nothing trained on them is guaranteed to transfer to failures that happen
on their own. [21] measures this directly: a classifier right on 65.7% of injected failures was
right on only 20.0% of natural ones. This is why Who&When is held back untouched, and why every
number in §5.1 is labelled in-domain. **We tested the nearest available remedy and it did not work,
and it also did not settle the question.** A scorer trained on a published outside corpus that
*includes* natural failures, selected entirely on that corpus and tested once here, reaches 9.9%
recall@1 against a 9.5% uniform ranking. ⚠️ **That corpus is majority-planted — 482 of its 697
training runs are injected against 215 natural — so natural failures were added to a planted corpus
rather than exchanged for it, and the corpora differ in log length, agent roles, task mix and harness
as well.** The honest position is therefore: adding natural failures from outside did not transfer,
a scorer fitted inside the target corpus does far better (30.7%), **and which of those two changes is
responsible is not established by anything we have run.**

**3. A label leak, and what it does and does not do.** §5.2 found `'is_injected': True` inside the
step text on 8.2% of validation runs, always on the labelled step. Three things follow, each matched
to what §5.1 and §5.2 actually measured. **(a) It did not inflate our scorer's recall.** Removing the
flagged runs moves the frozen scorer **up 1.8 points** (84.6 → 86.4), so it gained nothing from the
marker; the **+8.2 points** figure is what a *detector that greps for the string* gains over B0, and
is a measure of that oracle rather than of our numbers. An earlier draft of this limitation called
those 8.2 points "attributable" to the scorer, which the leak-free column contradicts. **(b) The LLM
arms see the marker too**, because they are shown step content verbatim, so a cheap-arm or
strong-arm answer on an affected **validation** run may be a read rather than a diagnosis — but no
test-set number is affected, because **Test A, Test B, the calibration set and prompt-dev all carry
0 flagged runs, by construction rather than by luck** (§5.2: the two leaking frameworks are entirely
single-agent, so they are structurally excluded from every multi-agent sample). **(c) The residual
risk is in training, not evaluation.** DEC-072's two columns split the *evaluation* set; the scorer
and the TF-IDF probe were both **fitted** on data containing the marker, and refitting them on a
leak-free train split is the natural follow-up and is **not** done here. We did not strip the flag,
because doing so would change the text a frozen prompt renders and invalidate completed, paid-for
runs.

**4. Length and position artefacts.** A length-only model reaches 62.8% recall@1 and 81.7% at the
production width, 21.8 and 13.0 points behind the full scorer. Position alone (always-last) reaches
36.3%. Most of what the scorer knows is trace shape, which is the regularity fault injection
creates [20].

**4a. The surface cues are nameable, and three of eight groups will not transfer.** §5.1 lists the
30 strongest n-grams of the TF-IDF probe on leak-free validation (`reports/rq1_surface_cues.md`).
The largest group is a **reasoning frame** (*"Thought: I'll …"*) that marks a step as having a
written rationale rather than as being wrong, and three groups are properties of the data rather
than of the failure: **agent names** (`websurfer`), **task tooling** (`df`, `code web_search`) and
a **harness-written annotation** — `repetitive loop`, from a string the trace generator wrote into
the observation text (*"Repetitive loop: repeating 'go to microwave 1' 3 times"*). That annotation
is a second, much weaker instance of limitation 2: it is the generator describing the fault inside
the input, it affects 5 of 839 decisive validation steps (0.6%) against 0 of 5,453 others, and it
is **not** covered by the `is_injected` / `is_replayed` flag of §5.2, so those runs count as
leak-free in every table in this paper. We state it rather than correct it: re-defining the
leak-free subset over 5 validation runs would change a quantity §5.1, §5.2 and three reports
already carry, and the leak-free refit planned as a labelled diagnostic is where it belongs.
Nothing in §5 is affected at the reported precision, and no test-set number can be affected,
because both test sets are structurally free of the injection harness (§5.2).

**4b. The filtered view is not a cost lever on this benchmark.** §3.3's filtered view was expected
to remove a large share of the prompt. Measured per dataset (`reports/m3_readiness.md`), it removes
little on Who&When Pro and more on Who&When, for a structural reason: where the median trace is
six steps, DEC-011's shape — first step, top-`k` with both neighbours, last step — keeps almost
everything, and the remainder is the instructions and the few-shot block, which the filter does not
touch. Any cost result in this paper therefore has to come from **routing**, i.e. from not calling
the strong model at all, and the filtered arms should be read as a published-baseline comparison
(A4 is the DuoTrace-style baseline) rather than as our cost mechanism. We report it as a measured
negative rather than leaving the earlier assumption in the method.

**5. Trimming changes the question, and the trimmed runs all failed.** **9 of 184 Test A prompts
(4.9%)** exceed the cheap provider's per-request cap and have context removed before the model sees
them — fewer than the 20% an earlier estimate expected, because the frozen cap was measured rather
than assumed. Every metric is reported split by trimmed and untrimmed and the two are never merged.
**On the trimmed subset the frozen policy scored 0 of 9** against 35.4% [28.6, 42.9] on the
untrimmed remainder (§5.6). Nine runs cannot support an interval worth quoting — a 95% bound on 0/9
reaches roughly 28% on its own — so we claim only that trimming is *not* demonstrably harmless, and
that a system deployed against a provider cap should measure this rather than assume it.

**6. Strong-model non-determinism with one seed.** The strong arm runs once. Thinking cannot be
disabled on the model, so its output is not deterministic, and with one seed we cannot separate
its run-to-run variance from a real difference. Where the cheap arm's three seeds disagree, we can
say so; where the strong arm varies, we cannot.

**7. Provider rate limits shaped the experiment, not just its cost, and they changed part-way
through.** The cheap arm ran on the provider's free tier for most of the study — 200,000 tokens a
day, about 40–45 calls, at 8,000 tokens a minute — so the three seeds took weeks of calendar time
and most of Test A was collected at that pace. On **23 December 2026** a paid developer tier took
effect (250,000 tokens a minute, 500,000 requests a day, measured from the provider's own rate-limit
headers), and the remaining 2,292 calls finished in a single afternoon. Two consequences a reviewer
should weigh. First, the **7,500-token prompt cap of §3.4 exists because of the free tier's
per-minute limit**, not because of any methodological choice, and we would not defend it on its
merits; it is frozen into every result and cannot now be changed. Second, the **client-side rate
limiter was the one frozen value amended mid-study** (8,000 → 250,000 tokens a minute), disclosed
as a protocol deviation in §9: a rate limiter cannot alter a prompt, a schema, an output budget or
a returned token, and the prompt cap did not move with it, so every prompt remains byte-identical
to the ones already answered. All cheap-arm cost in this paper is reported at list price regardless
of tier (§4.5), which over-states what was billed before 23 December and matches it after.

**8. One cheap model and one strong model.** Every result is `gpt-oss-20b` against
`claude-sonnet-5-5`. We cannot distinguish "cheap-to-strong routing works for failure attribution"
from "this particular pair has this particular gap". A second cheap model is the first robustness
check a reviewer will ask for, and we do not have one.

**9. Small evaluation sets, and a 100-run calibration set carrying more weight than its size.**
Test A is 184 runs, Test B is 120, so only differences of roughly 6–11 points are detectable. The
**calibration set is 100 runs**, and everything frozen rests on it: the logistic model's nine
coefficients, the selection of τ from a 101-point grid, and the comparison against the random
control. A hundred runs is thin for fitting nine parameters and then choosing a threshold on the
same data, even with 5-fold cross-fitting, and §5.3 recorded before the freeze that at n = 100 the
oracle's and the random control's intervals already overlapped. We cannot separate "the policy was
fitted on too little data to transfer" from "the signal does not transfer" with the evidence here;
§5.7's finding that *no* threshold recovers Test A points at the signal, but a larger calibration
set might have chosen a τ that degrades more gracefully, and we did not test that. MP-Bench [7] found
that three experts agree on the failing step only 16.2% of the time, so exact-step accuracy against
one label is a lower bound on any method's usefulness — including every number in §6.

**10. The cue detector of [21] is missing.** We implemented its TF-IDF probe but not its
"reasoning stops here" detector, because our literature source does not define it precisely enough
to implement without inventing it (§4.3).

**11. No novelty guarantee.** G1 rests on a search carried out on 14 December 2026. The field
moves weekly, and a re-check is scheduled for 1 February 2027.

---

## 8. Conclusion

We asked when a cheap model is enough to attribute a multi-agent failure, and we answered it with a
policy that was frozen before the answer could influence it. The answer has two halves and they
point in opposite directions.

**In distribution, cheap is usually enough, and the saving is large.** On the held-out split of the
benchmark family the policy was calibrated on, escalating a quarter of runs reached **90.0%
[84.2, 95.0]** step-exact accuracy against **79.2% [71.7, 85.8]** for always calling the strong
model, at **38.1%** of its cost — more accurate *and* cheaper, beating a matched random-escalation
control by 13.3 points. Routing between a cheap and a strong judge is therefore a real lever for
failure attribution, which is what RQ2 asked.

**Out of distribution the same frozen policy failed its own pre-specified criterion, and failed it
in the most expensive direction.** On a different failure benchmark it escalated 90% of runs, cost
**103.1%** of always-strong — more than the model it exists to avoid — scored 2.2 points below it,
and did not beat the random control at that rate. It cleared the non-inferiority margin on a
technicality (**−2.2 [−4.9, +0.0]**) while delivering no saving whatever, which is a useful
reminder that non-inferiority alone is not a result: a cost-aware method must clear a cost bar too,
and ours is written into §4.6 precisely so that this case could not be reported as a success.

**The mechanism matters more than either number.** Post-hoc (§5.7), the step scorer the policy
escalates on collapses from 96.0% recall@3 on the calibration set to 35.4% out of domain, `p̂`'s
median falls from 0.925 to 0.389, and the frozen threshold ends up above almost the entire
out-of-domain distribution. No threshold on the pre-specified grid recovers the result, and at
**none** of the 101 thresholds does the policy beat random escalation matched to its own rate —
against 71 of 101 in domain — so the failure is in the *transfer of the evidence as a whole*, not in
where the line was drawn. **We stop short of naming the scorer as the cause**: a policy built only
from the four signals that never touch it fails to beat its own rate-matched control out of domain
as well (23.9% against 25.9%), so the scorer is the one component whose collapse we measured, not
the established explanation. The sharpest version of it is an AUROC: for the target that decides whether
escalating pays at all, *strong model right and cheap model wrong*, `p̂` scores 0.091 in domain and
**0.624 out of it** where below 0.5 is the informative direction, so out of domain the policy
systematically escalates the runs least likely to benefit. Dropping the scorer signals does not
repair this — accuracy falls further — but neither does that make them informative out of domain:
held to the same escalation rate, the policy with the scorer and the policy without it are
indistinguishable on the out-of-domain set, and both sit below chance. The same shift also bites
one stage earlier, and that bound is worth stating separately: because
both arms read a scorer-filtered view, the guilty step was outside the view — and the answer
therefore unreachable for *either* model — in about a third of out-of-domain runs, against 3% in
domain. **An escalation policy is a claim about which runs are hard, and it is exactly as portable
as the signal behind that claim** — and when that signal also decides what the models are allowed
to see, a shift in it costs accuracy twice. The practical consequence is narrow enough to act on: validate a
router on the target distribution, and report its *cost* there too, because the escalation rate is
what produces the saving and distribution shift destroys the escalation rate before it touches
accuracy.

**Three findings along the way are worth carrying forward independently of RQ2.** First, a **label
leak**: the literal string `'is_injected': True` sits inside the step text of 9.6% of our train
split and 8.2% of validation, always on the labelled step (§5.2) — ground truth inside the model's
input, which anyone using Who&When Pro should check for before reporting a number. Second, our
**step scorer is beaten by a TF-IDF probe on validation** (§5.1) and, out of domain, by the trivial
always-first-step baseline at recall@1 — 5.5% [2.2, 8.8] against 11.0% [6.6, 16.0] (§5.5). We
report RQ1's scorer results as in-domain claims only, and we would not have known the difference
without the cue-controlled baselines that the published audits of this benchmark family call for.
Third, **trimming is not free**: the 9 Test A prompts that exceeded the cheap provider's cap scored
0 of 9 (§5.6).

**What we would do next, and what we deliberately did not do.** The obvious next study fits the
escalation policy on a calibration set drawn from *both* sources and freezes it again, to test
whether the transfer failure is a property of this calibration set or of the approach. That is new
work with a new pre-specification. We did **not** refit τ after reading the test sets, because doing
so would have converted every pre-specification claim in this paper into a story about what we found
afterwards — and the value of the negative half of this result rests entirely on it having been
impossible to tune away.

---

## 9. Reproducibility statement

**Code.** <https://github.com/Rehman-ayoub333/Agent-Doctor> — Python 3.12, pinned dependencies
(`uv.lock`), CPU only, no GPU. Every result in this paper is produced by a command recorded in the
repository; the RQ1 tables of §5.1 come from `agentdoctor cue-controls` and the headroom table of
§5.3 from `agentdoctor router headroom`, both of which run offline and cost nothing.

**Frozen prompts.** Frozen on 13 December 2026 (DEC-069) and tagged `prompt-freeze-v1`:

- `prompts/diagnoser_v0.md` — sha256
  `71f39b0e3c380817078a4455d1068ff923bf2620b05e10eea380a87ce2f8d17e` (2,571 bytes)
- `prompts/fewshot_wwp_train.json` — sha256
  `1f5dd64f420ec77f0323ae448db7bfa33d3c2a1f7f0b81bb3a9586a6c64c930d` (4,323 bytes)

The freeze covers the generation settings as well as the text: cheap `max_output_tokens` 2000,
strong 1600, `effort: low`, retries 8, one JSON repair, a 120 s backoff ceiling, the 7,500-token
prompt cap and the 0.10 filter width. It is enforced in three independent ways: the arm runner
re-hashes every frozen file **before spending anything**; the test suite repeats the hashes
independently of the manifest, so editing a prompt *and* updating the manifest still fails; and a
new file appearing under `prompts/` is itself a violation. `agentdoctor freeze` verifies it on
demand.

**Data.** Who&When [1] and Who&When Pro [2] are downloaded from their public repositories by
`agentdoctor data download`, with a committed manifest giving every file's size and sha256 and the
dataset commit hashes. Raw data is not committed. Who&When Pro is CC-BY-4.0 per its dataset card;
**Who&When's licence is not recorded anywhere in our repository and we do not state one.**

**Splits.** Grouped by seed task, stratified by benchmark, seed 42. The split files are committed
with a `SHA256SUMS` manifest, and a full rebuild reproduces them byte-identically.

**Seeds.** 42 throughout for data, features, models and bootstrap. Cheap arm seeds 0, 1, 2; strong
arm seed 0.

**Cost ledger.** Every API call is in a SQLite ledger with tokens, list price, billed amount and
status; `agentdoctor budget` prints the total and the per-purpose caps. Spend at the time of
writing: **USD 4.01 of 20**, reconciled against the provider's batch pricing to the cent. Failed
calls stay in the ledger at USD 0 with the provider's own error text, so a refused batch is visible
rather than absent.

**One accounting convention, stated because it inflates our reported cost rather than hiding it.**
The cheap model runs on Groq's free tier, which bills USD 0. We nonetheless record every cheap call
at **list price** and charge it against the USD 20 cap, so the cheap arm's contribution to every
cost figure in this paper is the price the same calls would cost on a paid tier. This makes the
cost ratios in §5.3 and §5.4 conservative in the only direction that matters — the cheap arm looks
*more* expensive than it was, never less — and it keeps one number meaningful instead of two. The
strong model is billed normally and its figures are real money.

**A disclosed deviation from our own test-set rule.** DEC-060 withholds every test-set metric until
the escalation policy is frozen. On 17 December 2026 that rule was broken by accident and we record
it here rather than leave it to be discovered. Regenerating a Milestone-1 cost report for an
unrelated wording change ran a query that selected an arm's stored predictions **with no filter on
split**, under a section heading that reads "prompt-dev accuracy". The heading had been true when
prompt-dev was the only populated split; once the strong arm had run on both test sets, the same
query silently scored them — 250 runs for the cheap arm and 434 for the strong one — and printed
step and agent accuracy for both. The regenerated file was reverted and never committed. **No
number from it appears in any report, commit, tag or version of this paper, and no modelling,
threshold or reporting choice was made with those figures in view**; the operating-point rule
(§3.6), the non-inferiority margin (§4.6) and the statistics protocol (§4.5) were all fixed in the
decision log weeks earlier and are unchanged. The query is now scoped to the split it claims, and
four regression tests pin it by storing a *correct* prediction on each test split and a *wrong* one
on prompt-dev, so a recurrence would raise the reported figure rather than leave it unchanged.
Recorded as DEC-076.

**A second disclosed deviation: the operating-point rule was amended before the freeze (DEC-082,
22 December 2026).** Two of our own frozen documents specified the escalation policy's operating
point differently, and on the real calibration data they selected different points. The system
specification's rule takes the **cheapest** τ whose calibration accuracy is at least 90% *of* the
strong arm's; the project's master specification defines success as **non-inferiority** — the lower
95% bound of Δ against always-strong above −5 points (§4.6) — at **≤ 50%** of always-strong cost.
With the strong arm at 82.0% on the calibration set, the 90%-of-strong floor is **73.8%**, and the
cheap arm alone scores **75.0%**: the cheapest qualifying τ is therefore **0.00**, which escalates
nothing. That point is not an escalation policy at all (it is identical to the always-cheap
baseline), it makes the random-escalation control identical to the policy by construction at a 0%
rate, and its Δ against always-strong is **−7.0 points [−16.0, +2.0]** — a lower bound far below our
own −5-point margin. The same pre-specified τ grid already contained a point that passes: the
post-call cascade at **τ = 0.80**, scoring **87.0%** at **43%** of always-strong cost with Δ
**+5.0 [+0.0, +10.0]**.

We resolved the conflict in favour of the master specification and **pre-specified the amendment
before freezing**: the operating point is the most accurate τ at ≤ 50% of always-strong cost that
also beats the random-escalation control at its own rate, and if no τ qualifies, nothing is frozen.
Three things make this a disclosure rather than a result-driven choice, and a reader should check
all three: (i) **no test label had been read** when the decision was recorded — the amendment is
dated in `docs/decisions.md`'s git history before the `policy-freeze-v1` tag, and every test-set
metric was computed after it; (ii) **nothing was refitted** — the logistic model, its signals and
coefficients, the fit seed, the 5-fold cross-fitting and the τ grid are unchanged, so both
operating points existed on disk in `reports/escalation_thresholds.json` before the rule changed;
and (iii) **both rules and both policies are reported** — §5.4 gives the cost–accuracy curve for
AD-pre and AD-cascade and names what each rule selected, so the result under the superseded rule is
recoverable from the paper itself. We note the obvious objection plainly: a selection rule changed
after seeing calibration numbers is a weaker pre-specification than one never changed at all, and
the reason it was changed is that the original rule's choice failed the project's own definition of
success on data the policy was fitted on.

**A third disclosed deviation: one frozen value was amended — the client-side request rate
(DEC-088, 23 December 2026).** Our freeze pins the pacing limit together with the prompt hash, so
that a reported result always names the conditions it was produced under. It was frozen on 13
December at the cheap provider's free-tier limit of **8,000 tokens per minute**. On 23 December a
measured tier change (DEC-086: 500,000 requests/day and 250,000 tokens/minute, read from the
provider's own rate-limit headers) meant the frozen figure no longer described the account it was
frozen to describe, and at 8,000 the pacer allowed roughly **one call per minute** — about **40
hours** for the remaining cheap-arm calls. We amended that one value to the measured 250,000 and
changed nothing else. The reason this is not the thin end of a wedge is specific to what the value
is: it is a **client-side delay between requests**, so it can change *when* a request is sent and
cannot change the prompt, the schema, the output budget, or any returned token. In particular the
**prompt cap did not move** — it stays at 7,500 metered / 7,224 estimated tokens, pinned
independently in the trimming module — so every prompt sent after the amendment is byte-identical
to the prompts answered before it, and new predictions remain comparable with stored ones. The
amendment is recorded inside the freeze file itself (old value, new value, date, decision ID) and
tagged `prompt-freeze-v1.1`, with the original `prompt-freeze-v1` tag left in place so both states
remain checkable from the repository. The objection stands and we state it: a freeze that can be
amended is weaker than one that cannot. What limits the damage here is that the amended quantity
provably cannot move a result, that no test label had been read when it was amended, and that the
two tags let a reader verify both claims rather than take them on trust.

**Pre-specification.** The statistics protocol (§4.5), the non-inferiority margin (§4.6), the
operating-point rule (§3.6, as amended by DEC-082 above — before any test label was read) and the
decision to withhold all test-set metrics until after the escalation-policy freeze (DEC-060) were
all fixed in `docs/decisions.md` before any test set was touched, and each is dated in that file's
git history.

---

## References

See `docs/paper/references.bib` — 29 references, checked 14 December 2026 and re-swept on 24 December 2026 (`reports/novelty_check_2026-12-24.md`), which added [34]. All 26 arXiv
identifiers were verified against the arXiv export API on 17 December 2026 and every one resolves;
`reports/reference_check.md` records the check and the two titles it corrected.
