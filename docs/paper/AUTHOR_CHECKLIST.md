# Author reading pack — `submission.md`

**What this is.** One row per section of `docs/paper/submission.md`: the claim that section makes in
one plain sentence, the numbers to verify and where each comes from, and two questions a reviewer
would ask. **The answers are deliberately not written.** They are Rehman's to fill in, because the
point of the exercise is that the author can defend each claim without the drafter's notes beside
it.

**How to use it.** Work top to bottom. For each section: read the claim sentence, decide whether it
is what you want the paper to say, then open the named source file and check each number yourself —
`reports/` is the authority, not the paper. Write your answers to the two questions underneath. If
you cannot answer one, that is the finding, and it is better found here than in review.

**Two automated checks already run, and they do not replace this.**
`scripts/check_paper_claims.py` confirms every number appears in the report it is supposed to come
from (63 of 63). `scripts/check_paper_consistency.py` confirms sections agree with each other and
that retracted phrasings have not reappeared. **Neither checks whether a claim is a fair reading of
its number** — that is what this file is for.

**Status key:** fill in `[ ]` → `[x]` when you have checked a row and answered both questions.

---

## Abstract

**Claim in one sentence.** A cost-aware escalation policy is only as portable as the signals it
escalates on — the same frozen policy wins in one distribution and fails in another, and both are
reported equally.

| Check | Number | Source |
|---|---|---|
| [ ] | 90.0% in-domain accuracy | `reports/m4_results.md` |
| [ ] | 79.2% always-strong, in domain | `reports/m4_results.md` |
| [ ] | 38% of always-strong cost | `reports/m4_results.md` |
| [ ] | 90% escalation, 103% cost, 2.2 points below, out of domain | `reports/m4_results.md` |
| [ ] | 0 of 101 and 71 of 101 thresholds beating a rate-matched control | `reports/m4_exploratory.md` §(g) |
| [ ] | 96% → 35% recall@3 | `reports/m4_results.md` |
| [ ] | word count ≤ 220 (currently **216**) | count it again after any edit |
| [ ] | the abstract now **leads** with the transfer finding | read it against the title-page banner |

**Reviewer questions**

1. The abstract says the cause is "the escalation signals as a group". What, in one sentence, is
   the evidence that it is the group rather than the scorer — and where is it in the paper?
2. "We report both equally" is a claim about presentation. Point to the specific place where the
   failing result is given the same prominence as the winning one, and say whether you think a
   skimming reviewer would agree.

---

## 1. The problem · 1.1 What we did and what happened · 1.2 Closest prior work · 1.3 Contributions

**Claim in one sentence.** Cost-aware gating for failure attribution **has** been studied (§1.2);
what this adds is both models priced and both planted and natural errors, and the honest result is
split.

| Check | Number | Source |
|---|---|---|
| [ ] | 50–55% best published exact-step accuracy | Appendix F / the literature review |
| [ ] | 95–100% TF-IDF recovery of the injected step in some frameworks | published audit, quoted not re-run |
| [ ] | 65.7% injected vs 20.0% natural classifier accuracy | published audit, quoted not re-run |
| [ ] | the no-scorer figure in §1.1: 23.9% against 25.9% | `reports/m4_exploratory.md` §(g) |
| [ ] | "five of the nine signals depend on the scorer" | `reports/escalation_thresholds.json` |

**Reviewer questions**

1. §1.2 withdraws three novelty claims and §1.3 drops the learned policy as a contribution. **Is
   what remains enough to carry a paper** — and if a reviewer says "this is a negative replication
   of arXiv:2612.08485 with prices attached", what is your answer?
2. The "pre-specified, not pre-registered" box asks a reader to trust a commit history. What
   exactly can a reader verify from the repository, and what must they take on trust?

---

## 2. Method (2.1–2.7)

**Claim in one sentence.** A free step scorer feeds a filtered view and a logistic escalation rule,
all of it frozen on a calibration set before any test label was read.

| Check | Number | Source |
|---|---|---|
| [ ] | 184 runs / 4,092 steps; 6,257 runs / 44,212 steps; 0 parse failures | `reports/week1_checks.md` |
| [ ] | 2,073 multi-agent (33.1%) | `reports/week1_checks.md` |
| [ ] | 23 runs excluded for question overlap (0 exact, 12 ≥ 0.95, 11 in review band) | `reports/week1_checks.md` §6 |
| [ ] | 31 of 142 questions / 56 of 184 runs are AssistantBench dev | `reports/fresh_dataset_check.md` §1.6 |
| [ ] | 44 features; 31 leaves, lr 0.05, min child 30, iteration 178; 24 s CPU | `reports/scorer_v1.md` |
| [ ] | filter width `k = max(2, ceil(0.10 n))` | `configs/frozen.yaml` |
| [ ] | 7,500-token cap; 9 of 184 trimmed | `reports/m4_results.md` |
| [ ] | threshold 0.80, cascade, 100-run calibration set, 5-fold cross-fitting | `reports/escalation_thresholds.json` |
| [ ] | abstention rate 1.0% against a 5% ceiling | `results/arm_runs.md` |

**Reviewer questions**

1. §2.6 says the operating-point rule was amended before the freeze and sends the reader to
   Appendix A.1. Is the amendment defensible in your own words, without reading A.1?
2. The filtered view is frozen into every result but §6 limitation 5 says it is not a cost lever on
   these benchmarks. Why keep it in the method rather than reporting the full-log arms as the
   headline?

---

## 3. Experimental setup

**Claim in one sentence.** The metric, the intervals, the statistical test and the success bar were
fixed in code before the test results existed.

| Check | Number | Source |
|---|---|---|
| [ ] | 10,000 bootstrap resamples, seed 42, resampling runs | `src/agentdoctor/eval/metrics.py` |
| [ ] | −5 point non-inferiority margin at ≤ 50% cost | `docs/08_spec_freeze.md` §1 |
| [ ] | "only differences of roughly 6–11 points are detectable" at n = 184 | `docs/04_system_spec.md` |
| [ ] | McNemar exact, Holm correction over a family declared in advance | `src/agentdoctor/eval/analysis.py` |

**Reviewer questions**

1. Was the comparison family really declared in advance, and where can a reader see the date?
2. At n = 120 and n = 184, is a −5 point margin meaningful, or is the study underpowered for the
   test it pre-specified? What would you have needed instead?

---

## 4. Results (4.1–4.5)

**Claim in one sentence.** In domain the policy beats always-strong at 38% of its cost; out of
domain it costs more than always-strong and does not beat chance at its own rate.

| Check | Number | Source |
|---|---|---|
| [ ] | every cell of the §4.3 table, both columns | `reports/m4_results.md` |
| [ ] | McNemar p 0.0010 (Holm 0.0029) in domain; 0.2188 (0.4375) out | `reports/m4_results.md` |
| [ ] | oracle 91.7% at 24%; 41.8% at 77% | `reports/m4_results.md` |
| [ ] | scorer recall@1 84.6 / TF-IDF 90.5 (leak-free 86.4 / 90.1) | `reports/rq1_baselines.md` |
| [ ] | scorer recall@1 5.5% vs always-first 11.0%, out of domain | `reports/m4_results.md` |
| [ ] | leak: 9.6% train, 8.2% val, 10.8% pool, 0 on every clean split | `reports/rq1_baselines.md` §3 |
| [ ] | scorer **+1.8** when flagged runs removed; probe **−0.4** | `reports/rq1_baselines.md` §2 |
| [ ] | 9 trimmed scored 0.0%; 175 untrimmed scored 35.4% | `reports/m4_results.md` |

**Reviewer questions**

1. The in-domain policy beats always-strong outright rather than merely matching it. Is that a real
   effect or a 120-run artefact — and what in the paper lets a reviewer tell?
2. §4.2 says the leak touches training and validation only. The models were still *fitted* on
   marked data. Why is that not enough to discount the in-domain scorer numbers entirely?

---

## 5. Why it failed out of domain (5.1–5.6)

**Claim in one sentence.** Post-hoc, the whole escalation signal set failed to transfer — not just
the scorer, whose collapse is the one piece we measured.

| Check | Number | Source |
|---|---|---|
| [ ] | best threshold out of domain 35.9% (= always-strong) | `reports/m4_exploratory.md` §(d) |
| [ ] | median confidence 0.925 vs 0.389 | `reports/m4_exploratory.md` §(d) |
| [ ] | label position: 69.7% last third vs 45.3% first third | `reports/m4_exploratory.md` §(a) |
| [ ] | every cell of the §5.3 rate-matched table, and p = 0.859 / 0.942 | `reports/m4_exploratory.md` §(g) |
| [ ] | +8.7 of the 9.8 points bought by the rate alone | `reports/m4_exploratory.md` §(g) |
| [ ] | equal-rate: 23.9% vs 23.9%, +0.0 [−2.2, +2.2] | `reports/m4_exploratory.md` §(g) |
| [ ] | AUROC 0.973 / 0.600 and 0.091 / 0.624 | `reports/m4_exploratory.md` §(g) |
| [ ] | cost oracle 33.7% at 10.3% escalation; 107 of 184 both wrong | `reports/m4_exploratory.md` §(c) |
| [ ] | visibility 96.9 / 96.0 / 96.7 / 65.7 | `reports/m4_exploratory.md` §(e) |
| [ ] | full log 38.0% vs filtered 35.9%, paired −2.2 [−7.6, +3.3] | `reports/m4_exploratory.md` §(f) |
| [ ] | scorer v2 30.7% / 63.8%; chance 9.5%; length-only 20.8% / 48.8% | `reports/scorer_v2_exploratory.md` |

**Reviewer questions**

1. Everything here is post-hoc. What stops a reviewer reading §5 as a search for the most flattering
   explanation of a null result — and is that protection visible in the paper or only in the repo?
2. §5.4 says the confidence is *inverted* on the escalation-relevant target (0.624 where below 0.5
   is useful). Can you explain, without the table, why a signal can rank "cheap correct" above
   chance and still route worse than chance?

---

## 6. Limitations (1–10)

**Claim in one sentence.** The headline does not transfer, the diagnosis is partial, and nine other
things constrain what the paper can claim.

| Check | Number | Source |
|---|---|---|
| [ ] | 135 of 220 traces reuse a question verbatim | `reports/traceelephant_check.md` |
| [ ] | 462 fresh trajectories; 31 of 33 dev questions overlapping; 18% final-result labels | `reports/fresh_dataset_check.md` |
| [ ] | length-only 62.8%, position-only 36.3% | `reports/rq1_baselines.md` |
| [ ] | free tier 200,000 tokens/day ≈ 40–45 calls; paid tier 250,000 TPM | `configs/models.yaml`, `scripts/groq_tier_probe.py` |
| [ ] | 2,292 calls finished in one afternoon | `results/arm_runs.md` |
| [ ] | 16.2% three-expert agreement on the failing step | published benchmark, quoted not re-run |
| [ ] | second cheap model: +6.0 / +7.1 / +8.3 points, 34.2% at 112.0%, p = 0.900 | `reports/second_cheap_model.md` |

**Reviewer questions**

1. Limitation 1 now says we cannot say *which part* of the signal set is responsible. Does that
   weaken contribution 2 — and if not, what exactly does contribution 2 still claim?
2. Limitation 9 says we cannot separate "fitted on too little data" from "the signal does not
   transfer". Is there anything in the existing data that could separate them, at zero extra cost?

---

## 5.7 The rate-only rule and the one-signal equivalence *(added 24 Dec; was §5.8 until the sixth session moved §5.6 and §5.7 to the appendix)*

**Claim in one sentence.** A rule watching only the escalation rate would have stopped the
out-of-domain run after ten runs — and the learned nine-signal policy makes the same decisions as a
one-signal rule.

| Check | Number | Source |
|---|---|---|
| [ ] | break-even 87.0% and half-cost 37.0% escalation rates | derived from the two arms' list prices |
| [ ] | stops 100.0% of 10,000 orders out of domain, at n = 10 median | `reports/m4_exploratory.md` §(h) |
| [ ] | 0.2% false-alarm rate in domain | `reports/m4_exploratory.md` §(h) |
| [ ] | same decisions on 120/120 in domain, 180/184 out | `reports/m4_exploratory.md` §(h.5) |

**Reviewer questions**

1. If one binary feature reproduces the in-domain win, what is the nine-signal model for — and is
   the honest answer "nothing we can demonstrate"?
2. §5.7 says the rate rule is "not a new idea". Does citing it as standard practice weaken or
   strengthen the paper, and would you keep it in at all?

---

## 7. Conclusion

**Claim in one sentence.** A cost-aware router is as portable as the signals it escalates on, so
validate it — and price it — on the target distribution.

| Check | Number | Source |
|---|---|---|
| [ ] | every number restated here matches §4.3 and §5 | `reports/m4_results.md`, `reports/m4_exploratory.md` |
| [ ] | the post-hoc label is present on the diagnosis paragraph | read it |
| [ ] | the three carry-forward findings match §4.1, §4.2 and §4.5 | as above |

**Reviewer questions**

1. The conclusion's practical advice is one sentence. Is it actionable for someone who is not
   building a router for failure attribution specifically?
2. Would you still write this paper if the in-domain result had also failed? If yes, what is the
   contribution; if no, what does that say about contribution 2?

---

## Appendix A — protocol deviations

**Claim in one sentence.** Three things departed from the pre-specified plan and all three are
disclosed with the objection against them stated.

| Check | Item | Source |
|---|---|---|
| [ ] | A.1 selection-rule amendment: τ = 0.00, 73.8% floor, 75.0% cheap arm, −7.0 [−16.0, +2.0] | `reports/escalation_calibration.md` §4.1 |
| [ ] | A.2 accidental test-set read: 250 and 434 runs, reverted, never committed | `docs/decisions.md` DEC-076 |
| [ ] | A.3 rate-limiter amendment: 8,000 → 250,000 TPM, prompt cap unmoved | `configs/frozen.yaml` |
| [ ] | A.5 lists five corrections to our own earlier claims | read it against this session's log |

**Reviewer questions**

1. A.1 concedes that a rule changed after seeing calibration numbers is a weaker pre-specification.
   Why should a reviewer accept the amended rule rather than treat the whole study as exploratory?
2. A.2 says no choice was made with the leaked figures in view. What is the strongest piece of
   evidence for that, and can a reader check it without taking your word for it?

---

## Corrections applied on 25 December 2026 — read these before reading §6 or Appendix K

- [ ] **Scorer v3 was never "trained on a corpus of natural failures".** Its selected mix trains on
      **482 injected runs against 215 natural ones**. Every sentence that described it the other
      way is corrected, and the conclusion an earlier draft drew from it — that the **corpus**
      rather than the fault's origin is what the transfer failure turns on — is **withdrawn in
      Appendix A.5**, not softened. The safe wording, used throughout now: *training on an outside
      corpus that included natural failures did not transfer; this does not separate fault origin
      from corpus.* `check_paper_consistency.py` fails if either phrasing returns.
- [ ] **Appendix K.1's gate accuracy is not a held-out number.** Scorer v2 is cross-validated
      **inside each evaluation set separately**, so the in-domain column used in-domain step
      labels. K.1 now says so above the table, and says that it **must not be compared with the
      pre-specified policy's 90.0%** — which read no label from that set and is the higher figure
      anyway. Confirm you are comfortable publishing an exploratory number with that caveat
      attached rather than dropping the subsection.
- [ ] **The always-last baseline is cited with its context.** The study reporting it at 67–96%
      links that range, in its own abstract, to **how the labels were written**, so it is a claim
      about label construction as much as about benchmark difficulty. On our sets the same rule
      reaches 36.3 in domain and 3.9 out of it.
- [ ] **The closest matched-pair work is cited** — *Same Question, Different Fault* [35], 339
      matched pairs from the in-domain benchmark — **with the fact that both members of each of its
      pairs are injected**, so it varies fault *position* and not fault *origin*.

## Before you submit

- [ ] Replace `[AUTHOR TO CONFIRM]` in the AI-use note with your confirmed wording. **Do not soften
      it** — it is on the first page deliberately.
- [ ] Re-run `scripts/check_paper_claims.py` and `scripts/check_paper_consistency.py`; both must
      exit zero.
- [ ] Re-count the abstract. It is at exactly 220 words, so **any** addition breaks the cap.
- [ ] Confirm the anonymity line: no author, institution, supervisor or repository link anywhere in
      the main text or the appendix.
- [x] **Both levers have now been pulled, and the main text is at 6,836 words of a 7,000 budget**
      — enforced, not remembered: `check_paper_consistency.py` now **fails the build** if it goes
      over, and prints the count on every run. The filter-visibility and scorer-v2 results are
      **Appendix I and J** behind a two-sentence §5.6 summary that keeps both load-bearing caveats
      in the main text; §2's method detail is **Appendix B.3 and B.4**; §1.2's full account of the
      closest prior work is **Appendix G.1**; §5.7's two label-free findings are **Appendix K.4**;
      §6's supporting figures are **Appendix M**, and the dataset survey behind limitation 1 is
      **Appendix L**. ⚠️ **Nothing was dropped to get there.** Every limitation still appears in
      §6 and every negative result still appears in §4 or §5 — what moved is elaboration, and
      Appendix M states in its own first line that it adds no caveat §6 does not state. **Read §6
      end to end and confirm that each of the thirteen entries still reads as a limitation rather
      than as a pointer**; that is the one judgement this compression could have got wrong.
- [ ] Confirm the title-page banner reads as you want it: it now leads with the transfer finding
      while naming the in-domain win in the same sentence.
