# AgentDoctor — status history

The front page carries a milestone table and nothing else. This file is where the per-milestone
notes that used to sit under it are kept: what a partial percentage means, what was measured, what
was corrected and what was dropped. `docs/PROGRESS.md` remains the authoritative status file and
carries the session log; this is the README's own history, moved out of the front page on
26 December 2026 and otherwise unchanged.

Back to the front page: [README.md](../README.md).

---

## Status notes as of 25 December 2026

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

