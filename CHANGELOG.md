# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims at
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This is a research project under a hard USD 20 budget, so two things appear here that a normal
changelog does not carry: **the decisions that changed the design** (`DEC-nnn`, recorded in
`docs/decisions.md`) and **what each milestone cost**. Negative findings are listed too. Nothing
below describes planned work as done; `docs/PROGRESS.md` is the authoritative status file.

No version has been released or tagged as a release. The only tag is `prompt-freeze-v1`, which
marks a frozen prompt rather than a release.

## [Unreleased]

### Added

- Continuous integration on Windows and Ubuntu: `uv sync --frozen`, `ruff check`, `pytest`. Live
  provider tests are deselected by default, so the build needs no API key and cannot spend money.
- Repository documentation for contributors: `CONTRIBUTING.md`, `SECURITY.md`,
  `CODE_OF_CONDUCT.md`, `CITATION.cff`, issue and pull-request templates, and a
  `.pre-commit-config.yaml` with pinned hook revisions.
- `reports/reference_check.md` — all 26 arXiv IDs in `docs/paper/references.bib` verified against
  the arXiv export API. Every ID resolves; two titles are flagged for the advisor.

### Changed

- **DEC-075 terminology.** Human-facing text now calls the mechanism the *escalation policy*, its
  variants the *pre-call* and *post-call (cascade)* escalation policies, and the `routerfit` split
  the *calibration set (router-fit)*. The package, the CLI, the database values, the frozen config
  keys and the split files keep the short name, because those artefacts are frozen.
- Headroom figures re-read from a regenerated report: cheap arm USD 0.000848 per run (was
  0.000809) and a 7.5x strong/cheap cost ratio (was 7.9x), because more cheap-arm calls have
  landed in the ledger. No accuracy figure moved.

### Fixed

- **A DEC-060 breach in the pilot report.** `accuracy_from_db` had no split filter, so
  regenerating `reports/cost_pilot.md` scored every prediction an arm had ever stored — including
  Test A and Test B — under a heading that reads "Prompt-dev accuracy". Found on 17 December 2026
  while regenerating the report for a wording change. The query is now scoped to the prompt-dev
  split, with four regression tests that store a correct test-split prediction so a missing filter
  cannot pass unnoticed.
- `scripts/run_a1_daily.bat` no longer calls `wmic`, which is deprecated and absent from current
  Windows 11 images; the date comes from PowerShell, and the start time is logged so a scheduled
  run can be verified from the log alone.
- Tests that need the frozen scorer artefacts now skip when `models/` is empty, instead of failing
  on a fresh clone. The artefacts are deliberately not committed.

## [0.1.0] — Milestone 2 in progress, from 2026-12-17

### Added

- **A3 and A4, the filtered-view arms** (DEC-011): step 1, each top-k step with its +/-1
  neighbours, and the last step, with original step numbers kept and omitted spans marked. Both
  run end to end. A1 and A3 produce distinct cache keys over the same runs, so a filtered arm can
  never be served a full-log answer.
- **The Milestone 4 analysis plan, written and tested before the data exists** (`eval/analysis.py`,
  28 tests): a -5 point non-inferiority margin, a 10,000-resample paired bootstrap over runs,
  exact two-sided McNemar, Holm correction over a pre-declared family, and a 1,000-draw random
  escalation control.
- `agentdoctor analysis --dry`, which reports what the analysis still needs without reading a
  label or computing a metric.

### Changed

- Paper draft sections 1-4 tightened; four cross-references that pointed at the wrong subsection
  fixed.

### Known issues

- **The filtered view is not a cost lever on this benchmark.** Measured by dry run: it removes
  12.5% of the prompt on the calibration set, 7.0% on Test B and 21.5% on Test A, against the ~45%
  earlier planning assumed. Who&When Pro's median trace is 6 steps, so the relative width gives
  k = 2 and almost every step of a short trace survives. Any cost result in RQ2 therefore has to
  come from escalation — not calling the strong model at all — and not from sending it less text.
  Recorded as limitation 3b in the paper.

## Milestone 2 — 2026-12-13 to 2026-12-16

### Added

- **Prompt freeze `prompt-freeze-v1`** (DEC-069, 13 December, 26 days before the deadline), with
  the output budgets, pacing, prompt cap and filter width frozen alongside the prompt itself.
  Enforced three ways: a paid run verifies before spending, the test suite repeats the hashes
  independently of the manifest, and a new file under `prompts/` is itself a violation.
- **The strong arm, complete on all three sets** through the Anthropic Message Batches API:
  calibration set 100/100, Test B 120/120, Test A 184/184, USD 2.8737, zero fallbacks.
  Predictions stored only — no metric computed, by rule.
- **The daily free-tier runner** (DEC-070), `python -m agentdoctor.run_a1_daily`: one Groq day at
  a time, resume-safe, stopping on its own arithmetic rather than on a 429.
- **Cue-controlled RQ1 baselines** (DEC-071, `reports/rq1_baselines.md`): position rules, a
  length-only ablation, a text-free ablation, a label-leak detector and a TF-IDF probe, each
  measured with the scorer's own ranking code.
- **The escalation-policy module** built to the frozen design, with both signal sets kept strictly
  apart, 5-fold cross-fitting, and a threshold sweep under both cost models. No threshold frozen.
- **Scorer freeze by hash** (DEC-073): `agentdoctor freeze` checks six files, and
  `agentdoctor scorer score` loads the frozen booster and never trains, enforced by a test that
  reads the module's own source.
- **Two-column leak reporting** (DEC-072): every affected metric is reported on all runs and on
  leak-free runs from one code path, so the two cannot drift.
- `docs/team/UMAIR_TASKS.md` and the error-analysis export, which refuses to write if a test-set
  run reaches its rows.

### Changed

- **DEC-064: the strong model is `claude-sonnet-5-5` on the Message Batches API; Gemini is
  dropped.** The Gemini free tier allowed 20 requests a day and its paid tier required a
  prepayment larger than the whole project budget. The Batches API removes the throughput problem
  outright, at half the token price.
- **DEC-067: the filter width is relative**, `k = max(2, ceil(0.10 n))`. No decision had ever set
  `k = 2`; it was a measurement on a 6-step median that had been mistaken for a rule.
- **DEC-074: the daily reserve is 16,000 tokens, not 8,000**, and is a configured parameter rather
  than a code constant. Groq counted 14,692 more tokens than our ledger did on 16 December against
  a reserve sized at 8,000.
- Groq pacing is token-aware (DEC-066). The old fixed 2-second gap allowed roughly ten times the
  permitted rate; the earlier run stayed legal only because the model's own latency paced it.

### Fixed

- **Two silent data-loss bugs of the same shape — a delete scoped wider than the writer after
  it.** `store_scores` deleted by `scorer_version` and ran once per split, so each split wiped the
  previous one and `step_scores` held only one split. `_store_arm_predictions` deleted every row
  for an (arm, set, seed) and reinserted only the current invocation's, so each daily slice wiped
  the days before it. Both are now scoped to the rows being written, with regression tests.
  Nothing paid for was lost: every answer was in the cache.
- A positional `INSERT INTO runs VALUES (...)` in production code, which broke the moment a column
  was added. Columns are named now.
- Retry classification: provider errors that arrive with no HTTP status were treated as permanent,
  and a strict-schema 400 was abandoned instead of getting its single repair retry. The cheap
  arm's invalid rate went from 25% to 1.0% on a complete set against a 5% ceiling.
- **A correction to DEC-065.** It had inferred that Groq's reported `Requested` figure was the
  prompt plus a fixed allowance, generalising from two observations. The calibration set refuted
  it: the excess is not constant, because `Requested` also counts tokens still inside the rolling
  minute. The 7,500-token cap survives; the claim that the cap alone prevents a 413 does not.

### Known issues

- **A label leak in Who&When Pro.** The literal string `'is_injected': True` appears in the step
  text both the scorer and the language models are shown, on 9.6% of train and 8.2% of validation
  runs, always on the labelled step. Found by printing the TF-IDF probe's strongest coefficients.
  Both test sets and the calibration set are clean, by construction rather than by luck. The
  marker is deliberately not stripped; every affected metric is reported twice instead.
- **A TF-IDF bag of words beats the frozen step scorer on validation**, 90.5 against 84.6 at
  recall@1 with non-overlapping intervals. The scorer's recall is therefore not evidence that the
  scorer understands the failure.
- **A second, weaker leak of the same family**, not covered by the leak flag: the trace generator
  writes a "Repetitive loop: repeating ..." annotation into the observation text. It affects 5 of
  839 decisive leak-free validation steps, so it cannot be carrying the gap; scheduled for
  Milestone 4 rather than changed now.

## Milestone 1 — 2026-12-11

### Added

- Data foundation: both datasets parsed into SQLite, with 23 runs excluded for GAIA overlap with
  the test benchmark, splits grouped by seed task and stratified by benchmark, and
  `data/raw/MANIFEST.json` recording every source file's size, SHA-256 and Hugging Face commit.
- Split sums committed and reproduced byte-identically from seed 42.
- The LLM client: one entry point for every model call, which checks the budget, caches the
  response, and writes a ledger row whether the call succeeds or fails.
- The cost ledger and the USD 20 cap, enforced in code with per-experiment allowances.
- The no-LLM baselines (B0, B0r, B1) and the first step-scorer results.
- `reports/week1_checks.md` and `reports/cost_pilot.md`, both regenerated from the database rather
  than from a transcript.

[Unreleased]: https://github.com/Rehman-ayoub333/Agent-Detector/compare/prompt-freeze-v1...HEAD
[0.1.0]: https://github.com/Rehman-ayoub333/Agent-Detector/releases/tag/prompt-freeze-v1
