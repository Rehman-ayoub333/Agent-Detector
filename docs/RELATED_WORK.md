# AgentDoctor — related work and the novelty correction

The front page states in two sentences what this project does and does not claim against the
published literature. This file is the long version, including the correction that produced it. The
full sweep of what was searched, where and when is `reports/novelty_check_2026-12-24.md`.

Back to the front page: [README.md](../README.md).

---

## The novelty correction, 24 December 2026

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

## How the correction is enforced rather than remembered

`scripts/check_paper_consistency.py` carries the withdrawn phrasings as patterns and fails on any
of them reappearing in the paper, the README, `docs/RESULTS.md` or this file — including the hedged
forms, because a "to our knowledge" in front of a claim known to be false is not a hedge. A
paragraph may quote a withdrawn phrasing in order to disown it, and must say so in the same
paragraph; the allowance is a literal marker, so an accidental reintroduction still fails.

## What is still checked, and when

A novelty re-check against new publications is scheduled for **1 February 2027** (see the roadmap on
the front page). Its output is a dated file in `reports/`, like
`reports/novelty_check_2026-12-24.md`, rather than an edit to this one.

## Related benchmark checks

Three candidate fresh-failure datasets were checked on metadata only, with no model scored and $0
spent, before the third dataset was chosen: `reports/fresh_dataset_check.md`,
`reports/traceelephant_check.md` and `reports/trajerrbench_check.md`. What each one overlaps with,
and why two of the three were unusable, is recorded there and summarised in
[`docs/RESULTS.md`](RESULTS.md).
