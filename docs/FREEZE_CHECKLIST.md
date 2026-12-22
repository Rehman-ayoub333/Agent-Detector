# The escalation-policy freeze — what must be true first

**Decision:** DEC-080 (19 Dec 2026). **Deadline:** 7 Feb 2027, set by DEC-045 (which replaced the
31 Jan of DEC-024 and ADR-5). **Tag:** `policy-freeze-v1`.

DEC-080 moved this freeze from a fixed date to *as soon as its inputs exist*, and kept 7 Feb as the
latest allowed date. Moving a freeze earlier is only honest if the protocol moves intact, so the
preconditions below are **executable**, not remembered:

```
agentdoctor policy check     # the list below, with a verdict per line; exits 1 while anything is left
```

It calls nothing and spends nothing, so run it as often as you like.

## The preconditions

| # | Must be true | Checked by | Where it comes from |
|---|---|---|---|
| 1 | **A3 seed 0 is 100/100 on the calibration set** — the cheap, filtered arm the policy routes *from* | `policy check` (counts `predictions`) | DEC-080's trigger; DEC-079 put A3 first so this arrives early |
| 2 | **A4 seed 0 is 100/100 on the calibration set** — the strong arm the policy routes *to* | `policy check` | done 18 Dec, 1.0% abstentions |
| 3 | **A1 seed 0 is 100/100 on the calibration set** — the all-at-once reference the headroom table prices against | `policy check` | done |
| 3a | **A3's abstention rate is within DEC-034's 5% ceiling**, judged on the complete set — an abstention *is* a stored prediction, so A3 can be 100/100 and still be unusable | `policy check` | DEC-034; DEC-079 names this as the trigger that would make moving A3 to the front pointless |
| 4 | **The frozen calibration procedure has run**: `reports/escalation_calibration.md` exists — calibration set only, **no test labels**, random-escalation control, pre-registered thresholds | `policy check` | DEC-080, DEC-060 |
| 5 | **The thresholds are written**: `reports/escalation_thresholds.json` exists and matches the contract — `fitted_on: routerfit`, `seed: 0`, a τ in [0, 1], and a non-empty `control` | `policy check` (validates every key) | DEC-080 |
| 6 | **The prompt freeze still verifies** — all six hashed files match | `policy check` → `freeze.verify()` | DEC-069 |
| 7 | **`configs/frozen.yaml` has no `policy:` block yet** — this freeze is what writes it, and a second one would overwrite a published operating point | `policy check` | DEC-080 |
| 8 | **The working tree is committed** — the tag has to name exactly what the suite ran against | `policy check` (`git status --porcelain`) | — |
| 8a | **No `policy-freeze-v1` tag exists yet** — a repository that already carries it has already frozen a policy | `policy check` (`git tag --list`) | DEC-080 |
| 9 | **The full suite is green at that commit** — `uv run pytest -q` and CI | *not auto-checked* | — |
| 10 | **Rehman has seen the proposed thresholds and the curve** — DEC-080 delegated the *date*, never the operating point | *not auto-checked* | DEC-080 |

Items 9 and 10 are printed in the same list, marked `[not auto-checked]`. A Python function cannot
honestly assert either one, and a checklist that pretends otherwise is worse than one that says so.

**After the freeze, items 7 and 8a are *supposed* to fail** — there is a `policy:` block now, and a
tag. `policy check` detects both together, prints **`ALREADY FROZEN`** with the pinned τ, and exits
0; it says "NOT READY" only when something that should hold does not. To verify a freeze rather
than ask whether one may happen, run **`agentdoctor freeze`**, which re-hashes all eight frozen
files including both calibration artefacts.

## What produces items 4 and 5

```
agentdoctor router fit        # the frozen calibration procedure; free, freezes nothing
```

Built 20 Dec 2026. It fits both policies of 04 §3.4 on the **calibration set only** — the pre-call
router (scorer and shape signals, deciding before the cheap call) and the post-call cascade (those
plus what the cheap answer looked like) — with 5-fold cross-fitted p̂, sweeps τ from 0 to 1 in steps
of 0.01 offline, prices each point from the ledger **by arm** (DEC-078, list price per DEC-014),
and matches each policy against a random control escalating the same share of runs over 1,000
draws. Then it writes the two artefacts and stops. It **refuses** — writing nothing — on any set
other than `routerfit`, on a calibration split containing a test `run_id`, on either arm short of
100/100, and on an A3 abstention rate above DEC-034's 5% ceiling.

**Which τ it pins: DEC-082 (22 Dec 2026), after the two frozen documents were found to disagree on
real data.** 04 §3.5's rule takes the **cheapest** τ scoring ≥ 90% *of* the strong arm's accuracy;
08 §'s success criterion asks for non-inferiority (Δ's lower bound above −5 points) at ≤ 50% of
always-strong cost. On the 21 Dec calibration those selected different points, and §3.5's choice —
τ = 0.00, escalating nothing — failed 08 §'s bar. DEC-082 resolved the conflict in favour of **08 §,
the master specification**: the operating point is now the **most accurate τ costing ≤ 50% of
always-strong that also beats the random-escalation control at its own rate**, and if none
qualifies, nothing is frozen. `select_pinned_policy` applies it; `select_policy` still computes
04 §3.5's choice, which both artefacts report beside it under `rules`. Nothing was refitted — only
the selection step that reads the already-computed sweep changed. 04 §3.7's requirement to report
both AD-pre and AD-cascade is unchanged.

## Then the freeze is one command

```
agentdoctor policy freeze
```

It refuses — writing nothing, tagging nothing — unless every mechanical precondition above holds.
When they do, it:

1. appends a `policy:` block to `configs/frozen.yaml` with τ, `cascade`, the accuracy target and
   whether it was met, the arms, the seed, the prompt hash, and the **sha256 of both**
   `reports/escalation_calibration.md` and `reports/escalation_thresholds.json`;
2. **commits that write** (`chore(freeze): …`, the config file and nothing else);
3. tags **`policy-freeze-v1`** on *that* commit, with τ and the set in the tag message, and then
   verifies that the tag resolves to it.

One command on purpose: the thresholds reaching the config and the tag naming the commit that
produced them are the same event, and a two-step version is a version where only one step happens.

⚠️ **Step 2 was missing until 22 Dec 2026** (fixed with a test that uses a real throwaway
repository). The command tagged *before* committing the write, so `policy-freeze-v1` named the
parent commit — the one state of the repository in which the frozen τ does not exist. Anyone
checking out the tag would have got a `configs/frozen.yaml` with no `policy:` block at all.

The block is **appended as text**, never round-tripped through a YAML dumper — the hand-written
explanations in `configs/frozen.yaml` are most of what that file is for.

## After it

* `--no-tag` writes the block and touches git not at all — neither commit nor tag — for a dry run
  on a branch. The real freeze commits and tags.
* Push **both**, the commit and the tag: `git push origin main && git push origin policy-freeze-v1`.
  A tag pushed without its commit names nothing a reader can fetch.
* The hashes in the `policy:` block mean τ stays re-derivable from bytes a reader can check, which
  is the claim DEC-060 actually needs to be able to make.
* **Only then** do test metrics get computed, for the first time (DEC-060).
