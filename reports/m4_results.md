# M4 - test-set results

Generated 2026-12-23 13:35:42 UTC. **The test sets were opened under DEC-084**, and every number below was computed after that decision was committed.

## How to read this, and what could not be changed after seeing it

* **The escalation policy was applied, never refitted.** tau = **0.8**, cascade = **True**, fitted on **routerfit** with fit seed 42; the signal list, the coefficients and the intercept were read from `configs/frozen.yaml` and `reports/escalation_thresholds.json`, and the loader refuses if those two files disagree. Rule: *escalate to the strong arm iff p_hat < tau*.
* **The statistics are the pre-registered ones** in `src/agentdoctor/eval/analysis.py`, written and unit-tested on synthetic data on 17 Dec 2026, before any test label existed. Non-inferiority is the lower bound of a paired bootstrap CI clearing **-5 points** (08 section's success criterion).
* **Seed 0 is the headline**, because tau was selected on router-fit seed 0. DEC-033's other two seeds are reported below as a stability check (DEC-081) and are never pooled into the headline.
* **Both policies are reported** (04 section 3.7). AD-pre appears at the tau that 04 section 3.5's superseded rule selected - **0.00** - which escalates nothing and is therefore identical to always-cheap by construction. That is the conflict DEC-082 resolved, now visible on test data.
* **Costs are list price, grouped by arm and by seed** (DEC-014, DEC-078).

## testA (seed 0, n = 184)

Cheap arm (A3) $0.000892/run; strong arm (A4) $0.006637/run; ratio 7.4x.

### Routers and references

| system | step accuracy | $/run | escalation |
|---|---|---|---:|
| B2a always-cheap (A3) | 23.4 [17.4, 29.9] | $0.000892 | 0% |
| B2b always-strong (A4) | 35.9 [28.8, 42.9] | $0.006637 | 100% |
| oracle | 41.8 [34.8, 49.5] | $0.005978 | 77% |
| random@90% (AD-cascade (frozen, tau=0.80)) | 34.6 [32.6, 37.0] | $0.006844 | 90% |
| random@0% (AD-pre (04 s3.5's superseded rule, tau=0.00)) | 23.4 [23.4, 23.4] | $0.000892 | 0% |
| AD-cascade (frozen, tau=0.80) | 33.7 [27.2, 40.8] | $0.006844 | 90% |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | 23.4 [17.4, 29.9] | $0.000892 | 0% |

### Non-inferiority against always-strong (the headline)

| variant | cost as % of strong | delta step acc (points) [95% CI] | McNemar p | non-inferior? | criterion |
|---|---:|---|---:|---|---|
| AD-cascade (frozen, tau=0.80) | 103.1% | -2.2 [-4.9, +0.0] | 0.2188 | yes | FAIL (non-inferior) |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | 13.4% | -12.5 [-19.6, -5.4] | 0.0008 | no | FAIL |

### The random-escalation control (DEC-080's precondition)

* **AD-cascade (frozen, tau=0.80)**: 33.7 [27.2, 40.8] against a matched random control at 90% scoring 34.6 [32.6, 37.0] - **does NOT beat it**.
* **AD-pre (04 s3.5's superseded rule, tau=0.00)**: 23.4 [17.4, 29.9] against a matched random control at 0% scoring 23.4 [23.4, 23.4] - **does NOT beat it**.

### Cost-accuracy curve (F1)

| system | step accuracy | $/run [95% CI] | escalation |
|---|---|---|---:|
| B2a always-cheap (A3) | 23.4 [17.4, 29.9] | $0.000892 [0.000892, 0.000892] | 0% |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | 23.4 [17.4, 29.9] | $0.000892 [0.000892, 0.000892] | 0% |
| oracle | 41.8 [34.8, 49.5] | $0.005978 [0.005545, 0.006375] | 77% |
| B2b always-strong (A4) | 35.9 [28.8, 42.9] | $0.006637 [0.006637, 0.006637] | 100% |
| AD-cascade (frozen, tau=0.80) | 33.7 [27.2, 40.8] | $0.006844 [0.006555, 0.007132] | 90% |

Pareto front: B2a always-cheap (A3), AD-pre (04 s3.5's superseded rule, tau=0.00), oracle

## testB (seed 0, n = 120)

Cheap arm (A3) $0.000762/run; strong arm (A4) $0.005818/run; ratio 7.6x.

### Routers and references

| system | step accuracy | $/run | escalation |
|---|---|---|---:|
| B2a always-cheap (A3) | 75.8 [68.3, 83.3] | $0.000762 | 0% |
| B2b always-strong (A4) | 79.2 [71.7, 85.8] | $0.005818 | 100% |
| oracle | 91.7 [86.7, 95.8] | $0.002168 | 24% |
| random@25% (AD-cascade (frozen, tau=0.80)) | 76.7 [72.5, 80.8] | $0.002216 | 25% |
| random@0% (AD-pre (04 s3.5's superseded rule, tau=0.00)) | 75.8 [75.8, 75.8] | $0.000762 | 0% |
| AD-cascade (frozen, tau=0.80) | 90.0 [84.2, 95.0] | $0.002216 | 25% |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | 75.8 [68.3, 83.3] | $0.000762 | 0% |

### Non-inferiority against always-strong (the headline)

| variant | cost as % of strong | delta step acc (points) [95% CI] | McNemar p | non-inferior? | criterion |
|---|---:|---|---:|---|---|
| AD-cascade (frozen, tau=0.80) | 38.1% | +10.8 [+5.0, +16.7] | 0.0010 | yes | PASS |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | 13.1% | -3.3 [-12.5, +5.8] | 0.6076 | no | FAIL |

### The random-escalation control (DEC-080's precondition)

* **AD-cascade (frozen, tau=0.80)**: 90.0 [84.2, 95.0] against a matched random control at 25% scoring 76.7 [72.5, 80.8] - **beats it**.
* **AD-pre (04 s3.5's superseded rule, tau=0.00)**: 75.8 [68.3, 83.3] against a matched random control at 0% scoring 75.8 [75.8, 75.8] - **does NOT beat it**.

### Cost-accuracy curve (F1)

| system | step accuracy | $/run [95% CI] | escalation |
|---|---|---|---:|
| B2a always-cheap (A3) | 75.8 [68.3, 83.3] | $0.000762 [0.000762, 0.000762] | 0% |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | 75.8 [68.3, 83.3] | $0.000762 [0.000762, 0.000762] | 0% |
| oracle | 91.7 [86.7, 95.8] | $0.002168 [0.001731, 0.002604] | 24% |
| AD-cascade (frozen, tau=0.80) | 90.0 [84.2, 95.0] | $0.002216 [0.001780, 0.002701] | 25% |
| B2b always-strong (A4) | 79.2 [71.7, 85.8] | $0.005818 [0.005818, 0.005818] | 100% |

Pareto front: B2a always-cheap (A3), AD-pre (04 s3.5's superseded rule, tau=0.00), oracle

## Seed stability (DEC-081's check, never pooled into the headline)

| set | seed | AD-cascade accuracy | escalation | $/run | delta vs strong [95% CI] |
|---|---:|---|---:|---|---|
| testA | 0 | 33.7 [27.2, 40.8] | 90% | $0.006844 | -2.2 [-4.9, +0.0] |
| testA | 1 | 32.1 [25.5, 39.1] | 88% | $0.006700 | -3.8 [-7.1, -1.1] |
| testA | 2 | 33.2 [26.6, 40.2] | 88% | $0.006727 | -2.7 [-5.4, +0.0] |
| testB | 0 | 90.0 [84.2, 95.0] | 25% | $0.002216 | +10.8 [+5.0, +16.7] |
| testB | 1 | 90.8 [85.8, 95.8] | 25% | $0.002204 | +11.7 [+5.8, +18.3] |
| testB | 2 | 90.0 [84.2, 95.0] | 25% | $0.002200 | +10.8 [+5.8, +16.7] |

## The pre-declared comparison family (03 section 8.1, Holm-adjusted)

| variant | baseline | discordant | McNemar p | Holm-adjusted p |
|---|---|---:|---:|---:|
| AD-cascade (frozen, tau=0.80) on testA | B2b always-strong on testA | 6 | 0.2188 | 0.4375 |
| AD-cascade (frozen, tau=0.80) on testA | B2a always-cheap on testA | 39 | 0.0034 | 0.0101 |
| AD-pre (04 s3.5's superseded rule, tau=0.00) on testA | B2b always-strong on testA | 45 | 0.0008 | 0.0033 |
| AD-pre (04 s3.5's superseded rule, tau=0.00) on testA | B2a always-cheap on testA | 0 | 1.0000 | 1.0000 |
| AD-cascade (frozen, tau=0.80) on testB | B2b always-strong on testB | 15 | 0.0010 | 0.0029 |
| AD-cascade (frozen, tau=0.80) on testB | B2a always-cheap on testB | 19 | 0.0001 | 0.0003 |
| AD-pre (04 s3.5's superseded rule, tau=0.00) on testB | B2b always-strong on testB | 34 | 0.6076 | 1.0000 |
| AD-pre (04 s3.5's superseded rule, tau=0.00) on testB | B2a always-cheap on testB | 0 | 1.0000 | 1.0000 |

## Tables T1-T6 (04 section 6.6)

### T1

| dataset | #runs | multi-agent % | median steps | median tokens | label position |
|---|---|---|---|---|---|
| testA | 184 | 100 | 10 | nan | 0.4 |
| testB | 120 | 100 | 6 | nan | 0.833333 |

### T2

| row | recall@1 | recall@1 (leak-free) | recall@20% | recall@20% (leak-free) | recall@3 | recall@3 (leak-free) |
|---|---|---|---|---|---|---|
| B0 (position prior) | 3.3 [1.1, 6.1] | 3.3 [1.1, 6.1] | 16.0 [11.0, 21.5] | 16.0 [11.0, 21.5] | 17.7 [12.2, 23.2] | 17.7 [12.2, 23.2] |
| B1 (rules + B0) | 11.0 [6.6, 16.0] | 11.0 [6.6, 16.0] | 17.1 [11.6, 22.7] | 17.1 [11.6, 22.7] | 24.3 [18.2, 30.9] | 24.3 [18.2, 30.9] |
| always-first step | 11.0 [6.6, 16.0] | 11.0 [6.6, 16.0] | 37.0 [29.8, 44.2] | 37.0 [29.8, 44.2] | 36.5 [29.8, 43.6] | 36.5 [29.8, 43.6] |
| always-last step | 3.9 [1.1, 6.6] | 3.9 [1.1, 6.6] | 16.0 [11.0, 21.5] | 16.0 [11.0, 21.5] | 17.7 [12.2, 23.2] | 17.7 [12.2, 23.2] |
| TF-IDF + logistic regression | 6.6 [3.3, 10.5] | 6.6 [3.3, 10.5] | 16.6 [11.6, 22.1] | 16.6 [11.6, 22.1] | 24.9 [18.8, 31.5] | 24.9 [18.8, 31.5] |
| label-leak detector (`is_injected`) | 3.3 [1.1, 6.1] | 3.3 [1.1, 6.1] | 16.0 [11.0, 21.5] | 16.0 [11.0, 21.5] | 17.7 [12.2, 23.2] | 17.7 [12.2, 23.2] |
| length-only scorer | 8.8 [5.0, 13.3] | 8.8 [5.0, 13.3] | 25.4 [19.3, 32.0] | 25.4 [19.3, 32.0] | 35.4 [28.7, 42.5] | 35.4 [28.7, 42.5] |
| scorer without text features | 9.4 [5.5, 13.8] | 9.4 [5.5, 13.8] | 24.9 [18.8, 31.5] | 24.9 [18.8, 31.5] | 32.0 [25.4, 38.7] | 32.0 [25.4, 38.7] |
| full scorer (v1, frozen) | 5.5 [2.2, 8.8] | 5.5 [2.2, 8.8] | 27.6 [21.0, 34.3] | 27.6 [21.0, 34.3] | 35.4 [28.2, 42.5] | 35.4 [28.2, 42.5] |

### T3

| system | step acc | step ±1 | agent acc | $/run |
|---|---|---|---|---|
| AD-cascade (frozen, tau=0.80) on testA | 33.7 [27.2, 40.8] | 46.2 [39.1, 53.3] | 54.9 [47.8, 62.0] | $0.006844 |
| AD-pre (04 s3.5's superseded rule, tau=0.00) on testA | 23.4 [17.4, 29.9] | 39.1 [32.1, 46.2] | 46.7 [39.7, 54.3] | $0.000892 |
| B2a always-cheap (A3) on testA | 23.4 [17.4, 29.9] | 39.1 [32.1, 46.2] | 46.7 [39.7, 54.3] | $0.000892 |
| B2b always-strong (A4) on testA | 35.9 [28.8, 42.9] | 47.8 [40.8, 54.9] | 56.0 [48.9, 63.0] | $0.006637 |
| AD-cascade (frozen, tau=0.80) on testB | 90.0 [84.2, 95.0] | 92.5 [87.5, 96.7] | 95.0 [90.8, 98.3] | $0.002216 |
| AD-pre (04 s3.5's superseded rule, tau=0.00) on testB | 75.8 [68.3, 83.3] | 86.7 [80.8, 92.5] | 87.5 [81.7, 93.3] | $0.000762 |
| B2a always-cheap (A3) on testB | 75.8 [68.3, 83.3] | 86.7 [80.8, 92.5] | 87.5 [81.7, 93.3] | $0.000762 |
| B2b always-strong (A4) on testB | 79.2 [71.7, 85.8] | 82.5 [75.8, 89.2] | 92.5 [87.5, 96.7] | $0.005818 |

### T4

| variant | vs | cost as % of reference | Δ step acc (points) [95% CI] | McNemar p | non-inferior? | criterion |
|---|---|---:|---|---:|---|---|
| AD-cascade (frozen, tau=0.80) | B2b always-strong (A4) | 103.1% | -2.2 [-4.9, +0.0] | 0.2188 | yes | FAIL (non-inferior) |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | B2b always-strong (A4) | 13.4% | -12.5 [-19.6, -5.4] | 0.0008 | no | FAIL |
| AD-cascade (frozen, tau=0.80) | B2b always-strong (A4) | 38.1% | +10.8 [+5.0, +16.7] | 0.0010 | yes | PASS |
| AD-pre (04 s3.5's superseded rule, tau=0.00) | B2b always-strong (A4) | 13.1% | -3.3 [-12.5, +5.8] | 0.6076 | no | FAIL |

### T5

| ablation | step acc | $/run |
|---|---|---|
| testA: all runs (n=184) | 33.7 [27.2, 40.8] | $0.006844 |
| testA: leak-free only (DEC-072) (n=184) | 33.7 [27.2, 40.8] | $0.006844 |
| testA: untrimmed prompts (DEC-065) (n=175) | 35.4 [28.6, 42.9] | $0.006809 |
| testA: trimmed prompts (DEC-065) (n=9) | 0.0 [0.0, 0.0] | $0.007529 |
| testB: all runs (n=120) | 90.0 [84.2, 95.0] | $0.002216 |
| testB: leak-free only (DEC-072) (n=120) | 90.0 [84.2, 95.0] | $0.002216 |
| testB: untrimmed prompts (DEC-065) (n=120) | 90.0 [84.2, 95.0] | $0.002216 |

### T6

| measure | value |
|---|---|
| frozen scorer recall@3 - val (n=914) | 97.0 [95.8, 98.1] |
| frozen scorer recall@3 - routerfit (n=100) | 96.0 [92.0, 99.0] |
| frozen scorer recall@3 - testA (n=181) | 35.4 [28.2, 42.5] |


## RQ1 - the scorer on Who&When Test A, against every DEC-071 baseline

n = 184 runs, of which 184 are leak-free (DEC-072). Every row is built as a ranking and measured with the same `evaluate_ranking` and `bootstrap_ci` the scorer report uses, so the comparison is like for like. The full table is T2 above.

Label-leak audit on Test A: LeakAudit(set_name='testA', n_runs=184, n_marked_runs=0, n_marked_is_label=0, frameworks={})

