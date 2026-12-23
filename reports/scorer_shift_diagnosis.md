# Why the step scorer fails on Test A

> **POST-HOC, EXPLORATORY.** Advisor analysis, 23 Dec 2026, after the test sets were opened (DEC-084). $0, no API calls. It cannot change the pre-registered result in `m4_results.md`.
> **Proxy:** uses the 24 non-text features, not the frozen 44-feature model (no embedder was available). The exact frozen scorer must be checked by Claude Code. Script: `scripts/diagnose_scorer_shift.py`. Test A here = 181 runs with a valid step label.

## 1. The `is_injected` leak is not the cause
The leak is confined to the `debate` and `dylan` frameworks. All runs of both were removed from training (420 of 4,373), which removes every leaked run.

| training data | Test A recall@1 | recall@3 |
|---|---:|---:|
| all training runs | 6.1 [2.8, 9.9] | 27.1 |
| without `debate` and `dylan` | 5.0 [2.2, 8.8] | 26.5 |
| random guessing | 9.5 | 28.6 |

## 2. Planted and natural errors look different
Average rank of the guilty step within its own run (50 = no signal, 100 = highest):

| feature | WWP validation (planted) | Test A (natural) |
|---|---:|---:|
| position in log | 72.5 | 38.9 |
| number of characters | 52.7 | 70.7 |
| number of lines | 42.8 | 74.5 |
| count of numbers | 44.6 | 71.1 |

The framework is not the explanation. A scorer trained only on planted Magentic-One runs gets 76.0 recall@1 on planted Magentic-One validation runs and 5.5 on natural Magentic-One runs. The two sources also differ in log length (median 6 vs 37 steps) and log format, so planted-vs-natural is not isolated from those.

## 3. Training on natural errors helps
Five-fold cross-validation inside Test A, folds grouped by question, 10 repeats:

| scorer | recall@1 | recall@3 | Algorithm-Generated r@1 | Hand-Crafted r@1 |
|---|---:|---:|---:|---:|
| trained on planted errors | 6.1 | 27.1 | 7.9 | 1.8 |
| **trained on natural errors** | **26.1** | **61.9** | 32.1 | 12.4 |
| natural errors, length features only | 26.1 | 53.5 | 32.0 | 12.5 |
| planted + natural mixed (3 repeats) | 7.6 | 36.1 | 8.7 | 4.8 |

Caveats: transfer between the two natural subsets is weak (AG to HC 7.3, HC to AG 10.3), and most of the recall@1 comes from length alone. Settings were fixed in advance, not tuned, but this is still a result on opened test data.

## 4. The scorer also hides the answer from both LLMs
Arms A3 and A4 see only step 1, the last step, and the scorer's top k with neighbours.

| set | guilty step visible to the LLMs | share of steps kept |
|---|---:|---:|
| WWP validation | 96.0% | 86.5% |
| **Test A, planted-error scorer** | **62.4%** (AG 71.4, HC 41.8) | 65.2% |
| Test A, random shortlist | 59.0% | - |
| Test A, natural-error scorer (CV) | 73.2% (AG 76.5, HC 65.8) | 61.0% |

So in roughly 38% of Test A runs neither LLM could see the guilty step. This also limits the "always-strong" (A4) reference.
