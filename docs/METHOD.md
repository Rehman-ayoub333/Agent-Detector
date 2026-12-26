# AgentDoctor — method, data and reproducibility

The front page carries a paragraph of pipeline and a dataset summary. This file is the long
version: why the problem is worth the trouble, the research questions and how each is measured, the
pipeline with its diagram, every dataset with its licence, the reproducibility rules, the full list
of commands that cost nothing to run, and the repository layout. Moved out of `README.md` on
26 December 2026; the section text is unchanged.

Back to the front page: [README.md](../README.md). Results: [RESULTS.md](RESULTS.md). Cost:
[COST.md](COST.md).

---

## Why this matters

Failure attribution is the step between "the agent system failed" and "here is what to change", and
right now it is expensive enough that nobody runs it twice. The published methods reach about
50-55% exact-step accuracy on Who&When by spending *more* frontier-model calls, and several report
no cost at all — so a practitioner cannot tell whether a method is better or merely more expensive,
and a team running a thousand failed traces a week cannot act on any of it. The cheap model here
costs **7.5x less per run** than the strong one and is only **9.0 points** behind it on the
calibration set. If an escalation policy can tell which runs fall in that 9-point gap, diagnosis
becomes something you run on every failure instead of on the ones you can afford. If it cannot,
that is worth knowing too, and this repository is set up to report that outcome with the same care
as a positive one.

## Research questions

| | Question | Measured by |
|---|---|---|
| **RQ1** | How well can a cheap step scorer, with no LLM calls, narrow down the failing step? | recall@k against position-only and rule-based baselines, and against a length-only ablation |
| **RQ2** (main) | Using the scorer's confidence and the cheap model's answer to decide when to escalate, what cost–accuracy trade-off is reachable, compared with cheap-only, strong-only and fixed top-k filtering? | dollars per run against step and agent accuracy, swept over the escalation threshold |
| **RQ3** | On a re-runnable test application, do attribution-guided fixes repair failures more often than simply re-running the task? | fix success rate on the project's own app only |

RQ1 and RQ2 belong to the March 2027 paper. RQ3 belongs to the June 2027 final report.

## Method overview

```mermaid
flowchart LR
    T["Failed run<br/>task + agent steps"] --> S["Step scorer<br/>LightGBM ranker<br/>44 features, no LLM"]
    S --> F["Top-k filter<br/>k = max(2, ceil(0.10 n))"]
    F --> C["Cheap model<br/>Groq gpt-oss-20b"]
    C --> R{"Escalation policy<br/>escalate?"}
    R -- "confident" --> O["Diagnosis<br/>agent, step, failure type"]
    R -- "uncertain" --> G["Strong model<br/>Claude Sonnet 5.5<br/>Message Batches API"]
    G --> O
    O --> L["Cost ledger<br/>tokens and list price per call"]
```

The scorer is trained once and costs nothing to run. The filtered view keeps the task, the agent
list, the scorer's top-k steps and their neighbours, with original step numbers preserved so a
filtered answer stays comparable with a full-log answer. Prompts are capped and trimmed to a
measured token budget, identically for both model arms, so the comparison between them is about
the models and not about the prompt. The escalation policy is the subject of RQ2 and is built in
Milestone 3. Two variants are studied: a **pre-call escalation policy**, which decides from the
scorer's signals alone whether to skip the cheap model entirely, and a **post-call (cascade)
escalation policy**, which reads the cheap model's own answer before deciding.

> ML papers call this a *router* [RouteLLM]; it is a software decision rule, not a network device.
> The code, the CLI (`agentdoctor router ...`), the database values and the split file
> `routerfit.txt` keep the shorter name, because those artefacts are frozen for reproducibility.

## Datasets

| Dataset | Role here | Size used | Source | Licence |
|---|---|---|---|---|
| Who&When | **Test only.** Never trained on, never tuned against. | 184 runs, 4,092 steps | [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) | See the dataset card; not independently recorded in this repository |
| Who&When Pro (text split) | Train, validation, the calibration set (router-fit), prompt development | 6,257 runs, 44,212 steps | [Leoxx/whowhen_pro](https://huggingface.co/datasets/Leoxx/whowhen_pro) | CC BY 4.0 (confirmed on the card, `reports/week1_checks.md` §1.9) |
| ResearchDesk | The project's own re-runnable app, for RQ3 | **Built 24 Dec 2026 (DEC-090); the clean-run pilot has run twice (DEC-094, re-run under DEC-095) — 120 dev-seed runs, no fault injection and no diagnosis yet.** | This repository (`src/agentdoctor/researchdesk/`) | MIT, as the code |
| **TrajErrBench (tau2-bench part, English)** | **The third dataset (DEC-099, 25 Dec 2026): real, human-labelled agent failures, used to ask whether the frozen router transfers.** 120 calibration / 280 test. | 400 runs, 11,709 steps | [THU-KEG/TrajDebug](https://github.com/THU-KEG/TrajDebug) @ `5b04f98`, [arXiv:2608.06346](https://arxiv.org/abs/2608.06346) | **Two, recorded separately:** MIT for TRAJDEBUG's code and its *annotations* (our label); the tau2-bench *task text and trajectories* are **not relicensed** and stay under upstream terms. Research reproduction only; nothing is redistributed (`reports/trajerrbench_check.md` §1) |

Splits are grouped by seed task and stratified by benchmark, so no task appears on both sides of
a split: `train 4376 · val 915 · test 943 · routerfit 100 · promptdev 30 · testB 120 · testA 184`,
plus the third dataset's `third_cal 120 · third_test 280` over 232 task groups.
Raw data is not committed; `data/raw/MANIFEST.json` records every file's size, SHA-256 and the
Hugging Face (or git) commit it came from. 23 runs were excluded for GAIA overlap with the test
benchmark; **the third dataset needed no exclusions — its overlap with both existing datasets is
zero at every band, maximum cosine 0.61.**

> ⚠️ **One agent, not a team.** Every TrajErrBench run is a single LLM agent with tools talking to
> a simulated user, so `is_multi_agent` is False on all 400 and the "which agent" half of failure
> attribution does not exist there. Only step attribution is measured on it.

## Reproducibility notes

- **The prompt and the trained scorer are frozen, and the freeze is enforced.**
  `configs/frozen.yaml` records the SHA-256 of both prompt files and all four scorer artefacts; a
  paid run verifies them before spending anything, and the test suite repeats the hashes
  independently of the manifest, so editing a file *and* updating the manifest still fails. The
  output budgets, retry limits, pacing, prompt cap and filter width are frozen alongside, because
  each of them changes what the model sees. Verify with `agentdoctor freeze`.
- **Rebuilding never retrains.** `agentdoctor scorer score` repopulates the stored step rankings by
  loading the frozen model, never by refitting it, and a test reads that module's source to make
  sure it cannot. The frozen hashes still verifying after a rebuild is what proves it.
- **Deterministic where it can be.** Splits use seed 42 and their SHA-256 sums are committed and
  reproduced byte-identically; the scorer's grid search, PCA and scaler are fitted on the training
  split only. `temperature` is **not sent** to the strong model: Claude Sonnet 5.5 rejects a
  non-default sampling parameter, so determinism rests on the lowest effort setting and a strict
  JSON schema instead.
- **Results are not re-run to look better.** Reports are rebuilt from the database rather than from
  a transcript, so any number can be regenerated for free and traced to the calls that produced it.
  Failed calls stay in the ledger at $0 with their provider error text.
- **Test metrics are withheld by rule** until after the escalation-policy freeze, so no modelling choice can be
  made while a test number is visible.

## Every command that costs nothing

Useful commands, none of which spend money unless stated:

```bash
uv run agentdoctor data download         # fetch both datasets into data/raw/
uv run agentdoctor data build            # parse into SQLite, remove overlap, write splits
uv run agentdoctor scorer run --shift-checks   # train and evaluate the step scorer ($0)
uv run agentdoctor scorer score          # rebuild step_scores from the frozen scorer ($0)
uv run agentdoctor baselines             # the no-LLM baselines ($0)
uv run agentdoctor cue-controls          # the RQ1 cue-controlled baselines ($0)
uv run agentdoctor leak-scan             # the is_injected marker count per split ($0)
uv run agentdoctor router headroom       # reference escalation policies, calibration set ($0)
uv run agentdoctor data backfill-arm     # attribute old ledger rows to an arm ($0)
uv run agentdoctor freeze                # verify the freeze; non-zero on a violation
uv run agentdoctor budget                # spend so far, by purpose and by model
uv run agentdoctor arms run --arm A1 --set promptdev --dry-run   # project a run, call nothing
```

### See one diagnosis

To look at a single trace and the diagnoses already stored for it, with no API call and no cost:

```bash
uv run python scripts/callforge_show_diagnosis.py
uv run python scripts/callforge_show_diagnosis.py bigcodebench_macnet_0005
```

It opens the local database read-only and prints the trace, the scorer's ranking and what each
model arm answered. It needs `agentdoctor data build` to have been run first, because the database
is not committed.

## Repository layout

| Path | Contents |
|---|---|
| `src/agentdoctor/` | the package — data, scorer, router, arms, LLM client, ledger, CLI. **ResearchDesk, the RQ3 app, is `src/agentdoctor/researchdesk/`** |
| `docs/` | specification, decision log, `PROGRESS.md`, and this page's detail in `RESULTS.md`, this file, `COST.md`, `STATUS_HISTORY.md`, `RELATED_WORK.md` |
| `configs/` · `prompts/` · `models/` | model roles, dated prices, `frozen.yaml`, the frozen prompt, scorer artefacts |
| `reports/` · `results/` | reports and outputs; every number quoted elsewhere comes from here |
| `tests/` · `scripts/` · `data/` · `logs/` | the suite with its freeze check, helpers, and the git-ignored database and logs |

No dashboard directory exists: the Streamlit pages are specified, not written. See also
[CONTRIBUTING.md](../CONTRIBUTING.md) and [SECURITY.md](../SECURITY.md).
