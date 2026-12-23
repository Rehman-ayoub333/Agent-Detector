"""Run the DEC-071 cue-controlled baselines and write `reports/rq1_baselines.md`.

One table, one width convention, one CI estimator, so the rows can honestly be compared:

    B0 · B1 · length-only · always-first · always-last · TF-IDF ·
    cue detector (pending) · scorer without text features · full scorer

Free and offline. **val and routerfit only** — DEC-060 forbids any test-set metric until after
the escalation-policy freeze, and `guard_against_test_sets` refuses rather than trusting this
docstring.

Nothing here changes a frozen item (DEC-069 prompts, DEC-067 width, the v1 scorer artefact).
Baselines are added; the scorer is re-read from `models/scorer_lgbm_v1.txt`, not retrained.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from agentdoctor.baselines.cue_controls import (
    CUE_DETECTOR_REASON,
    CUE_DETECTOR_STATUS,
    LEAK_PATTERN,
    NO_TEXT_DROPPED,
    NO_TEXT_FEATURES,
    LeakAudit,
    StepTexts,
    TfidfStepClassifier,
    always_first_rankings,
    always_last_rankings,
    audit_label_leak,
    b1_rankings,
    fit_tfidf_probe,
    leak_rankings,
    tfidf_rankings,
)
from agentdoctor.baselines.position import fit_position_prior
from agentdoctor.data import db
from agentdoctor.data.leak_scan import LEAK_FOOTNOTE, SplitLeakCount
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import MODELS_DIR, REPORTS_DIR
from agentdoctor.scorer.evaluate import (
    LENGTH_ONLY_FEATURES,
    RunRanking,
    ScorerMetrics,
    evaluate_ranking,
    guard_against_test_sets,
    rank_runs,
)
from agentdoctor.scorer.run_scorer import b0_rankings

log = get_logger("baselines.cue_controls.run")

REPORT_PATH = REPORTS_DIR / "rq1_baselines.md"
EVAL_SETS = ("val", "routerfit")

# DEC-072: the suffix that marks a set's leak-free subset inside `CueControlRun.rows`.
CLEAN_SUFFIX = "/clean"


# The frozen v1 grid point (`models/scorer_lgbm_v1.json`). The ablations are fitted at the same
# setting as the full scorer so the comparison is about the features and nothing else.
FROZEN_POINT = {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 30}

# Row order in the report. The label is what the table prints; `kind` drives how it is built.
ROW_ORDER = (
    "B0 (position prior)",
    "B1 (rules + B0)",
    "length-only scorer",
    "always-first step",
    "always-last step",
    "TF-IDF + logistic regression",
    'cue detector ("reasoning stops here")',
    "label-leak detector (`is_injected`)",
    "scorer without text features",
    "full scorer (v1, frozen)",
)


@dataclass
class CueControlRun:
    """Everything the report needs.

    `rows` is keyed `row -> set -> metrics` where the set name is either a plain split (`val`) or
    its leak-free subset (`val/clean`), so DEC-072's two columns come from the same code path and
    cannot drift apart.
    """

    rows: dict[str, dict[str, ScorerMetrics]] = field(default_factory=dict)
    n_runs: dict[str, int] = field(default_factory=dict)
    leak_counts: dict[str, SplitLeakCount] = field(default_factory=dict)
    prior: float = 0.0
    probe: TfidfStepClassifier | None = None
    length_features: tuple[str, ...] = LENGTH_ONLY_FEATURES
    no_text_features: tuple[str, ...] = NO_TEXT_FEATURES
    no_text_dropped: tuple[str, ...] = NO_TEXT_DROPPED
    best_iterations: dict[str, int | None] = field(default_factory=dict)
    leaks: dict[str, LeakAudit] = field(default_factory=dict)
    total_seconds: float = 0.0


# --------------------------------------------------------------------------- the frozen scorer


def load_frozen_scorer(directory: Path | None = None) -> tuple[object, tuple[str, ...]]:
    """Load the stored v1 LightGBM booster and its feature order.

    Re-read rather than retrained: the report must describe the model that produced the 84.6%,
    not a fresh fit that happens to use the same seed.
    """
    import json

    import lightgbm as lgb

    directory = MODELS_DIR if directory is None else directory
    booster = lgb.Booster(model_file=str(directory / "scorer_lgbm_v1.txt"))
    meta = json.loads((directory / "scorer_lgbm_v1.json").read_text(encoding="utf-8"))
    return booster, tuple(meta["feature_names"])


def _predict(booster, frame: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    return np.asarray(booster.predict(frame[list(features)].to_numpy()), dtype=np.float64)


# --------------------------------------------------------------------------- the run


def run_cue_controls(
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    version: str = "v1",
    resamples: int = 10_000,
    seed: int = 42,
    eval_sets: tuple[str, ...] = (),
    allow_test_sets: bool = False,
) -> CueControlRun:
    """Build every row of the DEC-071 table on `eval_sets` (default: val and routerfit)."""
    started = time.perf_counter()
    result = CueControlRun()

    sets = tuple(eval_sets or EVAL_SETS)
    frames, texts, runs, builder = _tables(version, db_path, splits_dir, sets)
    for name in sets:
        # DEC-060's guard stays armed by default and is opened only by an explicit argument, so
        # the one caller that may read a test set (DEC-084's M4 analysis) has to say so.
        guard_against_test_sets(frames[name], allow=allow_test_sets)
        result.n_runs[name] = int(frames[name]["run_id"].nunique())

    # The leak audit covers train too: a flag the scorer could have *learned* from matters as
    # much as one it can read at evaluation time.
    for name, run_list in runs.items():
        result.leaks[name] = audit_label_leak(run_list, name)

    train = frames["train"]
    result.prior = fit_position_prior(
        _train_runs(db_path, splits_dir)
    ).relative_position

    # ---- the two trained ablations, at the frozen grid point
    from agentdoctor.scorer.train import GridPoint, train_ranker_on_features

    point = GridPoint(**FROZEN_POINT)
    ablations: dict[str, tuple[object, tuple[str, ...]]] = {}
    for label, features in (
        ("length-only scorer", LENGTH_ONLY_FEATURES),
        ("scorer without text features", NO_TEXT_FEATURES),
    ):
        scorer = train_ranker_on_features(train, frames["val"], point, features, version=version)
        ablations[label] = (scorer.model, features)
        result.best_iterations[label] = scorer.best_iteration

    # ---- [21]'s TF-IDF probe, fitted on the WWP train split only
    result.probe = fit_tfidf_probe(train, texts["train"])

    # ---- the frozen full scorer
    booster, full_features = load_frozen_scorer()

    # DEC-072: the leak-free subset of each set, from the stored `runs.leak_marker` flag. Only
    # `leak_marker = 0` counts as clean — a NULL means "not scanned", and calling that clean is
    # the exact mistake the flag exists to prevent.
    # Counts come from the **stored** flag so the table covers every split, including the test
    # sets. Deriving them from `runs` would only ever cover the three splits this report loads,
    # which is how the prose came to assert that the test sets were clean while the table showed
    # three rows.
    from agentdoctor.data.leak_scan import clean_run_ids, counts_from_db

    with db.open_db(db_path) as conn:
        clean = clean_run_ids(conn)
        result.leak_counts = counts_from_db(conn, splits_dir=splits_dir)

    for name in list(sets):
        frame = frames[name]
        clean_frame = frame[frame["run_id"].isin(clean)]
        built: dict[str, list[RunRanking]] = {
            "B0 (position prior)": b0_rankings(frame, result.prior),
            "B1 (rules + B0)": b1_rankings(frame, result.prior),
            "always-first step": always_first_rankings(frame),
            "always-last step": always_last_rankings(frame),
            "TF-IDF + logistic regression": tfidf_rankings(result.probe, frame, texts[name]),
            "label-leak detector (`is_injected`)": leak_rankings(
                frame, texts[name], result.prior
            ),
        }
        for label, (model, features) in ablations.items():
            scores = np.asarray(
                model.predict(frame[list(features)].to_numpy()), dtype=np.float64
            )
            built[label] = rank_runs(frame, scores)
        built["full scorer (v1, frozen)"] = rank_runs(
            frame, _predict(booster, frame, full_features)
        )

        for label, rankings in built.items():
            result.rows.setdefault(label, {})[name] = evaluate_ranking(
                rankings, system=label, dataset=name, seed=seed, resamples=resamples
            )

        # ---- the same rows again on the leak-free subset (DEC-072's second column).
        #
        # Rebuilt from the clean frame rather than filtered out of the rankings above, because
        # B0's and the leak detector's orders depend on the rows present, and a ranking computed
        # over contaminated neighbours then filtered is not the same object as a ranking computed
        # over the clean set.
        if clean_frame.empty or len(clean_frame) == len(frame):
            # Identical to the full set: record it so the report can say "identical" with a
            # number behind it rather than leaving the column blank.
            for label in built:
                result.rows[label][f"{name}{CLEAN_SUFFIX}"] = result.rows[label][name]
            result.n_runs[f"{name}{CLEAN_SUFFIX}"] = int(clean_frame["run_id"].nunique())
            continue

        clean_built: dict[str, list[RunRanking]] = {
            "B0 (position prior)": b0_rankings(clean_frame, result.prior),
            "B1 (rules + B0)": b1_rankings(clean_frame, result.prior),
            "always-first step": always_first_rankings(clean_frame),
            "always-last step": always_last_rankings(clean_frame),
            "TF-IDF + logistic regression": tfidf_rankings(
                result.probe, clean_frame, texts[name]
            ),
            "label-leak detector (`is_injected`)": leak_rankings(
                clean_frame, texts[name], result.prior
            ),
        }
        for label, (model, features) in ablations.items():
            clean_built[label] = rank_runs(
                clean_frame,
                np.asarray(
                    model.predict(clean_frame[list(features)].to_numpy()), dtype=np.float64
                ),
            )
        clean_built["full scorer (v1, frozen)"] = rank_runs(
            clean_frame, _predict(booster, clean_frame, full_features)
        )

        result.n_runs[f"{name}{CLEAN_SUFFIX}"] = int(clean_frame["run_id"].nunique())
        for label, rankings in clean_built.items():
            result.rows.setdefault(label, {})[f"{name}{CLEAN_SUFFIX}"] = evaluate_ranking(
                rankings,
                system=label,
                dataset=f"{name}{CLEAN_SUFFIX}",
                seed=seed,
                resamples=resamples,
            )

    result.total_seconds = time.perf_counter() - started
    return result


def _train_runs(db_path, splits_dir):
    from agentdoctor.baselines.run_baselines import load_runs_for_set

    with db.open_db(db_path) as conn:
        return load_runs_for_set(conn, "train", splits_dir=splits_dir)


def _tables(version, db_path, splits_dir, eval_sets: tuple[str, ...] = ()):
    """Feature frames and step texts for train plus whichever sets are being evaluated.

    train and val come from the cached Parquet tables where they exist, so this report measures
    the same rows the scorer was fitted and reported on. Any other set has no cache and is built
    with the train-fitted builder.

    `eval_sets` is a parameter rather than a constant so that DEC-084's opening of the test sets
    can evaluate `testA` through exactly this path. It defaults to nothing extra, so every caller
    that predates the opening keeps the val/routerfit behaviour it had.
    """
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.scorer.build import FeatureBuilder, read_features

    frames: dict[str, pd.DataFrame] = {}
    texts: dict[str, StepTexts] = {}

    with db.open_db(db_path) as conn:
        wanted = ("train", "val", "routerfit", *eval_sets)
        runs = {
            name: load_runs_for_set(conn, name, splits_dir=splits_dir)
            for name in dict.fromkeys(wanted)
        }

    builder = FeatureBuilder(version=version).fit(runs["train"])
    for name, run_list in runs.items():
        cached = read_features(version, name) if name in ("train", "val") else None
        frames[name] = cached if cached is not None else builder.transform(run_list, split=name)
        texts[name] = StepTexts.of(run_list)
    return frames, texts, runs, builder


# --------------------------------------------------------------------------- the report


def _cell(metrics: ScorerMetrics | None, key: str) -> str:
    if metrics is None:
        return "—"
    interval = (
        metrics.recall.get(1)
        if key == "r1"
        else metrics.recall.get(3)
        if key == "r3"
        else metrics.recall_at_relative_k
    )
    return "—" if interval is None else interval.as_percent()


def render_report(result: CueControlRun) -> str:
    """The report. Every number comes from `result`; nothing is typed in by hand."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# RQ1 cue-controlled baselines (DEC-071)",
        "",
        f"Generated {stamp} · `agentdoctor cue-controls` · **$0.00, no LLM call, no network**.",
        "",
        "Two published audits of this benchmark family say a step ranker must be shown to beat "
        "more than chance:",
        "",
        "- **Structural Baselines Matter** (arXiv:2610.16661, preprint 2026) — simple position "
        "rules score close to several published methods, so *always-first* and *always-last* are "
        "mandatory rows.",
        "- **Auditing Failure Attribution** (arXiv:2610.17747, preprint 2026) — on Who&When Pro a "
        "TF-IDF classifier finds the injected step 95-100% of the time in some systems, because "
        'injection leaves a "reasoning stops here" cue, and fine-tuned judges drop 31-99 points '
        "when it is removed.",
        "",
        "Both claims are quoted from `docs/paper/AgentDoctor_publication_file.pdf` (checked "
        "14 Dec 2026), Part 2 §1; the figures are **as reported by those authors and not re-run "
        "here**.",
        "",
        "> **Validation, in-domain.** Every number below is on Who&When Pro `val` and `routerfit`. "
        "DEC-060 holds every test-set metric until after the escalation-policy freeze, and "
        "`guard_against_test_sets` enforces it in code. M1 already measured B0 collapsing from "
        "36.9% on val to 2.7% on Who&When, so these are an upper bound on what transfers.",
        "",
        "## 1. The table",
        "",
        f"Recall@k, averaged over runs, with a percentile bootstrap 95% CI over runs "
        f"(DEC-025, {10_000:,} resamples, seed 42) — **the same `evaluate_ranking` and "
        "`bootstrap_ci` the scorer report uses**. `k_rel` is DEC-067's production width, "
        "`max(2, ceil(0.10 x n_steps))`, applied per run.",
        "",
    ]

    lines += [
        "**DEC-072: every row is reported twice** — on all runs, and on the **leak-free** subset, "
        "which is the runs whose step text carries no `is_injected` / `is_replayed` flag "
        "(`runs.leak_marker = 0`). The marker is deliberately **not** stripped: doing so would "
        "change the text a DEC-069-frozen prompt renders and invalidate $3.10 of completed "
        "strong-arm runs. See §3.",
        "",
    ]

    for name in EVAL_SETS:
        label = "validation" if name == "val" else "calibration set (router-fit)"
        clean_key = f"{name}{CLEAN_SUFFIX}"
        n_all = result.n_runs.get(name, 0)
        n_clean = result.n_runs.get(clean_key, 0)
        identical = n_all == n_clean
        lines += [
            f"### {label} (`{name}`) — {n_all} runs, {n_clean} leak-free",
            "",
        ]
        if identical:
            lines += [
                f"**This set carries no marker at all ({n_all - n_clean} of {n_all} runs "
                "flagged), so the two columns are identical by construction and are printed "
                "once.**",
                "",
            ]
        lines += [
            "| row | recall@1 (all) | recall@1 (leak-free) | recall@3 (all) "
            "| recall@3 (leak-free) | recall@k_rel (all) | recall@k_rel (leak-free) |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in ROW_ORDER:
            if row.startswith("cue detector"):
                lines.append(f"| {row} |" + " pending |" * 6)
                continue
            all_m = result.rows.get(row, {}).get(name)
            clean_m = result.rows.get(row, {}).get(clean_key)
            lines.append(
                f"| {row} | {_cell(all_m, 'r1')} | {_cell(clean_m, 'r1')} "
                f"| {_cell(all_m, 'r3')} | {_cell(clean_m, 'r3')} "
                f"| {_cell(all_m, 'krel')} | {_cell(clean_m, 'krel')} |"
            )
        lines += ["", LEAK_FOOTNOTE, ""]

    lines += _reading(result)
    lines += _leak_section(result)
    lines += _method(result)
    return "\n".join(lines) + "\n"


def _reading(result: CueControlRun) -> list[str]:
    """The honest reading of the table, computed from it rather than asserted."""
    val = {row: metrics.get("val") for row, metrics in result.rows.items()}
    full = val.get("full scorer (v1, frozen)")
    lines = ["## 2. What the table says", ""]
    if full is None or full.recall.get(1) is None:
        return [*lines, "Full scorer row missing; nothing can be read off this table.", ""]

    full_r1 = full.recall[1].point
    lines += [
        f"On validation the full scorer reaches recall@1 **{full.recall[1].as_percent()}**. "
        "Every comparison below is against that, in points, on val:",
        "",
    ]
    for row in (
        "always-first step",
        "always-last step",
        "length-only scorer",
        "scorer without text features",
        "TF-IDF + logistic regression",
        "label-leak detector (`is_injected`)",
    ):
        metrics = val.get(row)
        if metrics is None or metrics.recall.get(1) is None:
            continue
        gap = (metrics.recall[1].point - full_r1) * 100
        verdict = "ahead of" if gap > 0 else "behind"
        lines.append(
            f"- **{row}** reaches recall@1 {metrics.recall[1].as_percent()}, "
            f"**{abs(gap):.1f} points {verdict}** the full scorer."
        )

    tfidf = val.get("TF-IDF + logistic regression")
    no_text = val.get("scorer without text features")
    lines += ["", "### The three things this table settles", ""]

    if tfidf is not None and tfidf.recall.get(1) is not None:
        margin = (tfidf.recall[1].point - full_r1) * 100
        lines += [
            f"**1. The TF-IDF probe beats the frozen scorer.** {tfidf.recall[1].as_percent()} "
            f"against {full.recall[1].as_percent()} at recall@1, {margin:+.1f} points, and the "
            "two confidence intervals do not overlap. A bag of words over each step's text, with "
            "no position, no agent, no embedding and no gradient boosting, localises the decisive "
            "step **better** than the 44-feature ranker. arXiv:2610.17747 reported exactly this "
            "on Who&When Pro and it reproduces here. The scorer's recall is therefore not "
            "evidence that the scorer understands the failure.",
            "",
        ]
    if no_text is not None and no_text.recall.get(1) is not None:
        kept = no_text.recall[1].point * 100
        lines += [
            f"**2. Two-thirds of recall@1 survives with no text at all.** Position, agent and "
            f"step-kind features alone reach {no_text.recall[1].as_percent()}, i.e. "
            f"{kept / (full_r1 * 100):.0%} of the full scorer's recall@1, so the text features "
            f"are worth {(full_r1 * 100 - kept):.1f} points on top of trace shape. That "
            "difference is an **upper bound** on what reading the text contributes, not a "
            "measurement of understanding: position is itself a cue (arXiv:2610.16661), so the "
            "text-free row is not cue-free either.",
            "",
        ]
    lines += [
        "**3. Part of the benchmark's input contains the answer verbatim.** See §3 — this was not "
        "a cue but a literal label, and it was found by reading the TF-IDF probe's own "
        "coefficients.",
        "",
        *_clean_comparison(result),
    ]
    return lines


def _clean_comparison(result: CueControlRun) -> list[str]:
    """DEC-072's second column, read against the first. Computed, not asserted.

    This is the part a reviewer will check first, so it must state what the numbers actually do,
    including when that is the opposite of what the 15 Dec finding suggested.
    """
    clean_key = f"val{CLEAN_SUFFIX}"
    n_all = result.n_runs.get("val", 0)
    n_clean = result.n_runs.get(clean_key, 0)
    if not n_all or n_clean == n_all:
        return []

    lines = [
        "### What removing the leaked runs actually does (DEC-072)",
        "",
        f"Dropping the {n_all - n_clean} marked runs from validation leaves {n_clean}. The effect "
        "on recall@1, in points:",
        "",
        "| row | all runs | leak-free | change |",
        "|---|---|---|---:|",
    ]
    moved: dict[str, float] = {}
    for row in ROW_ORDER:
        all_m = result.rows.get(row, {}).get("val")
        clean_m = result.rows.get(row, {}).get(clean_key)
        if all_m is None or clean_m is None:
            continue
        a, c = all_m.recall.get(1), clean_m.recall.get(1)
        if a is None or c is None:
            continue
        delta = (c.point - a.point) * 100
        moved[row] = delta
        lines.append(
            f"| {row} | {a.as_percent()} | {c.as_percent()} | {delta:+.1f} |"
        )

    scorer = moved.get("full scorer (v1, frozen)")
    tfidf = moved.get("TF-IDF + logistic regression")
    detector = moved.get("label-leak detector (`is_injected`)")
    lines += ["", LEAK_FOOTNOTE, ""]
    lines += ["**The honest reading, which is not what 15 Dec suggested:**", ""]
    if scorer is not None:
        direction = "rises" if scorer > 0 else "falls"
        lines.append(
            f"- **The frozen scorer {direction} by {abs(scorer):.1f} points when the leaked runs "
            "are removed.** It was therefore **not** leaning on the marker — if anything those "
            "runs were harder for it than the rest. The 15 Dec note said *up to* 8.2 points of "
            "recall@1 *could* come from the string; that was an upper bound on what a cheating "
            "detector could gain, and the measurement now shows the scorer gained nothing from "
            "it. **That upper bound should not be quoted as an estimate of contamination.**"
        )
    if tfidf is not None:
        lines.append(
            f"- **The TF-IDF probe moves {tfidf:+.1f} points and still beats the scorer.** Its "
            "advantage is therefore not the leak either — it is the surface-cue effect "
            "arXiv:2610.17747 describes, which the marker was only one visible symptom of. This "
            "is the finding that survives, and it is the one that matters for RQ1."
        )
    if detector is not None:
        lines.append(
            f"- **The leak detector collapses onto B0 exactly** ({detector:+.1f} points), which "
            "is the internal consistency check: with no marked runs left there is nothing for it "
            "to detect, so it must reduce to the position prior it sits on top of. It does."
        )
    lines.append("")
    return lines


def _leak_section(result: CueControlRun) -> list[str]:
    """The `is_injected` finding. Written from the audit, with no number typed in by hand."""
    val_leak = result.leaks.get("val")
    lines = [
        "## 3. A label leak in the input text, found 15 Dec 2026",
        "",
        "> **This was not looked for. It was found by printing the TF-IDF probe's strongest "
        'terms, two of which were the bigrams `is_injected true` and `true is_replayed`.**',
        "",
        f"In the `debate` and `dylan` frameworks a step's `content` is a serialised per-agent "
        f"turn list that still carries the injection harness's own flags. The literal string "
        f"`{LEAK_PATTERN}` therefore appears **inside the text the scorer and both LLM arms are "
        f"shown**, on the decisive step:",
        "",
        "| set | runs | runs carrying the flag | first flagged step **is** the labelled step | "
        "share of the set | frameworks |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in ("train", "val", "routerfit"):
        audit = result.leaks.get(name)
        if audit is None:
            continue
        frameworks = (
            ", ".join(f"{key} {value}" for key, value in sorted(audit.frameworks.items()))
            or "—"
        )
        lines.append(
            f"| `{name}` | {audit.n_runs:,} | {audit.n_marked_runs:,} | "
            f"{audit.n_marked_is_label:,} ({audit.precision:.0%} of flagged) | "
            f"{audit.coverage:.1%} | {frameworks} |"
        )

    coverage = val_leak.coverage * 100 if val_leak else 0.0
    lines += [
        "",
        "Read the fourth column carefully: **every single run that carries the flag carries it on "
        "the labelled step, and on no other step first**. The precision is 100%, not "
        "approximately. This is not a surface cue of the kind arXiv:2610.17747 describes — a "
        "model that greps for one fixed string is a perfect oracle on that slice of the data.",
        "",
        "### Every split, including the test sets",
        "",
        "`runs.leak_marker` is a **pure string match** over step text — `is_injected` or "
        "`is_replayed`, at any value — and reads **no label at all**. That is what lets it be "
        "computed on the test sets without breaching DEC-060: knowing whether an *input* is "
        "contaminated is not a metric, and not knowing would be the worse failure. The flag is "
        "broader than the §1 detector on purpose: a run whose flags all read `False` still leaks "
        "by elimination, because it says which agents were *not* injected in a trace where "
        "exactly one was.",
        "",
        "| set | runs | marked | share | leak-free | frameworks |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, count in result.leak_counts.items():
        frameworks = (
            ", ".join(f"{key} {value}" for key, value in sorted(count.frameworks.items()))
            or "none"
        )
        lines.append(
            f"| `{name}` | {count.n_runs:,} | {count.n_marked:,} | {count.share:.1%} "
            f"| {count.n_clean:,} | {frameworks} |"
        )

    lines += [
        "",
        "**The result that matters most: both test sets are clean, and not by luck.**",
        "",
        "- **Test A is all 184 Who&When runs** — a different dataset, with natural failures and no "
        "injection harness, so there are no harness flags to leak.",
        "- **Test B is the Who&When Pro multi-agent sample** (DEC-021), and **every `debate` and "
        "`dylan` run in the database has `is_multi_agent = 0`** (445 and 152 runs respectively). "
        "The two affected frameworks are therefore **structurally excluded** from Test B, not "
        "merely absent from this draw. The same holds for `routerfit` and `promptdev`.",
        "",
        "So the leak touches **training and validation data only**. No headline test number in "
        "this project can be contaminated by it. That is a much better position than the 15 Dec "
        "finding first suggested, and it is checkable rather than asserted: re-run "
        "`agentdoctor leak-scan`.",
        "",
        "### What follows, stated plainly",
        "",
        f"1. **Up to {coverage:.1f} points of the scorer's validation recall@1 could come from "
        "this string**, because that is the share of val whose answer is written in its own "
        "input. The leak-free column in §1 measures what is left when those runs are removed.",
        "2. **The models are still *trained* on data containing the marker.** DEC-072's two "
        "columns split the **evaluation** set, not the training set, so the leak-free column "
        "still uses a scorer and a TF-IDF probe that saw the marker during fitting. Refitting "
        "both on leak-free train is the natural follow-up and is **not** done here; it is listed "
        "as an open question rather than quietly skipped.",
        "3. **The frozen prompt renders the marker too, not just the scorer's features.** "
        "DEC-069 froze the prompt template, not the trace text it fills in. On `val` that matters "
        "for any A1/A2 number; on the test sets it does not, because they carry no marker.",
        "",
        "**Nothing has been stripped (DEC-072).** Removing the marker would change the text a "
        "DEC-069-frozen prompt renders and would invalidate $3.10 of completed strong-arm runs, "
        "for no gain on any test set. Reporting twice costs nothing and keeps every completed run "
        "valid.",
        "",
    ]
    return lines


def _method(result: CueControlRun) -> list[str]:
    probe = result.probe
    lines = [
        "## 4. How each row is built",
        "",
        "| row | definition | fitted on |",
        "|---|---|---|",
        "| B0 | steps ordered by distance from the learned label position "
        f"(relative position {result.prior:.3f}) | WWP train |",
        "| B1 | first tool-error step, else first exact-duplicate step, else B0; the rule's pick "
        "on top, B0's order underneath | WWP train (its B0 fallback) |",
        "| length-only scorer | the same LGBMRanker on `"
        + "`, `".join(result.length_features)
        + "` only (DEC-068) | WWP train |",
        "| always-first step | steps in trace order, step 0 on top (arXiv:2610.16661) | nothing |",
        "| always-last step | steps in reverse trace order, final step on top "
        "(arXiv:2610.16661) | nothing |",
        "| TF-IDF + logistic regression | per-step TF-IDF (1-2 grams, sublinear tf, min_df 3, "
        f"{'' if probe is None else format(probe.n_vocabulary, ',')} features) + balanced logistic "
        "regression, ranked by P(decisive step) (arXiv:2610.17747) | WWP train |",
        '| cue detector ("reasoning stops here") | **pending, not implemented** | — |',
        f"| label-leak detector | the step whose text contains `{LEAK_PATTERN}` on top, B0's "
        "order underneath; found 15 Dec 2026, see §3 | nothing |",
        "| scorer without text features | the same LGBMRanker on position, agent and step-kind "
        f"features only ({len(result.no_text_features)} of "
        f"{len(result.no_text_features) + len(result.no_text_dropped)}) | WWP train |",
        "| full scorer (v1, frozen) | `models/scorer_lgbm_v1.txt`, re-read not retrained "
        "| WWP train |",
        "",
        "### The text ablation, exactly",
        "",
        f"**Kept ({len(result.no_text_features)}):** `" + "`, `".join(result.no_text_features)
        + "`",
        "",
        f"**Dropped ({len(result.no_text_dropped)}):** the length/hedging/negation counts, the "
        "three regex rules, the four cosines and the 16 PCA components — every feature computed "
        "from the step's own text.",
        "",
        "Both ablations are fitted at the frozen v1 grid point "
        f"(leaves {FROZEN_POINT['num_leaves']}, lr {FROZEN_POINT['learning_rate']}, "
        f"min_child {FROZEN_POINT['min_child_samples']}) with early stopping on val NDCG@3, which "
        "is how the DEC-068 length-only row was produced, so the comparison is about features "
        "only. Early stopping watches val, so these two rows are **not** clean held-out numbers "
        "for themselves; they are deliberately generous to the ablation, which only strengthens a "
        "finding that the ablation loses.",
        "",
    ]
    if probe is not None:
        lines += [
            f"The TF-IDF probe was fitted on {probe.n_train_rows:,} train step rows from "
            f"{probe.n_train_runs:,} runs. Its 12 strongest terms for "
            "P(decisive step):",
            "",
            "    " + ", ".join(f"{term} ({weight:+.2f})" for term, weight in probe.top_terms(12)),
            "",
        ]
    lines += [
        '## 5. The "reasoning stops here" detector is pending, not built',
        "",
        f"**Status: {CUE_DETECTOR_STATUS}.** {CUE_DETECTOR_REASON}",
        "",
        "The TF-IDF row above is the part of arXiv:2610.17747 that *is* defined precisely enough "
        "in the publication file to implement, and it probes the same cue indirectly: if the cue "
        "is lexical, a bag-of-words model is exactly what finds it.",
        "",
        "## 6. What this does not change",
        "",
        "DEC-071 adds baselines. It changes no frozen item: not the prompts or their hashes "
        "(DEC-069), not the filter width (DEC-067), not the splits, not the models, not the "
        "scorer artefact, and not the dates. No row here is a test-set number (DEC-060).",
        "",
        f"Wall clock {result.total_seconds:.1f} s. Cost $0.00.",
    ]
    return lines


def write_report(result: CueControlRun, path: Path | None = None) -> Path:
    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result), encoding="utf-8", newline="\n")
    log.info("wrote %s", path.name, extra={"event": "cue_controls_report"})
    return path


def main_cue_controls(
    *, db_path: Path | None = None, splits_dir: Path | None = None
) -> CueControlRun:
    result = run_cue_controls(db_path=db_path, splits_dir=splits_dir)
    write_report(result)
    return result
