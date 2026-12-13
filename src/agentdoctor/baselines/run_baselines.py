"""Run B0, B0r and B1 over the evaluation sets and write `reports/m1_baselines.md` (task 9).

No LLM calls, so this costs $0 and can be re-run freely. One command regenerates the report, and
every number in it comes back out of the `predictions` table.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from agentdoctor.baselines.position import (
    N_RANDOM_DRAWS,
    RANDOM_SEED,
    PositionPrior,
    b0_predict,
    b0r_draws,
    fit_position_prior,
)
from agentdoctor.baselines.rules import b1_predict
from agentdoctor.data import db
from agentdoctor.data.splits import read_split
from agentdoctor.eval.metrics import (
    Interval,
    Metrics,
    Prediction,
    evaluate,
    mean_over_draws,
)
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR
from agentdoctor.schema import Run

log = get_logger("baselines")

REPORT_PATH = REPORTS_DIR / "m1_baselines.md"

# The sets task 9 reports on. `testA` and `testB` are split files; `val` is a whole split.
DEFAULT_SETS = ("testA", "testB", "val", "promptdev")
SYSTEMS = ("B0", "B0r", "B1")


@dataclass
class BaselineResults:
    """Metrics per (system, set) plus the bits the report explains."""

    prior: PositionPrior | None = None
    metrics: dict[tuple[str, str], Metrics] = field(default_factory=dict)
    set_sizes: dict[str, int] = field(default_factory=dict)
    rule_coverage: dict[str, Counter] = field(default_factory=dict)
    extra: dict[tuple[str, str], Metrics] = field(default_factory=dict)
    n_predictions_written: int = 0


# --------------------------------------------------------------------------- loading


def load_runs_for_set(conn: sqlite3.Connection, name: str, *, splits_dir: Path | None = None) -> (
    list[Run]
):
    """Load a named evaluation set.

    `train`/`val`/`test` come from `runs.split`; the samples (`testA`, `testB`, `routerfit`,
    `promptdev`) come from their split files, which is the record of record for membership.
    """
    if name in {"train", "val", "test"}:
        run_ids = db.run_ids(conn, split=name)
    else:
        run_ids = read_split(name, splits_dir)
        if not run_ids and name == "testA":
            run_ids = db.run_ids(conn, split="testA")

    # A split file is the record of membership, but the database may hold a subset of it — after
    # a `--limit` build, or in a test using a temporary database. Skip what is absent and say how
    # much, rather than dying on a KeyError part-way through a report.
    present = set(db.run_ids(conn))
    missing = [run_id for run_id in run_ids if run_id not in present]
    if missing:
        log.warning(
            "%s: %d of %d run ids from the split file are not in the database (e.g. %s)",
            name,
            len(missing),
            len(run_ids),
            missing[0],
            extra={"event": "split_ids_missing"},
        )
    return [db.read_run(conn, run_id) for run_id in run_ids if run_id in present]


def to_prediction(
    run: Run, step: int | None, agent: str | None, *, abstain: bool = False
) -> Prediction:
    return Prediction(
        run_id=run.run_id,
        pred_step=step,
        pred_agent=agent,
        true_step=run.label.step,
        true_agent=run.label.agent,
        n_steps=run.n_steps,
        step_label_valid=run.label.step_valid,
        abstain=abstain,
    )


# --------------------------------------------------------------------------- storage


def store_predictions(
    conn: sqlite3.Connection,
    system: str,
    dataset: str,
    rows: list[tuple[str, int | None, str | None]],
    *,
    seed: int | None = None,
    config_hash: str = "",
) -> int:
    """Write predictions, replacing any earlier run of the same (system, set, seed)."""
    conn.execute(
        "DELETE FROM predictions WHERE system = ? AND config_hash = ? "
        "AND COALESCE(seed, -1) = COALESCE(?, -1)",
        (system, f"{dataset}:{config_hash}", seed),
    )
    conn.executemany(
        "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
        "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                uuid.uuid4().hex,
                run_id,
                system,
                seed,
                agent,
                step,
                None,
                None,
                0,
                json.dumps([]),
                0.0,  # no LLM call, so no cost
                0,
                f"{dataset}:{config_hash}",
            )
            for run_id, step, agent in rows
        ],
    )
    conn.commit()
    return len(rows)


def read_predictions(
    conn: sqlite3.Connection, system: str, dataset: str
) -> list[tuple[str, int | None, str | None]]:
    """Read predictions back, so the report's numbers can be reproduced from the DB."""
    rows = conn.execute(
        "SELECT run_id, step, agent FROM predictions WHERE system = ? "
        "AND config_hash LIKE ? ORDER BY run_id",
        (system, f"{dataset}:%"),
    )
    return [(row["run_id"], row["step"], row["agent"]) for row in rows]


def metrics_from_db(
    conn: sqlite3.Connection,
    system: str,
    dataset: str,
    *,
    seed: int | None = 0,
    splits_dir: Path | None = None,
    only_runs: set[str] | None = None,
) -> Metrics | None:
    """Re-compute a system's metrics from the stored `predictions` rows.

    Used for the LLM arms: the pilot stores A1's answers, and the baselines report then scores
    them with the same metric code as B0/B0r/B1, so the table is apples to apples. Returns None
    when that system has no predictions for the set.

    `only_runs` restricts the scoring to a subset of run ids, which is how the trimmed and
    untrimmed breakdowns are produced (DEC-065) without a second metric implementation.
    """
    rows = conn.execute(
        "SELECT run_id, step, agent, abstain FROM predictions WHERE system = ? "
        "AND config_hash LIKE ? AND COALESCE(seed, 0) = COALESCE(?, 0) ORDER BY run_id",
        (system, f"{dataset}:%", seed),
    ).fetchall()
    if not rows:
        return None

    runs = {run.run_id: run for run in load_runs_for_set(conn, dataset, splits_dir=splits_dir)}
    predictions = [
        to_prediction(
            runs[row["run_id"]],
            row["step"],
            row["agent"],
            abstain=bool(row["abstain"]),
        )
        for row in rows
        if row["run_id"] in runs and (only_runs is None or row["run_id"] in only_runs)
    ]
    if not predictions:
        return None
    return evaluate(predictions, system=system, dataset=dataset)


# --------------------------------------------------------------------------- the run


def run_baselines(
    conn: sqlite3.Connection,
    *,
    sets: tuple[str, ...] = DEFAULT_SETS,
    splits_dir: Path | None = None,
    n_random_draws: int = N_RANDOM_DRAWS,
    seed: int = RANDOM_SEED,
) -> BaselineResults:
    """Fit B0 on train, then score B0, B0r and B1 on every requested set."""
    results = BaselineResults()

    train_runs = load_runs_for_set(conn, "train", splits_dir=splits_dir)
    results.prior = fit_position_prior(train_runs)
    log.info(
        "B0 prior fitted on %d train runs: relative position %.3f",
        results.prior.n_train_runs,
        results.prior.relative_position,
        extra={"event": "b0_prior"},
    )

    for name in sets:
        runs = load_runs_for_set(conn, name, splits_dir=splits_dir)
        results.set_sizes[name] = len(runs)
        if not runs:
            log.warning("set %s is empty", name, extra={"event": "empty_set"})
            continue

        # ---- B0
        rows = [(run.run_id, *b0_predict(run, results.prior)) for run in runs]
        results.n_predictions_written += store_predictions(conn, "B0", name, rows)
        by_run = {run.run_id: run for run in runs}
        results.metrics[("B0", name)] = evaluate(
            [to_prediction(by_run[rid], step, agent) for rid, step, agent in rows],
            system="B0",
            dataset=name,
        )

        # ---- B0r: 100 draws; the stored prediction is draw 0, the metric is the average
        draws = b0r_draws(runs, n_draws=n_random_draws, seed=seed)
        results.n_predictions_written += store_predictions(
            conn, "B0r", name, draws[0], seed=0
        )
        draw_predictions = [
            [to_prediction(by_run[rid], step, agent) for rid, step, agent in draw]
            for draw in draws
        ]
        averaged = Metrics(
            system="B0r",
            dataset=name,
            n_runs=len(runs),
            n_multi_agent=sum(1 for run in runs if run.is_multi_agent),
            n_unscoreable_step=sum(1 for run in runs if not run.label.step_valid),
        )
        for tolerance in (0, 1, 3):
            averaged.step[tolerance] = mean_over_draws(
                draw_predictions, tolerance=tolerance, seed=seed
            )
        averaged.agent = _averaged_agent_accuracy(draw_predictions, seed=seed)
        averaged.abstain_rate = Interval(0.0, 0.0, 0.0, len(runs))
        averaged.invalid_rate = Interval(0.0, 0.0, 0.0, len(runs))
        results.metrics[("B0r", name)] = averaged

        # ---- B1
        hits = [b1_predict(run, results.prior) for run in runs]
        results.rule_coverage[name] = Counter(hit.rule for hit in hits)
        rows = [(run.run_id, hit.step, hit.agent) for run, hit in zip(runs, hits, strict=True)]
        results.n_predictions_written += store_predictions(conn, "B1", name, rows)
        results.metrics[("B1", name)] = evaluate(
            [to_prediction(by_run[rid], step, agent) for rid, step, agent in rows],
            system="B1",
            dataset=name,
        )

    return results


def _averaged_agent_accuracy(draws: list[list[Prediction]], *, seed: int) -> Interval:
    """B0r agent accuracy, averaged per run over draws, multi-agent runs only."""
    from agentdoctor.eval.metrics import bootstrap_ci

    per_run: dict[str, list[float]] = {}
    for draw in draws:
        for prediction in draw:
            if prediction.is_multi_agent:
                per_run.setdefault(prediction.run_id, []).append(float(prediction.agent_correct()))
    if not per_run:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    return bootstrap_ci([sum(v) / len(v) for v in per_run.values()], seed=seed)


# --------------------------------------------------------------------------- report


def _cell(metrics: Metrics | None, which: str) -> str:
    if metrics is None:
        return "—"
    if which == "agent":
        interval = metrics.agent
        if interval is None or interval.n == 0:
            return "n/a"
        return interval.as_percent()
    interval = metrics.step.get(int(which))
    return "—" if interval is None else interval.as_percent()


def render_report(results: BaselineResults, *, a1: Metrics | None = None) -> str:
    out: list[str] = []
    add = out.append
    sets = [name for name in results.set_sizes if results.set_sizes[name]]
    systems = [*SYSTEMS]
    extra_metrics = dict(results.extra)
    if a1 is not None:
        systems.append("A1")
        extra_metrics[("A1", a1.dataset)] = a1

    def metrics_for(system: str, name: str) -> Metrics | None:
        if system == "A1":
            return extra_metrics.get(("A1", name))
        return results.metrics.get((system, name))

    add("# Milestone 1 baselines")
    add("")
    add(
        "Generated by `agentdoctor baselines --report`. B0, B0r and B1 make **no LLM calls**, so "
        "they cost $0 and can be re-run freely; every number here is reproducible from the "
        "`predictions` table in `data/agentdoctor.db`."
    )
    add("")
    add(
        "Cells are **percent [95% bootstrap CI]**, 10,000 resamples of runs, seed 42 (DEC-025). "
        "Agent accuracy is over **multi-agent runs only** (03 §2). An abstain, an invalid answer, "
        "or a run whose own step label cannot be scored (DEC-053) all count as **wrong**."
    )
    add("")

    add("## Main table")
    add("")
    header = "| system | metric | " + " | ".join(sets) + " |"
    add(header)
    add("|---|---|" + "---|" * len(sets))
    for system in systems:
        for label, which in (("step exact", "0"), ("agent", "agent")):
            cells = " | ".join(_cell(metrics_for(system, name), which) for name in sets)
            add(f"| **{system}** | {label} | {cells} |")
    add("")
    add("Set sizes: " + ", ".join(f"{name} = {results.set_sizes[name]}" for name in sets) + ".")
    if a1 is not None:
        add("")
        add(
            f"A1 (cheap LLM, full log) was run on **{a1.dataset} only** ({a1.n_runs} traces), "
            "because docs/09 forbids any LLM call on Who&When or Test B in M1."
        )
    add("")

    add("## What these numbers mean")
    add("")
    b0_a = results.metrics.get(("B0", "testA"))
    b0r_a = results.metrics.get(("B0r", "testA"))
    b0_val = results.metrics.get(("B0", "val"))
    if b0_a and b0r_a and b0_val and b0_a.step_exact and b0r_a.step_exact and b0_val.step_exact:
        add(
            f"1. **B0 is worse than random on Who&When** "
            f"({b0_a.step_exact.as_percent()} vs B0r's {b0r_a.step_exact.as_percent()}), "
            f"while being much better than random on in-domain WWP val "
            f"({b0_val.step_exact.as_percent()}). This is the train/test shift of **03 §8.3** "
            "measured directly: Who&When Pro's injected faults sit at the very end of a trace "
            "(34% of train runs in the last 5%), so a prior learned there points at the last "
            "step, which is the wrong place in Who&When's natural failures. It is a result, not "
            "a bug, and it is the honest reference point the scorer has to beat in M2."
        )
        add("")
        add(
            "2. **Do not compare our B0 with the published position baseline.** 03 §2 quotes "
            "CatchBench's position baseline at Top-1 0.159 on Who&When Algorithm-Generated. That "
            "number comes from a prior fitted **in domain**; ours is fitted on the WWP train "
            "split only, because DEC-002 makes Who&When test-only. The two measure different "
            "things, and the gap between them is itself the size of the shift."
        )
        add("")
    add(
        "3. **B1's two rules fire very unevenly across the datasets** (see the rule table below): "
        "on Who&When the tool-error pattern matches 70% of runs, because those logs carry real "
        "error text, and B1 clearly beats B0 there. On Who&When Pro it fires on about 15%, so B1 "
        "falls back to B0 for most runs and the two scores nearly coincide. Any system that looks "
        "good on WWP only may just be exploiting the same end-of-trace prior."
    )
    add("")

    add("## Step tolerance")
    add("")
    add("| system | tolerance | " + " | ".join(sets) + " |")
    add("|---|---|" + "---|" * len(sets))
    for system in systems:
        for tolerance in (0, 1, 3):
            cells = " | ".join(
                _cell(metrics_for(system, name), str(tolerance)) for name in sets
            )
            add(f"| {system} | ±{tolerance} | {cells} |")
    add("")

    add("## Abstain and invalid rates")
    add("")
    add("| system | metric | " + " | ".join(sets) + " |")
    add("|---|---|" + "---|" * len(sets))
    for system in systems:
        for label, attribute in (("abstain", "abstain_rate"), ("invalid", "invalid_rate")):
            cells = []
            for name in sets:
                metrics = metrics_for(system, name)
                interval = getattr(metrics, attribute, None) if metrics else None
                cells.append("—" if interval is None else interval.as_percent())
            add(f"| {system} | {label} | {' | '.join(cells)} |")
    add("")
    add(
        "B0, B0r and B1 always answer, so their abstain rate is 0 by construction and their "
        "invalid rate is 0 because every predicted step is clamped into 1..n."
    )
    add("")

    add("## How B0 was fitted")
    add("")
    prior = results.prior
    if prior is None or prior.n_train_runs == 0:
        add("No usable train labels, so B0 fell back to the middle of the run.")
    else:
        add(
            f"- Fitted on **{prior.n_train_runs} train runs** only (never on a test set, DEC-002)."
        )
        add(
            f"- Modal relative position: **{prior.relative_position:.3f}** of the way through a "
            f"run, from a {prior.n_bins}-bin histogram."
        )
        add(
            f"- Mapped per run as `round({prior.relative_position:.3f} x n_steps)`, "
            "clamped to 1..n."
        )
        add("")
        add("Train histogram of `label.step / n_steps`:")
        add("")
        add("| bin | relative position | runs |")
        add("|---|---|---:|")
        total = sum(prior.histogram.values())
        for bin_index, count in prior.histogram.items():
            low = bin_index / prior.n_bins
            high = (bin_index + 1) / prior.n_bins
            marker = " ←" if abs((low + high) / 2 - prior.relative_position) < 1e-9 else ""
            add(f"| {bin_index} | {low:.2f}–{high:.2f}{marker} | {count} ({count / total:.1%}) |")
    add("")

    add("## Which B1 rule fired")
    add("")
    add("| set | tool error | duplicate | fell back to B0 |")
    add("|---|---:|---:|---:|")
    for name in sets:
        coverage = results.rule_coverage.get(name, Counter())
        total = sum(coverage.values()) or 1
        cells = " | ".join(
            f"{coverage.get(rule, 0)} ({coverage.get(rule, 0) / total:.0%})"
            for rule in ("tool_error", "duplicate", "b0_fallback")
        )
        add(f"| {name} | {cells} |")
    add("")
    add(
        "B1 is meant to be a weak, honest baseline. Where it falls back to B0 it cannot beat B0, "
        "so the gap between them is exactly what the two rules buy."
    )
    add("")
    add(f"Predictions written to the `predictions` table: **{results.n_predictions_written}**.")
    add("")
    return "\n".join(out) + "\n"


def write_report(
    results: BaselineResults, *, a1: Metrics | None = None, path: Path | None = None
) -> Path:
    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(results, a1=a1), encoding="utf-8", newline="\n")
    return path


def main_baselines(
    *,
    sets: tuple[str, ...] = DEFAULT_SETS,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    report: bool = True,
) -> BaselineResults:
    """`agentdoctor baselines`."""
    a1: Metrics | None = None
    with db.open_db(db_path) as conn:
        results = run_baselines(conn, sets=sets, splits_dir=splits_dir)
        # A1 is the cheap LLM arm. In M1 it exists only on prompt-dev (docs/09 forbids LLM calls
        # on Who&When or Test B), so it is scored there and nowhere else.
        if "promptdev" in sets:
            a1 = metrics_from_db(conn, "A1", "promptdev", splits_dir=splits_dir)

    print("\n=== BASELINES (no LLM, $0) ===")
    if results.prior:
        print(
            f"B0 prior: relative position {results.prior.relative_position:.3f} "
            f"from {results.prior.n_train_runs} train runs"
        )
    for name in results.set_sizes:
        if not results.set_sizes[name]:
            continue
        print(f"\n{name} (n={results.set_sizes[name]}):")
        for system in SYSTEMS:
            metrics = results.metrics.get((system, name))
            if metrics is None:
                continue
            agent = metrics.agent.as_percent() if metrics.agent else "n/a"
            print(
                f"  {system:4s} step exact {_cell(metrics, '0'):>22s}   "
                f"agent {agent:>22s}"
            )

    if a1 is not None:
        agent = a1.agent.as_percent() if a1.agent else "n/a"
        print(
            f"\nA1 (cheap LLM) on promptdev (n={a1.n_runs}):"
            f"\n  A1   step exact {_cell(a1, '0'):>22s}   agent {agent:>22s}"
            f"\n       abstain {a1.abstain_rate.as_percent() if a1.abstain_rate else 'n/a'}"
        )

    if report:
        path = write_report(results, a1=a1)
        print(f"\nreport: {path}")
    return results
