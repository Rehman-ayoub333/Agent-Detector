"""`agentdoctor data build`: parse both datasets into SQLite (Milestone 1 task 4).

Tasks 5 and 6 extend this command with GAIA-overlap removal and the grouped splits; the build
then regenerates `reports/week1_checks.md` so every data number lives in one report.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentdoctor.data import db
from agentdoctor.data.parse_who_when import parse_who_when
from agentdoctor.data.parse_wwp import parse_wwp
from agentdoctor.logging_setup import get_logger
from agentdoctor.schema import Run

log = get_logger("data.build")

EXPECTED_WHO_WHEN_RUNS = 184


@dataclass
class SourceStats:
    """Parse outcome for one dataset."""

    source: str
    n_read: int = 0
    n_parsed: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)
    n_multi_agent: int = 0
    n_step_label_invalid: int = 0
    step_label_invalid_ids: list[str] = field(default_factory=list)
    n_label_agent_silent: int = 0
    label_agent_silent_ids: list[str] = field(default_factory=list)
    label_routes: Counter = field(default_factory=Counter)
    steps: int = 0

    @property
    def n_failed(self) -> int:
        return len(self.failures)

    @property
    def failure_rate(self) -> float:
        return self.n_failed / self.n_read if self.n_read else 0.0


@dataclass
class BuildStats:
    """Everything `data build` learned, for the report."""

    per_source: dict[str, SourceStats] = field(default_factory=dict)
    duplicate_run_ids: list[str] = field(default_factory=list)
    overlap: Any | None = None  # OverlapResult, filled by task 5
    splits: Any | None = None  # SplitResult, filled by task 6

    @property
    def n_runs(self) -> int:
        return sum(stats.n_parsed for stats in self.per_source.values())

    @property
    def n_failed(self) -> int:
        return sum(stats.n_failed for stats in self.per_source.values())


def _record(stats: SourceStats, run: Run) -> None:
    stats.n_parsed += 1
    stats.steps += run.n_steps
    stats.label_routes[run.meta.label_route or "<none>"] += 1
    if run.is_multi_agent:
        stats.n_multi_agent += 1
    if not run.label.step_valid:
        stats.n_step_label_invalid += 1
        if len(stats.step_label_invalid_ids) < 20:
            stats.step_label_invalid_ids.append(run.run_id)
    if run.label.agent is not None:
        speakers = {step.agent.casefold() for step in run.steps if step.agent}
        if run.label.agent.casefold() not in speakers:
            stats.n_label_agent_silent += 1
            if len(stats.label_agent_silent_ids) < 20:
                stats.label_agent_silent_ids.append(run.run_id)


def _safe_parse(
    source: str, iterator: Any, stats: BuildStats, seen: set[str]
) -> Iterator[Run]:
    """Yield parsed runs while recording stats.

    A generator rather than a list: 6,257 Who&When Pro runs held as objects at once would be a
    large chunk of an 8 GB machine, and `write_runs` batches anyway. A failure on one row is
    recorded and skipped instead of aborting the whole build.
    """
    source_stats = SourceStats(source=source)
    stats.per_source[source] = source_stats
    iterator = iter(iterator)

    while True:
        try:
            run = next(iterator)
        except StopIteration:
            break
        except Exception as exc:
            source_stats.n_read += 1
            source_stats.failures.append(
                (f"<row {source_stats.n_read}>", f"{type(exc).__name__}: {exc}")
            )
            continue
        source_stats.n_read += 1
        if run.run_id in seen:
            stats.duplicate_run_ids.append(run.run_id)
        seen.add(run.run_id)
        _record(source_stats, run)
        yield run


def build_all(
    *,
    seed: int = 42,
    db_path: Path | None = None,
    who_when_dir: Path | None = None,
    wwp_path: Path | None = None,
    limit: int | None = None,
    write_report: bool = True,
    remove_overlap: bool = True,
    make_splits: bool = True,
    splits_dir: Path | None = None,
) -> BuildStats:
    """Parse both datasets into SQLite, remove the GAIA overlap, and report what happened."""
    stats = BuildStats()
    seen: set[str] = set()

    with db.open_db(db_path) as conn:
        db.write_runs(
            conn,
            _safe_parse(
                "who_when", parse_who_when(directory=who_when_dir, limit=limit), stats, seen
            ),
        )
        db.write_runs(
            conn,
            _safe_parse("who_when_pro", parse_wwp(wwp_path, limit=limit), stats, seen),
        )

        if remove_overlap:
            from agentdoctor.data.overlap import remove_overlap as run_overlap

            stats.overlap = run_overlap(conn)

        if make_splits:
            from agentdoctor.data.splits import build_splits

            m_after = stats.overlap.m_after if stats.overlap is not None else None
            stats.splits = build_splits(
                conn, seed=seed, m_after_overlap=m_after, directory=splits_dir
            )

        print_build_summary(stats, conn)

    if write_report:
        from agentdoctor.data.checks import run_checks

        run_checks(build=stats, overlap=stats.overlap, splits=stats.splits)

    return stats


def print_build_summary(stats: BuildStats, conn: sqlite3.Connection | None = None) -> None:
    print("\n=== DATA BUILD ===")
    for source, source_stats in stats.per_source.items():
        print(
            f"{source:14s} read {source_stats.n_read:5d}  parsed {source_stats.n_parsed:5d}  "
            f"failed {source_stats.n_failed:3d} ({source_stats.failure_rate:.2%})  "
            f"steps {source_stats.steps:6d}  multi-agent {source_stats.n_multi_agent:5d}  "
            f"invalid step label {source_stats.n_step_label_invalid:3d}"
        )
    if stats.duplicate_run_ids:
        print(f"DUPLICATE run_ids: {stats.duplicate_run_ids[:10]}")
    if stats.overlap is not None:
        result = stats.overlap
        print(
            f"\nGAIA overlap   : excluded {result.n_excluded} runs {result.band_counts}; "
            f"{result.n_review} pair(s) need manual review"
        )
        print(f"M              : {result.m_before} -> {result.m_after} (after overlap removal)")
    if stats.splits is not None:
        print(f"\nsplit sizes    : {stats.splits.sizes()}")
        print(f"Test B rule    : {stats.splits.dec021_case}")
        if stats.splits.shortfalls:
            print(f"SHORTFALLS     : {stats.splits.shortfalls}")
    if conn is not None:
        print(f"rows in db     : {len(db.run_ids(conn))}")
        print(f"by split       : {db.counts_by(conn, 'split')}")


def render_build_section(stats: BuildStats) -> list[str]:
    """The `## 5. Parsing and database build` section of `reports/week1_checks.md`."""
    out: list[str] = []
    add = out.append

    add("## 5. Parsing and database build")
    add("")
    add("`agentdoctor data build` parses both datasets into the common step schema (03 §3.7).")
    add("")
    add("| source | rows read | parsed | parse failures | failure rate | steps | multi-agent |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for source, source_stats in stats.per_source.items():
        add(
            f"| {source} | {source_stats.n_read} | {source_stats.n_parsed} | "
            f"{source_stats.n_failed} | {source_stats.failure_rate:.2%} | "
            f"{source_stats.steps} | {source_stats.n_multi_agent} |"
        )
    add("")

    who_when = stats.per_source.get("who_when")
    if who_when:
        matches = who_when.n_parsed == EXPECTED_WHO_WHEN_RUNS
        add(
            f"- Who&When: **{who_when.n_parsed}** runs loaded, expected "
            f"{EXPECTED_WHO_WHEN_RUNS} → **{matches}**"
        )
    wwp = stats.per_source.get("who_when_pro")
    if wwp:
        add(f"- Who&When Pro text: **{wwp.n_parsed}** runs loaded")
    add(f"- duplicate `run_id`s across sources: **{len(stats.duplicate_run_ids)}**")
    add("")

    if stats.n_failed:
        add(f"⚠️ **{stats.n_failed} parse failures.** First ones:")
        add("")
        for source_stats in stats.per_source.values():
            for run_id, error in source_stats.failures[:10]:
                add(f"- `{source_stats.source}` / `{run_id}`: {error}")
        add("")
    else:
        add("**Parse failures: 0.** Every row in both datasets validates against the schema.")
        add("")

    add("### 5.1 Step labels that cannot be scored (DEC-053)")
    add("")
    add("| source | runs with `step_valid = 0` | share | examples |")
    add("|---|---:|---:|---|")
    for source, source_stats in stats.per_source.items():
        share = source_stats.n_step_label_invalid / max(source_stats.n_parsed, 1)
        examples = ", ".join(f"`{rid}`" for rid in source_stats.step_label_invalid_ids[:4]) or "—"
        add(f"| {source} | {source_stats.n_step_label_invalid} | {share:.2%} | {examples} |")
    add("")
    add(
        "These runs stay in the database. Who&When ones stay in Test A and count as wrong for "
        "every system; Who&When Pro ones are excluded from scorer training and Test B sampling."
    )
    add("")

    add("### 5.2 Does the labelled agent actually speak in the trace?")
    add("")
    add("| source | labelled runs | label agent never speaks | share |")
    add("|---|---:|---:|---:|")
    for source, source_stats in stats.per_source.items():
        labelled = source_stats.n_multi_agent
        share = source_stats.n_label_agent_silent / labelled if labelled else 0.0
        add(
            f"| {source} | {labelled} | {source_stats.n_label_agent_silent} | {share:.2%} |"
        )
    add("")
    add(
        "On Who&When this is 0 by construction (week-1 checks §3.4). Where Who&When Pro names an "
        "agent whose turns the trajectory does not show, the parser still declares the agent on "
        "the run, so agent accuracy stays scoreable; the count is reported here because such a "
        "run cannot be attributed from its own log."
    )
    add("")

    add("### 5.3 Label-resolution route per source")
    add("")
    add("| source | route | runs |")
    add("|---|---|---:|")
    for source, source_stats in stats.per_source.items():
        for route, count in source_stats.label_routes.most_common():
            add(f"| {source} | `{route}` | {count} |")
    add("")
    return out
