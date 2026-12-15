"""DEC-072 tests: the `leak_marker` flag and the leak-free subset.

The properties pinned here are the ones that decide whether the "leak-free" column means what it
says:

* the flag reads **text only** — never a label — which is what makes it legal on the test sets;
* it fires on `False` as well as `True`, because a `False` flag leaks by elimination;
* an unscanned run (`NULL`) is **not** clean, which is the whole point of the three-state column;
* the counts are per run, not per step.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentdoctor.data import db
from agentdoctor.data.leak_scan import (
    LEAK_MARKERS,
    SplitLeakCount,
    clean_run_ids,
    count_split,
    marked_steps,
    run_has_leak_marker,
    store_flags,
)
from agentdoctor.schema import Label, Meta, Run, Step, Task


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    db.add_missing_columns(connection)
    yield connection
    connection.close()


def _run(run_id: str, texts: list[str], *, framework: str = "debate") -> Run:
    """A minimal run. `n_steps`, `n_agents` and `is_multi_agent` are computed properties on the
    model, not fields, and `extra="forbid"` rejects them, so they are not passed here."""
    return Run(
        run_id=run_id,
        source="who_when_pro",
        task=Task(question="q"),
        agents=["agent_0"],
        steps=[
            Step(idx=i, agent="agent_0", content=text, kind="message")
            for i, text in enumerate(texts, start=1)
        ],
        label=Label(agent="agent_0", step=1, step_valid=True),
        meta=Meta(framework=framework, benchmark="gpqa"),
    )


def _seed(conn: sqlite3.Connection, runs: list[Run]) -> None:
    conn.executemany(
        "INSERT OR IGNORE INTO runs (run_id, source, framework, n_steps, n_agents, "
        "is_multi_agent, agents_json) VALUES (?,?,?,?,?,?,?)",
        [(r.run_id, r.source, r.meta.framework, r.n_steps, 1, 0, "[]") for r in runs],
    )
    conn.commit()


# --------------------------------------------------------------------------- the flag


def test_the_flag_fires_on_the_harness_markers() -> None:
    assert run_has_leak_marker(_run("a", ["plain text", "'is_injected': True"]))
    assert run_has_leak_marker(_run("b", ["'is_replayed': False"]))


def test_the_flag_fires_on_false_too() -> None:
    """A `False` flag still leaks by elimination: one agent per trace is injected."""
    assert run_has_leak_marker(_run("a", ["'is_injected': False"]))


def test_a_clean_run_is_not_flagged() -> None:
    assert not run_has_leak_marker(_run("a", ["Observation: nothing happens.", "Action: look"]))


def test_the_flag_reads_no_label() -> None:
    """Same text, different labels, same answer. If this ever diverges the flag reads a label."""
    first = _run("a", ["'is_injected': True", "clean"])
    second = _run("a", ["'is_injected': True", "clean"])
    second.label = Label(agent="agent_0", step=2, step_valid=True)
    assert run_has_leak_marker(first) == run_has_leak_marker(second)


def test_markers_are_both_halves_of_the_pair() -> None:
    assert set(LEAK_MARKERS) == {"is_injected", "is_replayed"}


def test_marked_steps_reports_indices() -> None:
    run = _run("a", ["clean", "'is_injected': True", "clean", "'is_replayed': True"])
    assert marked_steps(run) == [2, 4]


# --------------------------------------------------------------------------- counting


def test_counts_are_per_run_not_per_step() -> None:
    """A run with three marked steps is one marked run."""
    runs = [
        _run("a", ["'is_injected': True"] * 3),
        _run("b", ["clean", "clean"]),
    ]
    count = count_split(runs, "val")

    assert count.n_runs == 2
    assert count.n_marked == 1
    assert count.n_clean == 1
    assert count.share == pytest.approx(0.5)


def test_counts_break_down_by_framework() -> None:
    runs = [
        _run("a", ["'is_injected': True"], framework="debate"),
        _run("b", ["'is_injected': True"], framework="dylan"),
        _run("c", ["clean"], framework="mathchat"),
    ]
    count = count_split(runs, "train")
    assert count.frameworks == {"debate": 1, "dylan": 1}


def test_an_empty_set_has_a_zero_share_rather_than_dividing_by_zero() -> None:
    empty = SplitLeakCount(set_name="testA", n_runs=0)
    assert empty.share == 0.0
    assert empty.n_clean == 0


# --------------------------------------------------------------------------- storage


def test_flags_round_trip_through_the_database(conn: sqlite3.Connection) -> None:
    runs = [_run("marked", ["'is_injected': True"]), _run("clean", ["ordinary"])]
    _seed(conn, runs)

    assert store_flags(conn, runs) == 1
    assert clean_run_ids(conn) == {"clean"}


def test_an_unscanned_run_is_not_clean(conn: sqlite3.Connection) -> None:
    """NULL means "not scanned". Treating that as clean is the mistake this column prevents."""
    runs = [_run("scanned", ["ordinary"]), _run("never_scanned", ["ordinary"])]
    _seed(conn, runs)
    store_flags(conn, [runs[0]])

    assert clean_run_ids(conn) == {"scanned"}
    row = conn.execute(
        "SELECT leak_marker FROM runs WHERE run_id = 'never_scanned'"
    ).fetchone()
    assert row["leak_marker"] is None


def test_storing_twice_is_idempotent(conn: sqlite3.Connection) -> None:
    runs = [_run("marked", ["'is_injected': True"])]
    _seed(conn, runs)
    store_flags(conn, runs)
    store_flags(conn, runs)

    rows = conn.execute("SELECT leak_marker FROM runs WHERE run_id = 'marked'").fetchall()
    assert len(rows) == 1 and rows[0]["leak_marker"] == 1


def test_the_column_exists_after_migration(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
    assert "leak_marker" in columns


# --------------------------------------------------------------------------- the report wiring


def test_the_report_prints_both_columns_and_says_when_they_are_identical() -> None:
    from agentdoctor.baselines.cue_controls import always_last_rankings
    from agentdoctor.baselines.run_cue_controls import (
        CLEAN_SUFFIX,
        ROW_ORDER,
        CueControlRun,
        render_report,
    )
    from agentdoctor.scorer.evaluate import evaluate_ranking
    from helpers import toy_frame

    frame = toy_frame(n_runs=8, n_steps=5, split="val")
    metrics = evaluate_ranking(always_last_rankings(frame), dataset="val", resamples=100)
    result = CueControlRun(
        rows={row: {"val": metrics, f"val{CLEAN_SUFFIX}": metrics} for row in ROW_ORDER},
        n_runs={"val": 8, f"val{CLEAN_SUFFIX}": 8, "routerfit": 0},
        prior=0.975,
    )
    text = render_report(result)

    assert "recall@1 (leak-free)" in text
    assert "DEC-072" in text
    assert "identical by construction" in text, "a set with no marker must say so"
