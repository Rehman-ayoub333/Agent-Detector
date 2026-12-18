"""DEC-078: `llm_calls.arm`, its deterministic backfill, and the refusal that guards it.

The backfill must never guess. Attribution comes from the `experiments` table, which records one
row per finished arm run as `<ARM>:<dataset>:seed<N>`. Where that record does not determine the
arm, the row stays NULL and is reported — and `arm_costs` then refuses to price rather than
averaging an unattributed call into one arm or the other.

The case that forced this: A2 and A4 are both `claude-sonnet-5-5`, both under
`purpose = 'routerfit_arms'`, both over the same runs. Grouping cost by model averaged 200 calls
over 100 runs and reported the full-log strong arm at nearly twice its real per-run cost.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentdoctor.data import db
from agentdoctor.data.arm_backfill import backfill
from agentdoctor.router.run_router import AmbiguousArmCost, arm_costs
from helpers import seed_runs, toy_frame

RUN_IDS = ("routerfit_0000", "routerfit_0001")
CHEAP_MODEL = "openai/gpt-oss-20b"
STRONG_MODEL = "claude-sonnet-5-5"


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    seed_runs(connection, toy_frame(n_runs=2, n_steps=4, split="routerfit"))
    yield connection
    connection.close()


def _call(
    conn: sqlite3.Connection,
    call_id: str,
    run_id: str,
    model: str,
    usd: float,
    *,
    day: str = "2026-12-13",
    arm: str | None = None,
    purpose: str = "routerfit_arms",
) -> None:
    conn.execute(
        "INSERT INTO llm_calls (call_id, cache_key, provider, model, purpose, input_tokens, "
        "output_tokens, thinking_tokens, list_price_usd, billed_usd, free_tier, latency_ms, "
        "status, created_at, response_json, run_id, arm) "
        "VALUES (?,?,?,?,?,3000,400,0,?,?,0,5000,'ok',?,'',?,?)",
        (
            call_id,
            call_id,
            "groq" if model == CHEAP_MODEL else "anthropic",
            model,
            purpose,
            usd,
            usd,
            f"{day}T07:21:28Z",
            run_id,
            arm,
        ),
    )


def _experiment(conn: sqlite3.Connection, exp_id: str, day: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO experiments (exp_id, config_yaml, started_at, finished_at, "
        "paid_usd, notes) VALUES (?,'',?,?,0.0,'')",
        (exp_id, f"{day}T07:21:28Z", f"{day}T07:21:28Z"),
    )


def test_the_arm_column_exists_on_a_fresh_database(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(llm_calls)").fetchall()}
    assert "arm" in columns


def test_the_column_is_added_to_a_database_that_predates_it(tmp_path: Path) -> None:
    """The ledger is the one table that must never be recreated: it is the record of money."""
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE llm_calls (call_id TEXT PRIMARY KEY, cache_key TEXT UNIQUE, provider TEXT, "
        "model TEXT, purpose TEXT, run_id TEXT, seed INTEGER, input_tokens INTEGER, "
        "output_tokens INTEGER, thinking_tokens INTEGER, list_price_usd REAL, billed_usd REAL, "
        "free_tier INTEGER, latency_ms INTEGER, status TEXT, created_at TEXT, response_json TEXT)"
    )
    old.execute(
        "INSERT INTO llm_calls (call_id, model, purpose, list_price_usd, status) "
        "VALUES ('keep-me','m','promptdev',0.5,'ok')"
    )
    old.commit()
    old.close()

    migrated = db.connect(path)
    try:
        columns = {row["name"] for row in migrated.execute("PRAGMA table_info(llm_calls)")}
        assert "arm" in columns
        row = migrated.execute("SELECT call_id, arm FROM llm_calls").fetchone()
        assert row["call_id"] == "keep-me", "the existing ledger row must survive the migration"
        assert row["arm"] is None
    finally:
        migrated.close()


def test_a_single_candidate_group_is_attributed(conn: sqlite3.Connection) -> None:
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"c{i}", run_id, CHEAP_MODEL, 0.001)
    _experiment(conn, "A1:routerfit:seed0", "2026-12-13")
    conn.commit()

    report = backfill(conn)

    assert report.assigned == {"A1": 2}
    assert report.unattributed == 0
    arms = {row["arm"] for row in conn.execute("SELECT arm FROM llm_calls")}
    assert arms == {"A1"}


def test_two_arms_on_one_model_are_split_by_the_day_they_ran(conn: sqlite3.Connection) -> None:
    """The 18 Dec 2026 case: A2 on the 13th, A4 on the 18th, same model and purpose."""
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"a2-{i}", run_id, STRONG_MODEL, 0.006, day="2026-12-13")
        _call(conn, f"a4-{i}", run_id, STRONG_MODEL, 0.0057, day="2026-12-18")
    _experiment(conn, "A2:routerfit:seed0", "2026-12-13")
    _experiment(conn, "A4:routerfit:seed0", "2026-12-18")
    conn.commit()

    report = backfill(conn)

    assert report.assigned == {"A2": 2, "A4": 2}
    assert report.unattributed == 0
    by_arm = {
        row["call_id"]: row["arm"] for row in conn.execute("SELECT call_id, arm FROM llm_calls")
    }
    assert by_arm == {"a2-0": "A2", "a2-1": "A2", "a4-0": "A4", "a4-1": "A4"}


def test_two_arms_that_ran_on_the_same_day_stay_null(conn: sqlite3.Connection) -> None:
    """Overlapping dates do not determine the arm, so nothing is assigned rather than guessed."""
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"x{i}", run_id, STRONG_MODEL, 0.006, day="2026-12-13")
    _experiment(conn, "A2:routerfit:seed0", "2026-12-13")
    _experiment(conn, "A4:routerfit:seed0", "2026-12-13")
    conn.commit()

    report = backfill(conn)

    assert report.assigned == {}
    assert report.unattributed == 2
    assert "ran on the same day" in " ".join(report.unattributed_groups)
    assert all(row["arm"] is None for row in conn.execute("SELECT arm FROM llm_calls"))


def test_a_group_with_no_recorded_run_stays_null(conn: sqlite3.Connection) -> None:
    """No `experiments` row means no evidence; the pilot-era rows are exactly this case."""
    _call(conn, "p0", RUN_IDS[0], CHEAP_MODEL, 0.001, purpose="pilot")
    conn.commit()

    report = backfill(conn)

    assert report.unattributed == 1
    assert "no arm has a recorded run" in " ".join(report.unattributed_groups)


def test_a_dry_run_changes_nothing(conn: sqlite3.Connection) -> None:
    _call(conn, "c0", RUN_IDS[0], CHEAP_MODEL, 0.001)
    _experiment(conn, "A1:routerfit:seed0", "2026-12-13")
    conn.commit()

    report = backfill(conn, dry_run=True)

    assert report.assigned == {"A1": 1}
    assert conn.execute("SELECT arm FROM llm_calls").fetchone()["arm"] is None


def test_arm_costs_prices_a1_against_a2_and_ignores_a4(conn: sqlite3.Connection) -> None:
    """The headroom table is full-log vs full-log; A4's presence must not move either figure."""
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"c{i}", run_id, CHEAP_MODEL, 0.001, arm="A1")
        _call(conn, f"s{i}", run_id, STRONG_MODEL, 0.006, arm="A2")
    conn.commit()
    before = arm_costs(conn, RUN_IDS)

    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"f{i}", run_id, STRONG_MODEL, 0.0057, arm="A4", day="2026-12-18")
    conn.commit()
    after = arm_costs(conn, RUN_IDS)

    assert before.cheap_usd == pytest.approx(0.001)
    assert before.strong_usd == pytest.approx(0.006)
    assert after == before, "A4 on the same model and purpose must not change A2's cost"


def test_arm_costs_refuses_when_a_call_is_unattributed(conn: sqlite3.Connection) -> None:
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"c{i}", run_id, CHEAP_MODEL, 0.001, arm="A1")
        _call(conn, f"s{i}", run_id, STRONG_MODEL, 0.006, arm="A2")
    _call(conn, "orphan", RUN_IDS[0], STRONG_MODEL, 0.006, arm=None)
    conn.commit()

    with pytest.raises(AmbiguousArmCost, match="no `arm` recorded"):
        arm_costs(conn, RUN_IDS)
