"""The headroom table must not price one arm with another arm's calls.

`llm_calls` records the model, not the arm. That was unambiguous while each role mapped to exactly
one arm that had run, and it stopped being so on 18 Dec 2026, when A4 completed on the calibration
set: A2 and A4 are both `claude-sonnet-5-5`, both under `purpose = 'routerfit_arms'`, and both on
the same `run_id`s. `arm_costs` groups by model, so it would have averaged 200 calls over 100 runs
and reported the full-log strong arm as costing nearly twice what it does — silently, into a table
the README and the paper both quote.

These tests pin the guard. The first proves the honest case still prices; the rest prove the
ambiguous cases refuse instead of guessing.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentdoctor.data import db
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


def _call(conn: sqlite3.Connection, call_id: str, run_id: str, model: str, usd: float) -> None:
    conn.execute(
        "INSERT INTO llm_calls (call_id, cache_key, provider, model, purpose, input_tokens, "
        "output_tokens, thinking_tokens, list_price_usd, billed_usd, free_tier, latency_ms, "
        "status, created_at, response_json, run_id) "
        "VALUES (?,?,?,?,'routerfit_arms',3000,400,0,?,?,0,5000,'ok','2026-12-18T00:00:00Z','',?)",
        (
            call_id,
            call_id,
            "groq" if model == CHEAP_MODEL else "anthropic",
            model,
            usd,
            usd,
            run_id,
        ),
    )


def _prediction(conn: sqlite3.Connection, pred_id: str, run_id: str, system: str) -> None:
    conn.execute(
        "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
        "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
        "VALUES (?,?,?,0,'a',1,'action',0.5,0,'[]',0.0,0,'routerfit:abc')",
        (pred_id, run_id, system),
    )


def _full_log_arms(conn: sqlite3.Connection) -> None:
    """A1 and A2 only — one arm per role, which is the case the table is built for."""
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"c{i}", run_id, CHEAP_MODEL, 0.001)
        _call(conn, f"s{i}", run_id, STRONG_MODEL, 0.006)
        _prediction(conn, f"p1{i}", run_id, "A1")
        _prediction(conn, f"p2{i}", run_id, "A2")
    conn.commit()


def test_prices_the_full_log_arms_when_each_role_has_one_arm(conn: sqlite3.Connection) -> None:
    _full_log_arms(conn)

    cost = arm_costs(conn, RUN_IDS)

    assert cost.cheap_usd == pytest.approx(0.001)
    assert cost.strong_usd == pytest.approx(0.006)


def test_refuses_when_a4_joins_a2_on_the_same_model(conn: sqlite3.Connection) -> None:
    """The 18 Dec 2026 case: without the guard the strong arm reads ~2x its real cost."""
    _full_log_arms(conn)
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"s4{i}", run_id, STRONG_MODEL, 0.0057)
        _prediction(conn, f"p4{i}", run_id, "A4")
    conn.commit()

    with pytest.raises(AmbiguousArmCost, match="strong: A2 and A4"):
        arm_costs(conn, RUN_IDS)


def test_refuses_when_a3_joins_a1_on_the_same_model(conn: sqlite3.Connection) -> None:
    _full_log_arms(conn)
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"c3{i}", run_id, CHEAP_MODEL, 0.0008)
        _prediction(conn, f"p3{i}", run_id, "A3")
    conn.commit()

    with pytest.raises(AmbiguousArmCost, match="cheap: A1 and A3"):
        arm_costs(conn, RUN_IDS)


def test_the_guard_reads_predictions_not_calls(conn: sqlite3.Connection) -> None:
    """A4 calls with no A4 predictions must not trip the guard.

    The guard fires on arms that have *stored predictions* on these runs, so it cannot be set off
    by a stray or in-flight call before an arm has actually produced anything.
    """
    _full_log_arms(conn)
    for i, run_id in enumerate(RUN_IDS):
        _call(conn, f"x{i}", run_id, STRONG_MODEL, 0.0057)
    conn.commit()

    cost = arm_costs(conn, RUN_IDS)

    # Still priced — but note the blended figure, which is exactly why the arm belongs on the call.
    assert cost.cheap_usd == pytest.approx(0.001)
    assert cost.strong_usd > 0.006
