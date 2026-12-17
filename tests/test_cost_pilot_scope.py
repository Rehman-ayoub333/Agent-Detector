"""The pilot report's accuracy query must stay inside the prompt-dev split (DEC-060).

`reports/cost_pilot.md` §2.2 is headed "Prompt-dev accuracy". Until 17 Dec 2026
`accuracy_from_db` selected every row an arm had ever stored, with no `config_hash` filter, so
the section was only honest while prompt-dev was the only populated split. Once the strong arm
had run on Test A and Test B, regenerating the report silently scored those test sets and wrote
the result into a committed file — a DEC-060 breach with nothing in the output to announce it.

These tests pin the filter. They deliberately store a *correct* prediction on a test split and a
*wrong* one on prompt-dev, so a missing filter cannot pass by accident: it would raise the
accuracy rather than leave it unchanged.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentdoctor.data import db
from agentdoctor.eval.cost_pilot import accuracy_from_db
from helpers import seed_runs, toy_frame


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def _label(conn: sqlite3.Connection, run_id: str, *, agent: str, step: int) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO labels (run_id, agent, step, mode, family, step_valid) "
        "VALUES (?,?,?,'injected','action',1)",
        (run_id, agent, step),
    )


def _prediction(
    conn: sqlite3.Connection,
    *,
    pred_id: str,
    run_id: str,
    split: str,
    agent: str,
    step: int,
    arm: str = "A1",
) -> None:
    conn.execute(
        "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
        "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
        "VALUES (?,?,?,0,?,?,'action',0.5,0,'[]',0.0,0,?)",
        (pred_id, run_id, arm, agent, step, f"{split}:abc"),
    )


@pytest.fixture
def populated(conn: sqlite3.Connection) -> sqlite3.Connection:
    """One wrong prompt-dev prediction and two right ones on the test splits."""
    for split in ("promptdev", "testA", "testB"):
        seed_runs(conn, toy_frame(n_runs=1, n_steps=4, split=split))

    _label(conn, "promptdev_0000", agent="alice", step=2)
    _label(conn, "testA_0000", agent="bob", step=3)
    _label(conn, "testB_0000", agent="carol", step=1)

    # prompt-dev: wrong step and wrong agent.
    _prediction(
        conn, pred_id="p1", run_id="promptdev_0000", split="promptdev", agent="zoe", step=4
    )
    # both test splits: exactly right, so leaking them can only inflate the figure.
    _prediction(conn, pred_id="p2", run_id="testA_0000", split="testA", agent="bob", step=3)
    _prediction(conn, pred_id="p3", run_id="testB_0000", split="testB", agent="carol", step=1)
    conn.commit()
    return conn


def test_accuracy_counts_only_the_prompt_dev_split(populated: sqlite3.Connection) -> None:
    hits, agent_hits, n = accuracy_from_db(populated, "A1")

    assert n == 1, "only the single prompt-dev run may be scored"
    assert hits == 0
    assert agent_hits == 0


def test_accuracy_does_not_grow_when_test_splits_are_populated(
    conn: sqlite3.Connection, populated: sqlite3.Connection
) -> None:
    before = accuracy_from_db(populated, "A1")

    for extra in range(4):
        run_id = f"testA_{extra:04d}_x"
        conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, source, subset, framework, benchmark, "
            "group_id, task_question, n_steps, n_agents, is_multi_agent, agents_json, split) "
            "VALUES (?,'who_when_pro','text','toy','toy','g','q',4,1,1,'[]','testA')",
            (run_id,),
        )
        _label(conn, run_id, agent="bob", step=3)
        _prediction(
            conn, pred_id=f"px{extra}", run_id=run_id, split="testA", agent="bob", step=3
        )
    conn.commit()

    assert accuracy_from_db(conn, "A1") == before


def test_accuracy_is_none_when_the_split_has_no_predictions(
    populated: sqlite3.Connection,
) -> None:
    assert accuracy_from_db(populated, "A1", dataset="routerfit") is None


def test_accuracy_can_be_pointed_at_another_split_explicitly(
    populated: sqlite3.Connection,
) -> None:
    """The filter is a parameter, not a hard-coded string; DEC-060 is enforced by the default."""
    hits, agent_hits, n = accuracy_from_db(populated, "A1", dataset="testB")

    assert (hits, agent_hits, n) == (1, 1, 1)
