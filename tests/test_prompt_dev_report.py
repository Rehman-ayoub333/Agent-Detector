"""Part 4 tests: the prompt-dev report reads back from the ledger correctly."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from agentdoctor.data import db
from agentdoctor.eval.metrics import evaluate
from agentdoctor.eval.prompt_dev import (
    ArmSummary,
    collect_error_text,
    failure_analysis,
    render_report,
    summarise_arm,
)
from helpers import seed_runs, toy_frame


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def add_call(
    conn: sqlite3.Connection,
    *,
    call_id: str,
    model: str,
    status: str = "ok",
    error: str | None = None,
    billed: float = 0.001,
    listed: float = 0.001,
) -> None:
    conn.execute(
        "INSERT INTO llm_calls (call_id, cache_key, provider, model, purpose, input_tokens, "
        "output_tokens, thinking_tokens, list_price_usd, billed_usd, free_tier, latency_ms, "
        "status, created_at, response_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            call_id,
            call_id if status == "ok" else None,
            "groq",
            model,
            "promptdev",
            3000,
            400,
            0,
            listed,
            billed,
            0,
            5000,
            status,
            "2026-12-12T00:00:00Z",
            json.dumps({"error": error}) if error else "",
        ),
    )
    conn.commit()


def test_summarise_arm_counts_statuses_and_cost(conn: sqlite3.Connection) -> None:
    add_call(conn, call_id="c1", model="m", status="ok")
    add_call(conn, call_id="c2", model="m", status="ok")
    add_call(conn, call_id="c3", model="m", status="error_413", error="too large", billed=0.0)

    summary = summarise_arm(conn, "A1", "m")

    assert summary.n_calls == 3
    assert summary.n_ok == 2
    assert summary.statuses == {"ok": 2, "error_413": 1}
    assert summary.paid_usd == pytest.approx(0.002)
    # only successful calls contribute token statistics
    assert len(summary.input_tokens) == 2
    assert summary.median(summary.input_tokens) == 3000


def test_summarise_arm_ignores_other_models(conn: sqlite3.Connection) -> None:
    add_call(conn, call_id="c1", model="mine", status="ok")
    add_call(conn, call_id="c2", model="theirs", status="ok")

    assert summarise_arm(conn, "A1", "mine").n_calls == 1


def test_summarise_arm_reads_predictions_and_abstains(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    frame = toy_frame(n_runs=3, n_steps=4, split="promptdev")
    seed_runs(conn, frame)
    add_call(conn, call_id="c1", model="m", status="ok")

    rows = [
        ("p1", "promptdev_0000", 2, 0),
        ("p2", "promptdev_0001", None, 1),
        ("p3", "promptdev_0002", 1, 0),
    ]
    conn.executemany(
        "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
        "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
        "VALUES (?,?,'A1',0,NULL,?,'action',0.5,?,'[]',0.0,0,'promptdev:abc')",
        rows,
    )
    conn.commit()

    # an empty splits dir, so the promptdev membership comes from the temp DB, not the real file
    summary = summarise_arm(conn, "A1", "m", splits_dir=tmp_path / "no_splits")

    assert summary.n_predictions == 3
    assert summary.n_abstain == 1
    assert summary.abstain_rate == pytest.approx(1 / 3)


def test_loading_a_set_skips_ids_missing_from_the_database(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    """A split file may name runs a limited build never loaded; that must not crash a report."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set

    frame = toy_frame(n_runs=2, n_steps=3, split="promptdev")
    seed_runs(conn, frame)

    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "promptdev.txt").write_text(
        "promptdev_0000\nabsent_run\npromptdev_0001\n", encoding="utf-8", newline="\n"
    )

    runs = load_runs_for_set(conn, "promptdev", splits_dir=splits)

    assert [run.run_id for run in runs] == ["promptdev_0000", "promptdev_0001"]


def test_collect_error_text_deduplicates(conn: sqlite3.Connection) -> None:
    add_call(conn, call_id="c1", model="m", status="error_413", error="request too large")
    add_call(conn, call_id="c2", model="m", status="error_413", error="request too large")
    add_call(conn, call_id="c3", model="m", status="error_400", error="json_validate_failed")

    texts = collect_error_text(conn, "m")

    assert len(texts) == 2
    assert "request too large" in texts
    assert "json_validate_failed" in texts


def test_collect_error_text_skips_rows_without_stored_text(conn: sqlite3.Connection) -> None:
    add_call(conn, call_id="c1", model="m", status="error_413", error=None)
    assert collect_error_text(conn, "m") == []


def test_failure_analysis_calls_a_clean_arm_clean() -> None:
    clean = ArmSummary(arm="A1", statuses={"ok": 30}, n_predictions=30, n_abstain=2)
    lines = failure_analysis({"A1": clean}, {})

    assert len(lines) == 1
    assert "clean" in lines[0]
    assert "model's own judgement" in lines[0]


def test_failure_analysis_names_the_error_types() -> None:
    broken = ArmSummary(
        arm="A1", statuses={"ok": 28, "error_413": 2}, n_predictions=30, n_abstain=2
    )
    lines = failure_analysis({"A1": broken}, {"A1": ["request too large"]})

    assert "error_413" in lines[0]
    assert "request too large" in lines[0]


def test_abstain_rate_is_zero_without_predictions() -> None:
    assert ArmSummary(arm="A1").abstain_rate == 0.0


def test_render_report_states_no_prompt_was_frozen() -> None:
    from agentdoctor.eval.metrics import Prediction

    predictions = [
        Prediction("r1", 2, "a", 2, "a", 5),
        Prediction("r2", 1, "a", 3, "a", 5),
    ]
    summary = ArmSummary(
        arm="A1",
        model="openai/gpt-oss-20b",
        metrics=evaluate(predictions, system="A1", dataset="promptdev", resamples=100),
        statuses={"ok": 2},
        input_tokens=[3000, 3200],
        output_tokens=[400, 420],
        thinking_tokens=[0, 0],
        latencies_ms=[5000, 5200],
        list_usd=0.002,
        paid_usd=0.002,
        n_predictions=2,
    )

    text = render_report({"A1": summary}, {"A1": []}, ["## survey"], ["## part3"])

    assert "No prompt was frozen" in text
    assert "not edited" in text
    assert "DEC-061" in text
    assert "DEC-062" in text
    assert "openai/gpt-oss-20b" in text
    assert "## survey" in text and "## part3" in text
