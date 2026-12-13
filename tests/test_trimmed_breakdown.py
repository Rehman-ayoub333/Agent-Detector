"""Tests for the trimmed-against-untrimmed metric breakdown (DEC-065 reporting).

The point of the breakdown is that a trimmed prompt is a different question — context was removed
— so these tests check that the two subsets are partitioned by the ledger's own `trimmed` flag and
scored separately, and that a subset with no runs is reported rather than silently dropped.
"""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

import pytest

from agentdoctor.baselines.run_baselines import metrics_from_db
from agentdoctor.data import db
from agentdoctor.eval.prompt_dev import (
    ArmSummary,
    summarise_arm,
    trimmed_breakdown,
)
from agentdoctor.schema import Label, Run, Step, Task

MODEL = "openai/gpt-oss-20b"
ARM = "A1"
DATASET = "promptdev"


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def make_run(index: int, *, n_steps: int = 6, label_step: int = 2) -> Run:
    return Run(
        run_id=f"run_{index:03d}",
        source="who_when_pro",
        task=Task(question=f"task {index}"),
        agents=["alpha", "beta"],
        steps=[
            Step(idx=i, agent="alpha" if i % 2 else "beta", kind="message", content=f"step {i}")
            for i in range(1, n_steps + 1)
        ],
        label=Label(agent="alpha", step=label_step, family="reasoning"),
    )


def seed(
    conn: sqlite3.Connection,
    *,
    trimmed_correct: list[bool],
    untrimmed_correct: list[bool],
    splits_dir: Path,
) -> None:
    """Write runs, a split file, predictions and ledger rows carrying the `trimmed` flag."""
    runs: list[Run] = []
    rows: list[tuple[Run, bool, bool]] = []  # (run, trimmed, predicted correctly)

    for i, correct in enumerate(trimmed_correct):
        run = make_run(i)
        runs.append(run)
        rows.append((run, True, correct))
    for j, correct in enumerate(untrimmed_correct, start=len(trimmed_correct)):
        run = make_run(j)
        runs.append(run)
        rows.append((run, False, correct))

    db.write_runs(conn, runs)
    (splits_dir / f"{DATASET}.txt").write_text(
        "\n".join(run.run_id for run in runs) + "\n", encoding="utf-8"
    )

    for run, trimmed, correct in rows:
        predicted = run.label.step if correct else (run.label.step + 3)
        conn.execute(
            "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
            "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uuid.uuid4().hex,
                run.run_id,
                ARM,
                0,
                "alpha" if correct else "beta",
                predicted,
                "reasoning",
                0.8,
                0,
                "[]",
                0.0,
                0,
                f"{DATASET}:testhash",
            ),
        )
        conn.execute(
            "INSERT INTO llm_calls (call_id, cache_key, provider, model, purpose, run_id, seed, "
            "input_tokens, output_tokens, thinking_tokens, list_price_usd, billed_usd, "
            "free_tier, latency_ms, status, created_at, response_json, trimmed, n_trimmed) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uuid.uuid4().hex,
                uuid.uuid4().hex,
                "groq",
                MODEL,
                DATASET,
                run.run_id,
                0,
                1000,
                100,
                0,
                0.001,
                0.001,
                0,
                10,
                "ok",
                "2026-12-13T00:00:00Z",
                "{}",
                int(trimmed),
                4 if trimmed else 0,
            ),
        )
    conn.commit()


def test_the_split_comes_from_the_ledger_flag(conn: sqlite3.Connection, tmp_path: Path) -> None:
    splits = tmp_path / "splits"
    splits.mkdir()
    seed(
        conn,
        trimmed_correct=[True, False],
        untrimmed_correct=[True, True, True, False],
        splits_dir=splits,
    )

    summary = summarise_arm(conn, ARM, MODEL, splits_dir=splits)

    assert summary.trimmed_run_ids == {"run_000", "run_001"}
    assert summary.untrimmed_run_ids == {"run_002", "run_003", "run_004", "run_005"}
    assert summary.n_trimmed_prompts == 2
    assert summary.steps_dropped == 8  # 4 steps per trimmed prompt


def test_each_subset_is_scored_on_its_own_runs(conn: sqlite3.Connection, tmp_path: Path) -> None:
    """1 of 2 trimmed correct and 3 of 4 untrimmed correct must come out as 50% and 75%."""
    splits = tmp_path / "splits"
    splits.mkdir()
    seed(
        conn,
        trimmed_correct=[True, False],
        untrimmed_correct=[True, True, True, False],
        splits_dir=splits,
    )

    summary = summarise_arm(conn, ARM, MODEL, splits_dir=splits)

    assert summary.metrics_trimmed is not None
    assert summary.metrics_untrimmed is not None
    assert summary.metrics_trimmed.step[0].point == pytest.approx(0.5)
    assert summary.metrics_untrimmed.step[0].point == pytest.approx(0.75)
    # And the combined figure is still the whole set: 4 of 6.
    assert summary.metrics is not None
    assert summary.metrics.step[0].point == pytest.approx(4 / 6)


def test_every_metric_is_broken_down_not_just_step_exact(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    splits = tmp_path / "splits"
    splits.mkdir()
    seed(conn, trimmed_correct=[True], untrimmed_correct=[True, False], splits_dir=splits)

    summary = summarise_arm(conn, ARM, MODEL, splits_dir=splits)
    for metrics in (summary.metrics_trimmed, summary.metrics_untrimmed):
        assert metrics is not None
        assert set(metrics.step) == {0, 1, 3}, "step exact, +/-1 and +/-3 all present"
        assert metrics.agent is not None
        assert metrics.abstain_rate is not None


def test_only_runs_filters_metrics_from_db(conn: sqlite3.Connection, tmp_path: Path) -> None:
    """The subset scoring must reuse the one metric implementation, not a second copy."""
    splits = tmp_path / "splits"
    splits.mkdir()
    seed(conn, trimmed_correct=[True, False], untrimmed_correct=[True], splits_dir=splits)

    everything = metrics_from_db(conn, ARM, DATASET, splits_dir=splits)
    just_one = metrics_from_db(
        conn, ARM, DATASET, splits_dir=splits, only_runs={"run_000"}
    )
    assert everything is not None and just_one is not None
    assert everything.n_runs == 3
    assert just_one.n_runs == 1
    assert just_one.step[0].point == pytest.approx(1.0)

    assert metrics_from_db(conn, ARM, DATASET, splits_dir=splits, only_runs=set()) is None


def test_the_section_renders_all_three_rows_per_arm(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    splits = tmp_path / "splits"
    splits.mkdir()
    seed(conn, trimmed_correct=[True], untrimmed_correct=[True, False], splits_dir=splits)
    summary = summarise_arm(conn, ARM, MODEL, splits_dir=splits)

    text = "\n".join(trimmed_breakdown({ARM: summary}))

    assert "| A1 | all |" in text
    assert "| A1 | trimmed | 1 |" in text
    assert "| A1 | not trimmed | 2 |" in text
    # The section has to say the sample is too small to measure an effect.
    assert "cannot measure an effect" in text
    # And it must not leave the reader thinking Test A numbers exist.
    assert "DEC-060" in text


def test_an_arm_with_nothing_trimmed_says_so() -> None:
    """A missing subset is reported, not dropped: an empty row would read as a zero."""
    summary = ArmSummary(arm="A2", model="claude-sonnet-5-5")
    summary.untrimmed_run_ids = {"run_000"}

    text = "\n".join(trimmed_breakdown({"A2": summary}))

    assert "| A2 | trimmed | 0 | — |" in text
    assert "no prompt was trimmed" in text
