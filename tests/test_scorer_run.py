"""E5-E6 tests: baseline rankings, score storage, and the report."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from agentdoctor.data import db
from agentdoctor.scorer.evaluate import GoodEnoughCheck, ScorerMetrics, evaluate_ranking
from agentdoctor.scorer.run_scorer import (
    SCORED_SPLITS,
    ScorerRun,
    b0_rankings,
    b0r_rankings,
    render_report,
    store_scores,
    write_report,
)
from helpers import ranking, seed_runs, toy_frame


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


# --------------------------------------------------------------------------- baselines as rankings


def test_b0_ranks_steps_closest_to_the_prior_first() -> None:
    """A prior of 1.0 must put the last step first."""
    frame = toy_frame(n_runs=1, n_steps=5, split="val")
    rankings = b0_rankings(frame, 1.0)

    assert rankings[0].ranked_steps[0] == 5, "rel_pos 1.0 is the last step"
    assert rankings[0].ranked_steps[-1] == 1


def test_b0_with_a_mid_prior_ranks_the_middle_first() -> None:
    frame = toy_frame(n_runs=1, n_steps=10, split="val")
    rankings = b0_rankings(frame, 0.5)

    assert rankings[0].ranked_steps[0] == 5, "rel_pos 0.5 of 10 steps"


def test_b0_ranking_covers_every_step_once() -> None:
    frame = toy_frame(n_runs=3, n_steps=6, split="val")
    for run in b0_rankings(frame, 0.8):
        assert sorted(run.ranked_steps) == list(range(1, 7))


def test_b0r_is_deterministic_and_differs_from_b0() -> None:
    frame = toy_frame(n_runs=4, n_steps=6, split="val")

    first = b0r_rankings(frame, seed=42)
    again = b0r_rankings(frame, seed=42)
    other = b0r_rankings(frame, seed=7)

    assert [r.ranked_steps for r in first] == [r.ranked_steps for r in again]
    assert [r.ranked_steps for r in first] != [r.ranked_steps for r in other]


def test_b0r_recall_at_1_is_about_one_over_n() -> None:
    frame = toy_frame(n_runs=200, n_steps=10, split="val", seed=5)
    metrics = evaluate_ranking(b0r_rankings(frame), resamples=500)

    assert metrics.recall[1].point == pytest.approx(0.1, abs=0.06)


# --------------------------------------------------------------------------- score storage


def test_store_scores_writes_scores_and_within_run_ranks(conn: sqlite3.Connection) -> None:
    frame = toy_frame(n_runs=2, n_steps=4, split="val")
    # run 0: best is step 3; run 1: best is step 1
    scores = np.array([0.1, 0.2, 0.9, 0.3, 0.9, 0.1, 0.2, 0.3])

    seed_runs(conn, frame)

    written = store_scores(conn, frame, scores, "vtest")

    assert written == 8
    rows = conn.execute(
        "SELECT run_id, idx, score, rank FROM step_scores WHERE scorer_version = 'vtest' "
        "ORDER BY run_id, rank"
    ).fetchall()
    assert len(rows) == 8
    first_run = [row for row in rows if row["run_id"] == "val_0000"]
    assert first_run[0]["idx"] == 3, "highest score ranks first"
    assert first_run[0]["rank"] == 1
    assert [row["rank"] for row in first_run] == [1, 2, 3, 4]

    second_run = [row for row in rows if row["run_id"] == "val_0001"]
    assert second_run[0]["idx"] == 1


def test_storing_one_split_does_not_wipe_another(conn: sqlite3.Connection) -> None:
    """Regression, 15 Dec 2026.

    `run_scorer_v1` calls `store_scores` once per split with the same `scorer_version`. The stale
    -row delete used to be version-wide, so each split erased the one before it and the table
    ended up holding only the last split in `SCORED_SPLITS` — found with 184 `testA` runs present
    and train/val/test gone. `trim.py` reads this table to build the filtered view, so the loss
    was silent.
    """
    first = toy_frame(n_runs=2, n_steps=4, split="val")
    second = toy_frame(n_runs=2, n_steps=4, split="testA")
    seed_runs(conn, first)
    seed_runs(conn, second)

    store_scores(conn, first, np.zeros(len(first)), "v1")
    store_scores(conn, second, np.zeros(len(second)), "v1")

    runs = {
        row["run_id"]
        for row in conn.execute("SELECT DISTINCT run_id FROM step_scores WHERE scorer_version='v1'")
    }
    assert {"val_0000", "val_0001", "testA_0000", "testA_0001"} == runs


def test_restoring_the_same_run_replaces_rather_than_duplicates(conn: sqlite3.Connection) -> None:
    """The per-run delete must still clear that run's stale rows, or scores would accumulate."""
    frame = toy_frame(n_runs=1, n_steps=4, split="val")
    seed_runs(conn, frame)

    store_scores(conn, frame, np.zeros(len(frame)), "v1")
    store_scores(conn, frame, np.ones(len(frame)), "v1")

    rows = conn.execute(
        "SELECT score FROM step_scores WHERE scorer_version = 'v1'"
    ).fetchall()
    assert len(rows) == 4
    assert all(row["score"] == 1.0 for row in rows), "the second write must win"


def test_ranks_restart_within_each_run(conn: sqlite3.Connection) -> None:
    frame = toy_frame(n_runs=3, n_steps=5, split="val")
    seed_runs(conn, frame)
    store_scores(conn, frame, np.random.default_rng(0).random(len(frame)), "vtest")

    per_run = conn.execute(
        "SELECT run_id, MIN(rank) AS lo, MAX(rank) AS hi, COUNT(*) AS n FROM step_scores "
        "WHERE scorer_version = 'vtest' GROUP BY run_id"
    ).fetchall()
    assert len(per_run) == 3
    for row in per_run:
        assert (row["lo"], row["hi"], row["n"]) == (1, 5, 5)


def test_rewriting_a_version_replaces_rather_than_duplicates(conn: sqlite3.Connection) -> None:
    frame = toy_frame(n_runs=2, n_steps=4, split="val")
    scores = np.zeros(len(frame))

    seed_runs(conn, frame)

    store_scores(conn, frame, scores, "vtest")
    store_scores(conn, frame, scores, "vtest")

    total = conn.execute(
        "SELECT COUNT(*) AS n FROM step_scores WHERE scorer_version = 'vtest'"
    ).fetchone()["n"]
    assert total == 8


def test_two_versions_coexist(conn: sqlite3.Connection) -> None:
    frame = toy_frame(n_runs=1, n_steps=4, split="val")
    seed_runs(conn, frame)
    store_scores(conn, frame, np.zeros(4), "v1")
    store_scores(conn, frame, np.ones(4), "v2")

    versions = {
        row["scorer_version"]
        for row in conn.execute("SELECT DISTINCT scorer_version FROM step_scores")
    }
    assert versions == {"v1", "v2"}


def test_step_scores_table_exists_in_the_schema(conn: sqlite3.Connection) -> None:
    names = {
        row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert "step_scores" in names


def test_scores_cannot_be_stored_for_a_run_that_does_not_exist(
    conn: sqlite3.Connection,
) -> None:
    """The foreign key is deliberate: an orphan score would never be joinable to its run."""
    frame = toy_frame(n_runs=1, n_steps=4, split="val")

    with pytest.raises(sqlite3.IntegrityError):
        store_scores(conn, frame, np.zeros(4), "vtest")


def test_who_when_is_in_the_scored_splits() -> None:
    """The router needs the signal on Test A, even though DEC-060 blocks its metrics."""
    assert "testA" in SCORED_SPLITS
    assert "val" in SCORED_SPLITS


# --------------------------------------------------------------------------- the report


def make_run_result(*, passed: bool = True) -> ScorerRun:
    rankings = [ranking(1, run_id=f"r{i}") for i in range(20)]
    metrics = evaluate_ranking(rankings, system="lgbm", dataset="val", resamples=200)
    b0 = evaluate_ranking(
        [ranking(5, run_id=f"r{i}") for i in range(20)], system="B0", dataset="val", resamples=200
    )
    return ScorerRun(
        version="v1",
        metrics={"lgbm": metrics, "logreg": metrics},
        baselines={"B0": b0, "B0r": b0},
        recall_curves={"lgbm": {1: 1.0, 3: 1.0}, "B0": {1: 0.0, 3: 0.0}},
        gate=GoodEnoughCheck(
            recall_at_3=1.0 if passed else 0.2,
            b0_recall_at_3=0.1,
            recall_margin=90.0 if passed else 10.0,
            margin_passed=passed,
            chosen_k=3 if passed else None,
            k_budget=4.0,
            median_run_length=10.0,
            coverage_passed=passed,
        ),
        feature_rows={"train": 100, "val": 50},
        total_seconds=12.3,
        peak_rss_mb=250.0,
        n_excluded_unscoreable=6,
        n_scored_rows={"val": 50} if passed else {},
    )


def test_report_states_val_only_and_the_dec060_rule() -> None:
    text = render_report(make_run_result())

    assert "# Step scorer v1" in text
    assert "DEC-060" in text
    assert "validation" in text
    assert "$0.00" in text


def test_report_shows_the_gate_verdict_and_chosen_k() -> None:
    passed = render_report(make_run_result(passed=True))
    assert "**PASS**" in passed
    assert "Chosen k: 3" in passed

    failed = render_report(make_run_result(passed=False))
    assert "**FAIL**" in failed
    assert "DEC-031" in failed, "the failure path is Rehman's decision"
    assert "stopped here" in failed


def test_report_lists_the_baselines_next_to_the_models() -> None:
    text = render_report(make_run_result())
    for name in ("B0r", "B0", "LogReg", "LGBMRanker"):
        assert name in text


def test_report_writes_with_lf_endings(tmp_path: Path) -> None:
    path = write_report(make_run_result(), tmp_path / "scorer_v1.md")

    assert path.is_file()
    assert b"\r\n" not in path.read_bytes()


def test_report_handles_a_result_with_no_metrics() -> None:
    text = render_report(ScorerRun())
    assert "# Step scorer v1" in text
    assert "Not computed." in text


def test_scorer_metrics_recall_curve_is_bounded() -> None:
    metrics = ScorerMetrics()
    assert metrics.recall_curve() == {}
