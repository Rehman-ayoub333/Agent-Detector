"""Task 9 tests: B0 position prior, B0r randomness, and B1's rules on fixture traces."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentdoctor.baselines import rules
from agentdoctor.baselines.position import (
    b0_predict,
    b0r_draws,
    b0r_predict,
    fit_position_prior,
)
from agentdoctor.baselines.rules import b1_predict
from agentdoctor.baselines.run_baselines import (
    load_runs_for_set,
    read_predictions,
    run_baselines,
    store_predictions,
)
from agentdoctor.data import db
from agentdoctor.data.parse_who_when import parse_who_when
from agentdoctor.data.parse_wwp import parse_wwp
from agentdoctor.schema import Label, Meta, Run, Step, Task


def make_run(
    run_id: str,
    n_steps: int,
    label_step: int | None,
    *,
    contents: list[str] | None = None,
    agents: list[str] | None = None,
    label_valid: bool = True,
    label_agent: str | None = None,
) -> Run:
    step_agents = agents or [f"Agent{i % 2}" for i in range(n_steps)]
    texts = contents or [f"step {i + 1} body text" for i in range(n_steps)]
    steps = [
        Step(idx=i + 1, agent=step_agents[i], kind="message", content=texts[i])
        for i in range(n_steps)
    ]
    distinct: list[str] = []
    for agent in step_agents:
        if agent not in distinct:
            distinct.append(agent)
    return Run(
        run_id=run_id,
        source="who_when_pro",
        task=Task(question="q"),
        agents=distinct,
        steps=steps,
        label=Label(agent=label_agent, step=label_step, step_valid=label_valid),
        meta=Meta(framework="f", benchmark="b", group_id="g"),
    )


# --------------------------------------------------------------------------- B0


def test_prior_finds_the_modal_relative_position() -> None:
    """Labels at the end of every run must give a prior near 1.0."""
    runs = [make_run(f"r{i}", 10, 10) for i in range(20)]
    prior = fit_position_prior(runs)

    assert prior.n_train_runs == 20
    assert prior.relative_position == pytest.approx(0.975, abs=0.03)
    assert prior.predict_step(10) == 10
    assert prior.predict_step(4) == 4


def test_prior_maps_onto_each_run_length() -> None:
    runs = [make_run(f"r{i}", 10, 5) for i in range(20)]
    prior = fit_position_prior(runs)

    # label 5 of 10 is relative 0.5, which lands in bin 10 of 20, whose centre is 0.525
    assert prior.relative_position == pytest.approx(0.525, abs=0.001)
    assert prior.predict_step(10) == 5
    assert prior.predict_step(20) == 10
    assert prior.predict_step(3) == 2


def test_prior_clamps_into_one_to_n() -> None:
    runs = [make_run(f"r{i}", 10, 10) for i in range(10)]
    prior = fit_position_prior(runs)

    assert prior.predict_step(1) == 1
    assert prior.predict_step(0) is None
    for n in range(1, 40):
        assert 1 <= prior.predict_step(n) <= n


def test_prior_ignores_unscoreable_labels() -> None:
    """DEC-053 runs carry no position information."""
    runs = [make_run("r1", 10, 10), make_run("r2", 10, None, label_valid=False)]
    prior = fit_position_prior(runs)

    assert prior.n_train_runs == 1


def test_prior_with_no_usable_labels_falls_back_to_the_middle() -> None:
    prior = fit_position_prior([make_run("r1", 10, None, label_valid=False)])

    assert prior.n_train_runs == 0
    assert prior.relative_position == 0.5
    assert prior.histogram == {}


def test_prior_ties_break_towards_the_earlier_step() -> None:
    """"The earliest decisive step" is the benchmarks' own convention."""
    runs = [make_run("a", 10, 2), make_run("b", 10, 9)]
    prior = fit_position_prior(runs)

    assert prior.relative_position < 0.5


def test_b0_predicts_the_agent_of_the_predicted_step() -> None:
    prior = fit_position_prior([make_run(f"r{i}", 10, 10) for i in range(10)])
    run = make_run("x", 4, 4, agents=["P", "Q", "R", "S"])

    step, agent = b0_predict(run, prior)
    assert step == 4
    assert agent == "S"


def test_b0_is_fitted_on_train_only(tmp_path: Path, wwp_jsonl: Path, who_when_dir: Path) -> None:
    """DEC-002: a position prior is learned data, so it must never see a test set."""
    runs = list(parse_wwp(wwp_jsonl)) + list(parse_who_when(directory=who_when_dir))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        # mark exactly one WWP run as train, and nothing else
        db.set_splits(conn, [(runs[0].run_id, "train")])

        results = run_baselines(conn, sets=("train",), splits_dir=tmp_path / "splits")

        assert results.prior.n_train_runs <= 1
        assert len(load_runs_for_set(conn, "train")) == 1


# --------------------------------------------------------------------------- B0r


def test_b0r_stays_inside_one_to_n() -> None:
    import random

    run = make_run("x", 7, 3)
    rng = random.Random(0)
    for _ in range(200):
        step, agent = b0r_predict(run, rng)
        assert 1 <= step <= 7
        assert agent == run.step_at(step).agent


def test_b0r_is_deterministic_for_a_seed() -> None:
    runs = [make_run(f"r{i}", 10, 5) for i in range(5)]

    first = b0r_draws(runs, n_draws=10, seed=42)
    second = b0r_draws(runs, n_draws=10, seed=42)
    other = b0r_draws(runs, n_draws=10, seed=7)

    assert first == second
    assert first != other


def test_b0r_draws_differ_from_each_other() -> None:
    """100 draws of the same run must not be 100 copies, or averaging is pointless."""
    runs = [make_run("r1", 20, 5)]
    draws = b0r_draws(runs, n_draws=100, seed=42)

    steps = {draw[0][1] for draw in draws}
    assert len(steps) > 5, f"only {len(steps)} distinct steps across 100 draws"


def test_b0r_is_roughly_uniform() -> None:
    runs = [make_run("r1", 10, 5)]
    draws = b0r_draws(runs, n_draws=1000, seed=42)
    counts = {step: 0 for step in range(1, 11)}
    for draw in draws:
        counts[draw[0][1]] += 1

    # uniform over 10 steps means about 100 each; allow a wide band
    assert all(40 <= count <= 170 for count in counts.values()), counts


def test_b0r_accuracy_is_about_one_over_n() -> None:
    from agentdoctor.baselines.run_baselines import to_prediction
    from agentdoctor.eval.metrics import mean_over_draws

    runs = [make_run(f"r{i}", 10, 5) for i in range(50)]
    by_run = {run.run_id: run for run in runs}
    draws = b0r_draws(runs, n_draws=100, seed=42)
    predictions = [
        [to_prediction(by_run[rid], step, agent) for rid, step, agent in draw] for draw in draws
    ]

    interval = mean_over_draws(predictions)
    assert interval.point == pytest.approx(0.10, abs=0.03), "1 in 10 steps"


# --------------------------------------------------------------------------- B1


@pytest.mark.parametrize(
    "text",
    [
        "Traceback (most recent call last):",
        "ValueError: exception raised",
        "the command failed",
        "exitcode: 1 (execution failed)",
        "Permission denied",
        "HTTP 503 Service Unavailable",
        "I was unable to open the document",
        "could not find the file",
        "TimedOut waiting for the page",
    ],
)
def test_tool_error_patterns_match(text: str) -> None:
    assert rules.has_tool_error(Step(idx=1, content=text))


@pytest.mark.parametrize(
    "text",
    [
        "The answer is 42.",
        "I will search for the price next.",
        "exitcode: 0 (execution succeeded)",
        "Here is the completed plan.",
    ],
)
def test_tool_error_patterns_do_not_match_clean_steps(text: str) -> None:
    assert not rules.has_tool_error(Step(idx=1, content=text))


def test_tool_error_also_looks_at_reasoning() -> None:
    step = Step(idx=1, content="clean output", reasoning="the previous call raised an exception")
    assert rules.has_tool_error(step)


def test_b1_picks_the_first_tool_error() -> None:
    prior = fit_position_prior([make_run("t", 10, 10)])
    run = make_run(
        "x",
        4,
        2,
        contents=[
            "all good here",
            "Traceback: something broke",
            "another error appeared later",
            "done",
        ],
    )
    hit = b1_predict(run, prior)

    assert hit.rule == "tool_error"
    assert hit.step == 2, "the first error, not the last"
    assert hit.agent == run.step_at(2).agent


def test_b1_falls_back_to_the_first_duplicate() -> None:
    prior = fit_position_prior([make_run("t", 10, 10)])
    repeated = "I will search the local paragraphs for the publication date of the paper"
    run = make_run(
        "x", 4, 3, contents=["opening statement here", repeated, "something else", repeated]
    )

    hit = b1_predict(run, prior)
    assert hit.rule == "duplicate"
    assert hit.step == 4, "the repeat, not the original"


def test_b1_ignores_short_repeats() -> None:
    """"ok" twice is noise, not a loop."""
    prior = fit_position_prior([make_run("t", 10, 10)])
    run = make_run("x", 4, 3, contents=["ok", "ok", "ok", "ok"])

    hit = b1_predict(run, prior)
    assert hit.rule == "b0_fallback"


def test_b1_duplicate_matching_ignores_case_and_whitespace() -> None:
    text = "I will now search the index for the author of the referenced publication"
    run = make_run("x", 2, 1, contents=[text, f"  {text.upper()}  "])
    assert rules.first_duplicate_step(run) == 2


def test_b1_falls_back_to_b0_when_no_rule_fires() -> None:
    prior = fit_position_prior([make_run("t", 10, 10) for _ in range(10)])
    run = make_run("x", 6, 2, contents=[f"clean unique sentence number {i}" for i in range(6)])

    hit = b1_predict(run, prior)
    b0_step, b0_agent = b0_predict(run, prior)

    assert hit.rule == "b0_fallback"
    assert hit.step == b0_step
    assert hit.agent == b0_agent


def test_b1_prefers_the_error_rule_over_the_duplicate_rule() -> None:
    prior = fit_position_prior([make_run("t", 10, 10)])
    repeated = "a long repeated sentence that would otherwise trigger the duplicate rule here"
    run = make_run(
        "x", 4, 1, contents=[repeated, repeated, "Traceback: broke", "end"]
    )
    hit = b1_predict(run, prior)

    assert hit.rule == "tool_error", "rule order is error, then duplicate, then B0"
    assert hit.step == 3


def test_b1_always_returns_a_step_inside_one_to_n() -> None:
    prior = fit_position_prior([make_run("t", 10, 10) for _ in range(5)])
    for n in range(1, 15):
        run = make_run(f"r{n}", n, 1)
        hit = b1_predict(run, prior)
        assert 1 <= hit.step <= n


# --------------------------------------------------------------------------- storage


def test_predictions_round_trip_through_the_database(tmp_path: Path, wwp_jsonl: Path) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        rows = [(run.run_id, 2, "node_0") for run in runs]

        assert store_predictions(conn, "B0", "val", rows) == len(rows)
        assert read_predictions(conn, "B0", "val") == sorted(rows)


def test_rerunning_replaces_predictions_instead_of_duplicating(
    tmp_path: Path, wwp_jsonl: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        rows = [(run.run_id, 2, "a") for run in runs]

        store_predictions(conn, "B0", "val", rows)
        store_predictions(conn, "B0", "val", rows)

        count = conn.execute(
            "SELECT COUNT(*) AS n FROM predictions WHERE system = 'B0'"
        ).fetchone()["n"]
        assert count == len(rows)


def test_metrics_from_db_rescores_a_stored_llm_arm(tmp_path: Path, wwp_jsonl: Path) -> None:
    """A1's answers are scored with the same metric code as B0/B0r/B1, so the table matches."""
    from agentdoctor.baselines.run_baselines import metrics_from_db

    runs = list(parse_wwp(wwp_jsonl))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        db.set_splits(conn, [(run.run_id, "val") for run in runs])

        assert metrics_from_db(conn, "A1", "val") is None, "no predictions yet"

        # one exactly right, one wrong, one abstained
        conn.executemany(
            "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
            "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("p1", runs[0].run_id, "A1", 0, None, runs[0].label.step, "action", 0.8, 0,
                 "[]", 0.0, 0, "val:abc"),
                ("p2", runs[1].run_id, "A1", 0, "websurfer", 1, "reasoning", 0.4, 0,
                 "[]", 0.0, 0, "val:abc"),
                ("p3", runs[2].run_id, "A1", 0, None, None, "unknown", 0.0, 1,
                 "[]", 0.0, 0, "val:abc"),
            ],
        )
        conn.commit()

        metrics = metrics_from_db(conn, "A1", "val")

    assert metrics is not None
    assert metrics.system == "A1"
    assert metrics.n_runs == 3
    assert metrics.step[0].point == pytest.approx(1 / 3), "one of three exactly right"
    assert metrics.abstain_rate.point == pytest.approx(1 / 3)


def test_metrics_from_db_respects_the_seed(tmp_path: Path, wwp_jsonl: Path) -> None:
    from agentdoctor.baselines.run_baselines import metrics_from_db

    runs = list(parse_wwp(wwp_jsonl))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        db.set_splits(conn, [(run.run_id, "val") for run in runs])
        conn.execute(
            "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, family, "
            "confidence, abstain, call_ids, cost_usd, latency_ms, config_hash) "
            "VALUES ('p9',?,'A1',7,NULL,1,'action',0.5,0,'[]',0.0,0,'val:abc')",
            (runs[0].run_id,),
        )
        conn.commit()

        assert metrics_from_db(conn, "A1", "val", seed=0) is None
        assert metrics_from_db(conn, "A1", "val", seed=7) is not None


def test_baseline_predictions_cost_nothing(tmp_path: Path, wwp_jsonl: Path) -> None:
    """B0/B0r/B1 make no LLM calls, so the ledger must stay empty."""
    from agentdoctor.llm.budget import read_spend

    runs = list(parse_wwp(wwp_jsonl))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        db.set_splits(conn, [(run.run_id, "train") for run in runs])
        run_baselines(conn, sets=("train",), splits_dir=tmp_path / "s", n_random_draws=3)

        assert read_spend(conn).n_calls == 0
        costs = [
            row["cost_usd"] for row in conn.execute("SELECT cost_usd FROM predictions")
        ]
        assert costs and all(cost == 0.0 for cost in costs)
