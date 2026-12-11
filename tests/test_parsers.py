"""Task 4 tests: both parsers, golden files, and the DB round trip."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentdoctor.data import db
from agentdoctor.data.parse_who_when import parse_row as parse_ww_row
from agentdoctor.data.parse_who_when import parse_who_when
from agentdoctor.data.parse_wwp import parse_row as parse_wwp_row
from agentdoctor.data.parse_wwp import parse_wwp
from agentdoctor.data.raw_io import iter_all_who_when_rows, iter_wwp_rows

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"


def _golden(name: str, payload: dict) -> None:
    """Compare against the stored golden file, to catch parser drift.

    Set `UPDATE_GOLDEN=1` to rewrite them after an intended parser change.
    """
    path = GOLDEN_DIR / name
    serialised = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_GOLDEN") == "1" or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialised, encoding="utf-8", newline="\n")
    assert json.loads(path.read_text(encoding="utf-8")) == payload, (
        f"{name} drifted; re-run with UPDATE_GOLDEN=1 if the change was intended"
    )


# --------------------------------------------------------------------------- Who&When


def test_who_when_parses_every_fixture_row(who_when_dir: Path) -> None:
    runs = list(parse_who_when(directory=who_when_dir))
    assert len(runs) == 4
    assert {run.source for run in runs} == {"who_when"}
    assert {run.meta.split for run in runs} == {"testA"}


def test_who_when_golden_files(who_when_dir: Path) -> None:
    for run in parse_who_when(directory=who_when_dir):
        _golden(f"who_when_{run.run_id}.json", run.model_dump(mode="json"))


def test_who_when_step_label_is_raw_step_plus_one(who_when_dir: Path) -> None:
    rows = {row.run_id: row for row in iter_all_who_when_rows(directory=who_when_dir)}
    for run_id, row in rows.items():
        run = parse_ww_row(row)
        assert run.run_id == run_id
        if run.label.step_valid:
            assert run.label.step == row.mistake_step_raw + 1
            # and the labelled agent owns that step
            assert run.step_at(run.label.step).agent.casefold() == run.label.agent.casefold()


def test_who_when_out_of_range_label_is_marked_invalid(who_when_dir: Path) -> None:
    runs = {run.run_id: run for run in parse_who_when(directory=who_when_dir)}
    bad = [run for run in runs.values() if not run.label.step_valid]

    assert len(bad) == 1
    assert bad[0].label.step is None
    assert bad[0].label.raw_step == "8"
    assert bad[0].label.agent == "Assistant"


def test_who_when_framework_follows_the_subset(who_when_dir: Path) -> None:
    runs = list(parse_who_when(directory=who_when_dir))
    by_subset = {run.meta.subset: run.meta.framework for run in runs}
    assert by_subset == {"Algorithm-Generated": "captainagent", "Hand-Crafted": "magentic-one"}


def test_who_when_terminal_messages_become_tool_results(who_when_dir: Path) -> None:
    runs = {run.run_id: run for run in parse_who_when(directory=who_when_dir)}
    terminal_steps = [
        step
        for run in runs.values()
        for step in run.steps
        if (step.agent or "").casefold() == "computer_terminal"
    ]
    assert terminal_steps
    assert all(step.kind == "tool_result" for step in terminal_steps)


def test_who_when_hand_crafted_agents_are_collapsed(who_when_dir: Path) -> None:
    runs = [
        run
        for run in parse_who_when(directory=who_when_dir)
        if run.meta.subset == "Hand-Crafted"
    ]
    agents = runs[0].agents
    assert agents == ["human", "Orchestrator", "WebSurfer"]
    assert "Orchestrator (thought)" not in agents


# --------------------------------------------------------------------------- Who&When Pro


def test_wwp_parses_every_fixture_row(wwp_jsonl: Path) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    assert len(runs) == 3
    assert {run.source for run in runs} == {"who_when_pro"}
    assert all(run.meta.split is None for run in runs)  # task 6 assigns splits


def test_wwp_golden_files(wwp_jsonl: Path) -> None:
    for run in parse_wwp(wwp_jsonl):
        _golden(f"wwp_{run.run_id}.json", run.model_dump(mode="json"))


def test_wwp_one_entry_becomes_one_step(wwp_jsonl: Path) -> None:
    rows = list(iter_wwp_rows(wwp_jsonl))
    for row in rows:
        run = parse_wwp_row(row)
        assert run.n_steps == len(row.trajectory)
        assert [step.idx for step in run.steps] == list(range(1, len(row.trajectory) + 1))


def test_wwp_label_step_points_at_the_resolved_entry(wwp_jsonl: Path) -> None:
    runs = {run.run_id: run for run in parse_wwp(wwp_jsonl)}

    assert runs["alfworld_alfagent_0001"].label.step == 3
    assert runs["alfworld_alfagent_0001"].meta.label_route == "step_number"
    assert runs["gaia_magentic-one_0007"].label.step == 3
    assert runs["gaia_magentic-one_0007"].meta.label_route == "round_position"
    assert runs["humaneval_macnet_0003"].label.step == 2
    assert runs["humaneval_macnet_0003"].meta.label_route == "is_injected"


def test_wwp_keeps_reasoning_and_tool_args(wwp_jsonl: Path) -> None:
    """03 §3.7 keeps both on purpose: TelemetrySuffBench showed removing them is fatal."""
    run = next(run for run in parse_wwp(wwp_jsonl) if run.run_id == "alfworld_alfagent_0001")
    action_step = run.steps[1]

    assert action_step.kind == "tool_call"
    assert action_step.reasoning == "Desks hold stationery."
    assert action_step.tool_args == {"action": "go to desk 1"}
    assert action_step.tool_name == "go"
    assert "Observation: On the desk 1 you see a pencil 1." in action_step.content


def test_wwp_family_comes_from_the_mode_prefix(wwp_jsonl: Path) -> None:
    families = {run.run_id: run.label.family for run in parse_wwp(wwp_jsonl)}
    assert families == {
        "alfworld_alfagent_0001": "action",       # A.4
        "gaia_magentic-one_0007": "reasoning",    # R.1
        "humaneval_macnet_0003": "reasoning",     # R.4
    }


def test_wwp_multi_agent_flag_matches_ground_truth_agent(wwp_jsonl: Path) -> None:
    runs = {run.run_id: run for run in parse_wwp(wwp_jsonl)}
    assert runs["alfworld_alfagent_0001"].is_multi_agent is False
    assert runs["gaia_magentic-one_0007"].is_multi_agent is True
    assert runs["humaneval_macnet_0003"].is_multi_agent is True


def test_wwp_label_agent_is_in_the_agent_list(wwp_jsonl: Path) -> None:
    for run in parse_wwp(wwp_jsonl):
        if run.label.agent is not None:
            known = {agent.casefold() for agent in run.agents}
            assert run.label.agent.casefold() in known


def test_wwp_group_id_is_benchmark_scoped(wwp_jsonl: Path) -> None:
    for run in parse_wwp(wwp_jsonl):
        assert run.meta.group_id.startswith(f"{run.meta.benchmark}:")


# --------------------------------------------------------------------------- database


def test_db_round_trip_is_lossless(tmp_path: Path, wwp_jsonl: Path, who_when_dir: Path) -> None:
    runs = list(parse_wwp(wwp_jsonl)) + list(parse_who_when(directory=who_when_dir))

    with db.open_db(tmp_path / "t.db") as conn:
        assert db.write_runs(conn, runs) == len(runs)
        for original in runs:
            assert db.read_run(conn, original.run_id) == original


def test_db_tables_exist(tmp_path: Path) -> None:
    with db.open_db(tmp_path / "t.db") as conn:
        names = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    assert {"runs", "steps", "labels", "llm_calls", "predictions", "experiments"} <= names


def test_db_rewriting_a_run_does_not_duplicate_steps(tmp_path: Path, wwp_jsonl: Path) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        db.write_runs(conn, runs)
        assert len(db.run_ids(conn)) == len(runs)
        total_steps = conn.execute("SELECT COUNT(*) AS n FROM steps").fetchone()["n"]
        assert total_steps == sum(run.n_steps for run in runs)


def test_db_split_filters_and_updates(tmp_path: Path, wwp_jsonl: Path) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        assert db.run_ids(conn, split="train") == []

        db.set_splits(conn, [(runs[0].run_id, "train"), (runs[1].run_id, "val")])
        assert db.run_ids(conn, split="train") == [runs[0].run_id]
        assert db.run_ids(conn, split="val") == [runs[1].run_id]

        db.set_split(conn, runs[2].run_id, "excluded", excluded_reason="gaia_overlap_exact")
        reloaded = db.read_run(conn, runs[2].run_id)
        assert reloaded.meta.split == "excluded"
        assert reloaded.meta.excluded_reason == "gaia_overlap_exact"


def test_db_run_hash_changes_with_content_not_with_split(
    tmp_path: Path, wwp_jsonl: Path
) -> None:
    run = next(iter(parse_wwp(wwp_jsonl)))
    before = db.run_hash(run)

    run.meta.split = "train"
    assert db.run_hash(run) == before, "split must not affect the content hash"

    run.steps[0].content = "changed"
    assert db.run_hash(run) != before


def test_db_counts_by_rejects_unknown_columns(tmp_path: Path) -> None:
    with db.open_db(tmp_path / "t.db") as conn, pytest.raises(ValueError, match="not allowed"):
        db.counts_by(conn, "task_question; DROP TABLE runs")
