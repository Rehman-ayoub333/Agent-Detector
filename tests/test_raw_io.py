"""Task 3/4 tests: raw readers, the per-framework label resolver, group ids, family mapping."""

from __future__ import annotations

from pathlib import Path

from agentdoctor.data import raw_io
from agentdoctor.data.raw_io import (
    family_of_mode,
    group_id_for,
    normalise_for_match,
    normalise_whitespace,
    resolve_label_step,
    who_when_agent_of,
)

# --------------------------------------------------------------------------- helpers


def test_normalise_whitespace_collapses_and_lowercases() -> None:
    assert normalise_whitespace("  Find   TWO\npencils ") == "find two pencils"
    assert normalise_whitespace(None) == ""


def test_normalise_for_match_drops_punctuation() -> None:
    assert normalise_for_match("How much, exactly? $55!") == "how much exactly 55"


def test_group_id_is_stable_and_benchmark_scoped() -> None:
    a = group_id_for("gaia", "Who wrote this?")
    assert a == group_id_for("gaia", "  who   WROTE this? ")  # same seed task
    assert a != group_id_for("math", "Who wrote this?")  # different benchmark
    assert a != group_id_for("gaia", "Who wrote that?")
    assert a.startswith("gaia:")


def test_family_of_mode_covers_every_prefix() -> None:
    assert family_of_mode("P.2") == "perception"
    assert family_of_mode("R.1") == "reasoning"
    assert family_of_mode("PL.1") == "planning"
    assert family_of_mode("A.4") == "action"
    assert family_of_mode("V.2") == "verification"
    assert family_of_mode("C.3") == "coordination"
    assert family_of_mode(None) == "unknown"
    assert family_of_mode("Z.9") == "unknown"


# --------------------------------------------------------------------------- Who&When Pro


def test_iter_wwp_rows_parses_the_json_string_fields(wwp_jsonl: Path) -> None:
    rows = list(raw_io.iter_wwp_rows(wwp_jsonl))

    assert [r.run_id for r in rows] == [
        "alfworld_alfagent_0001",
        "gaia_magentic-one_0007",
        "humaneval_macnet_0003",
    ]
    first = rows[0]
    assert first.query.startswith("Find two pencils")
    assert first.reference_answer is None
    assert isinstance(first.trajectory, list) and isinstance(first.ground_truth, dict)
    assert rows[1].reference_answer == "3"


def test_iter_wwp_rows_honours_limit(wwp_jsonl: Path) -> None:
    assert len(list(raw_io.iter_wwp_rows(wwp_jsonl, limit=2))) == 2


def test_multi_agent_flag_follows_ground_truth_agent(wwp_jsonl: Path) -> None:
    rows = list(raw_io.iter_wwp_rows(wwp_jsonl))

    assert rows[0].is_multi_agent is False  # agent: null
    assert rows[1].is_multi_agent is True
    assert rows[2].is_multi_agent is True
    assert sum(r.is_multi_agent for r in rows) == 2


def test_agents_list_form_is_not_used_as_the_agent_label() -> None:
    """debate/dylan carry `agents`, not `agent`. Using it would inflate M past DEC-021's 2073."""
    row = raw_io.WwpRow(
        run_id="x",
        framework="debate",
        benchmark="math",
        query="q",
        reference_answer=None,
        trajectory=[],
        ground_truth={"agents": ["agent_1"], "round": 0, "mode": "R.4"},
    )
    assert row.label_agent is None
    assert row.is_multi_agent is False
    assert row.responsible_agents == ["agent_1"]  # kept, just not used as the label


def test_resolve_label_step_per_framework_route(wwp_jsonl: Path) -> None:
    rows = list(raw_io.iter_wwp_rows(wwp_jsonl))

    # integer gt.step matched against `step_number` -> trajectory index 3 (1-based)
    assert resolve_label_step(rows[0].ground_truth, rows[0].trajectory) == (3, "step_number")
    # "0.1" parsed as round.position -> index 3
    assert resolve_label_step(rows[1].ground_truth, rows[1].trajectory) == (3, "round_position")
    # macnet: gt has round/position but its entries carry `stage`/`is_injected` instead, so the
    # resolver falls through to the injected entry -> index 2. This is what the real macnet rows do.
    assert resolve_label_step(rows[2].ground_truth, rows[2].trajectory) == (2, "is_injected")


def test_resolve_label_step_zero_means_the_planning_entry() -> None:
    trajectory = [
        {"kind": "user", "content": "q"},
        {"kind": "planning", "plan": "step 1: look"},
        {"kind": "action", "step_number": 1, "reasoning": "r", "observation": "o"},
    ]
    assert resolve_label_step({"step": 0, "mode": "PL.1"}, trajectory) == (
        2,
        "planning_step_zero",
    )


def test_resolve_label_step_falls_back_to_the_injected_entry() -> None:
    trajectory = [
        {"kind": "user", "content": "q"},
        {"agent_id": "a", "output": "x", "is_injected": "False"},
        {"agent_id": "b", "output": "y", "is_injected": "True"},
    ]
    assert resolve_label_step({"agent": "b", "mode": "R.4"}, trajectory) == (3, "is_injected")


def test_resolve_label_step_uses_stage_then_round() -> None:
    by_stage = [
        {"kind": "user", "content": "q"},
        {"agent_id": "architect", "stage": "0", "output": "design"},
        {"agent_id": "engineer", "stage": "1", "output": "code"},
    ]
    assert resolve_label_step({"agent": "architect", "stage": 0}, by_stage) == (2, "stage")

    by_round = [
        {"kind": "user", "content": "q"},
        {"kind": "round", "round": "0", "turns": "[...]"},
        {"kind": "round", "round": "1", "turns": "[...]"},
    ]
    assert resolve_label_step({"agents": ["agent_1"], "round": 1}, by_round) == (3, "round")


def test_resolve_label_step_refuses_ambiguous_and_missing() -> None:
    ambiguous = [
        {"kind": "action", "step_number": 1},
        {"kind": "action", "step_number": 1},
    ]
    assert resolve_label_step({"step": 1}, ambiguous) == (None, "step_number_ambiguous")

    assert resolve_label_step({"mode": "R.1"}, [{"kind": "user", "content": "q"}]) == (
        None,
        "unresolved",
    )


def test_wwp_agents_list_is_ordered_by_first_appearance(wwp_jsonl: Path) -> None:
    rows = list(raw_io.iter_wwp_rows(wwp_jsonl))
    assert rows[1].agents == ["orchestrator", "websurfer"]
    assert rows[2].agents == ["node_0", "node_1"]


def test_wwp_group_id_groups_traces_sharing_a_seed_task() -> None:
    a = raw_io.WwpRow("a", "f", "alfworld", "Find two pencils.", None, [], {})
    b = raw_io.WwpRow("b", "f", "alfworld", "find   TWO pencils. ", None, [], {})
    assert a.group_id == b.group_id


# --------------------------------------------------------------------------- Who&When


def test_who_when_agent_of_uses_name_on_ag_and_role_on_hc() -> None:
    ag = {"role": "assistant", "name": "Verification_Expert", "content": "x"}
    assert who_when_agent_of(ag, "Algorithm-Generated") == "Verification_Expert"

    for role, expected in [
        ("WebSurfer", "WebSurfer"),
        ("Orchestrator (thought)", "Orchestrator"),
        ("Orchestrator (-> WebSurfer)", "Orchestrator"),
        ("human", "human"),
    ]:
        assert who_when_agent_of({"role": role, "content": "x"}, "Hand-Crafted") == expected


def test_iter_who_when_rows_reads_both_column_layouts(who_when_dir: Path) -> None:
    ag = list(raw_io.iter_who_when_rows("Algorithm-Generated", directory=who_when_dir))
    hc = list(raw_io.iter_who_when_rows("Hand-Crafted", directory=who_when_dir))

    assert len(ag) == 2 and len(hc) == 2
    assert ag[0].reference_answer == "$55"          # ground_truth
    assert hc[0].reference_answer == "0.2"          # groundtruth
    assert ag[0].mistake_type is None               # column absent on AG
    assert hc[0].mistake_type == "Tool failure"
    assert hc[1].mistake_type is None               # the literal "nan" is dropped


def test_who_when_steps_are_zero_based_in_the_raw_data(who_when_dir: Path) -> None:
    ag = list(raw_io.iter_who_when_rows("Algorithm-Generated", directory=who_when_dir))

    # raw step 2 is 0-based, so it addresses history[2], which our schema calls step 3
    assert ag[0].mistake_step_raw == 2
    assert ag[0].label_step_1based == 3
    assert ag[0].agent_of(ag[0].mistake_step_raw) == "Verification_Expert"
    assert ag[0].label_step_in_range is True

    # a raw step of 0 only makes sense 0-based
    assert ag[1].mistake_step_raw == 0
    assert ag[1].label_step_1based == 1
    assert ag[1].agent_of(0) == "Manager"


def test_who_when_out_of_range_label_is_flagged(who_when_dir: Path) -> None:
    hc = list(raw_io.iter_who_when_rows("Hand-Crafted", directory=who_when_dir))

    assert hc[0].label_step_in_range is True
    assert hc[1].label_step_in_range is False  # step 8, history of 2
    assert hc[1].n_steps == 2


def test_who_when_run_ids_are_unique_and_subset_tagged(who_when_dir: Path) -> None:
    rows = list(raw_io.iter_all_who_when_rows(directory=who_when_dir))

    assert len(rows) == 4
    assert len({r.run_id for r in rows}) == 4
    assert rows[0].run_id.startswith("ww_ag_")
    assert rows[-1].run_id.startswith("ww_hc_")
