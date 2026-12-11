"""Task 4 tests: the common step schema and its invariants (03 §3.7)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentdoctor.schema import Label, Meta, Run, Step, Task


def make_run(**overrides) -> Run:
    base = {
        "run_id": "r1",
        "source": "who_when",
        "task": Task(question="q", reference_answer="a"),
        "agents": ["Planner", "Researcher"],
        "steps": [
            Step(idx=1, agent="Planner", kind="message", content="plan"),
            Step(idx=2, agent="Researcher", kind="tool_call", content="search", tool_name="search"),
        ],
        "label": Label(agent="Researcher", step=2),
        "meta": Meta(framework="f", benchmark="b", group_id="g"),
    }
    return Run(**{**base, **overrides})


def test_valid_run_exposes_derived_counts() -> None:
    run = make_run()
    assert run.n_steps == 2
    assert run.n_agents == 2
    assert run.is_multi_agent is True
    assert run.step_at(2).agent == "Researcher"
    assert run.step_at(0) is None
    assert run.step_at(3) is None


def test_step_idx_must_start_at_one_and_have_no_gaps() -> None:
    with pytest.raises(ValidationError, match="step idx must be 1..n"):
        make_run(steps=[Step(idx=2, content="x")])
    with pytest.raises(ValidationError, match="step idx must be 1..n"):
        make_run(steps=[Step(idx=1, content="x"), Step(idx=3, content="y")])


def test_step_idx_below_one_is_rejected_by_the_field() -> None:
    with pytest.raises(ValidationError):
        Step(idx=0, content="x")


def test_label_step_must_be_within_one_to_n() -> None:
    with pytest.raises(ValidationError, match="outside 1..2"):
        make_run(label=Label(agent="Researcher", step=3))
    with pytest.raises(ValidationError, match="outside 1..2"):
        make_run(label=Label(agent="Researcher", step=0))


def test_out_of_range_label_is_allowed_only_when_marked_invalid() -> None:
    """DEC-053: the 3 Who&When-HC and 4 WWP rows with unusable step labels."""
    run = make_run(label=Label(agent="Researcher", step=None, step_valid=False, raw_step="8"))
    assert run.label.step is None
    assert run.label.step_valid is False
    assert run.label.raw_step == "8"


def test_label_agent_must_appear_in_the_run_agent_list() -> None:
    with pytest.raises(ValidationError, match="is not in"):
        make_run(label=Label(agent="Ghost", step=1))


def test_label_agent_matching_is_case_insensitive() -> None:
    """Who&When-HC spells the same agent both WebSurfer and Websurfer."""
    run = make_run(agents=["WebSurfer"], label=Label(agent="Websurfer", step=1))
    assert run.label.agent == "Websurfer"


def test_null_label_agent_means_single_agent() -> None:
    run = make_run(label=Label(agent=None, step=1))
    assert run.is_multi_agent is False


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Step(idx=1, content="x", speaker="nope")
    with pytest.raises(ValidationError):
        Label(agent="a", step=1, confidence=0.5)


def test_family_is_restricted_to_the_six_plus_unknown() -> None:
    for family in (
        "perception",
        "reasoning",
        "planning",
        "action",
        "verification",
        "coordination",
        "unknown",
    ):
        assert Label(family=family).family == family
    with pytest.raises(ValidationError):
        Label(family="misc")


def test_diagnoser_json_schema_matches_the_pydantic_model() -> None:
    """The two must not drift: Groq/Gemini validate against one, we validate against the other."""
    from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA, Diagnosis

    assert set(DIAGNOSER_JSON_SCHEMA["required"]) == set(Diagnosis.model_fields)
    assert set(DIAGNOSER_JSON_SCHEMA["properties"]) == set(Diagnosis.model_fields)
    assert DIAGNOSER_JSON_SCHEMA["additionalProperties"] is False

    families = DIAGNOSER_JSON_SCHEMA["properties"]["failure_type"]["enum"]
    for family in families:
        assert Diagnosis(failure_type=family).failure_type == family
    assert len(families) == 7, "6 WWP families plus unknown (DEC-028)"

    # a payload that satisfies the JSON schema must satisfy the pydantic model
    payload = {
        "agent": "Solver",
        "step": 2,
        "failure_type": "reasoning",
        "confidence": 0.5,
        "evidence_steps": [1, 2, 3],
        "explanation": "x",
        "abstain": False,
    }
    assert Diagnosis.model_validate(payload).step == 2


def test_diagnosis_rejects_out_of_range_confidence_and_too_many_evidence_steps() -> None:
    from agentdoctor.schema import Diagnosis

    with pytest.raises(ValidationError):
        Diagnosis(confidence=1.5)
    with pytest.raises(ValidationError):
        Diagnosis(confidence=-0.1)
    with pytest.raises(ValidationError):
        Diagnosis(evidence_steps=[1, 2, 3, 4])
    with pytest.raises(ValidationError):
        Diagnosis(explanation="x" * 401)


def test_tool_args_and_reasoning_survive_a_json_round_trip() -> None:
    step = Step(
        idx=1,
        kind="tool_call",
        content="c",
        tool_name="code_interpreter",
        tool_args={"code": "print(1)"},
        reasoning="because",
    )
    assert Step.model_validate_json(step.model_dump_json()) == step
