"""The third dataset (DEC-099): parsing, the step-offset mapping, grouping, splitting, sealing.

The tests that matter most here are the ones that would catch a *silent* fault: a label mapped with
a different offset from the trajectory it indexes, a group that straddles the split, a sealed file
that changed, and a prompt-length-tiered price applied to an aggregate instead of to one request.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from agentdoctor.data import third_split, trajerrbench
from agentdoctor.data.trajerrbench import SourceRecord, audit_labels, to_run
from agentdoctor.llm.budget import BudgetGuard
from agentdoctor.llm.pricing import (
    MissingPromptLength,
    cost_of,
    price_for,
    project_cost,
)


def _record(
    *,
    name: str = "airline_failed_gpt-5_00c9f923-b838-4189-816b-45ddeb40f8ad.json",
    messages: list[dict] | None = None,
    annotation: dict | None = None,
) -> SourceRecord:
    if messages is None:
        messages = [
            {"step": 0, "role": "system", "content": "# Airline Agent Policy", "judgable": False},
            {"step": 1, "role": "assistant", "content": "Hi!", "judgable": True},
            {"step": 2, "role": "user", "content": "My flight is late.", "judgable": False},
            {
                "step": 3,
                "role": "assistant",
                "content": '[tool_calls]\n- get_user_details({"user_id": "mei_7075"})',
                "judgable": True,
            },
            {"step": 4, "role": "tool", "content": '{"user_id": "mei_7075"}', "judgable": False},
        ]
    return SourceRecord(
        filename=name,
        domain="airline",
        agent_model="gpt-5",
        uuid="00c9f923-b838-4189-816b-45ddeb40f8ad",
        task_description="A passenger whose flight was delayed wants compensation.",
        pair_id="tau2bench:airline_failed_gpt-5::00c9f923",
        reward=0,
        messages=messages,
        annotation={"critical_error_step": 3, "critical_error_type": "policy_violation"}
        if annotation is None
        else annotation,
    )


# --------------------------------------------------------------- the step-offset mapping


def test_trajectory_and_label_shift_by_the_same_offset():
    """The one fault that would silently corrupt every number: a label off by one.

    Source step 3 is the second assistant turn. After the +1 shift the trajectory's step 4 must be
    that same turn, and the label must point at 4 — not 3, and not 5.
    """
    record = _record()
    run = to_run(record)

    assert [step.idx for step in run.steps] == [1, 2, 3, 4, 5]
    assert run.label.step == 3 + trajerrbench.SOURCE_STEP_OFFSET == 4
    blamed = run.step_at(run.label.step)
    assert blamed is not None
    assert blamed.content == record.messages[3]["content"]
    assert record.messages[run.label.step - trajerrbench.SOURCE_STEP_OFFSET] is record.messages[3]


def test_offset_is_one_constant_not_two():
    """Guard against someone shifting the trajectory and forgetting the label, or vice versa."""
    record = _record()
    run = to_run(record)
    source_of_blamed = run.label.step - trajerrbench.SOURCE_STEP_OFFSET
    assert source_of_blamed == record.annotation["critical_error_step"]


def test_out_of_range_label_is_recorded_not_clamped():
    record = _record(annotation={"critical_error_step": 99, "critical_error_type": "x"})
    run = to_run(record)
    assert run.label.step_valid is False
    assert run.label.step is None
    assert run.label.raw_step == "99"
    assert run.meta.label_route == "unresolved"


def test_missing_error_type_still_gives_a_usable_step_label():
    """8 of the 400 real records look exactly like this: a step, but a null type."""
    record = _record(annotation={"critical_error_step": 1, "critical_error_type": None})
    run = to_run(record)
    assert run.label.step == 2
    assert run.label.step_valid is True
    assert run.label.mode is None


# --------------------------------------------------------------- schema mapping


def test_tool_calls_become_tool_call_steps_with_parsed_arguments():
    run = to_run(_record())
    call = run.step_at(4)
    assert call is not None
    assert call.kind == "tool_call"
    assert call.tool_name == "get_user_details"
    assert call.tool_args == {"user_id": "mei_7075"}
    # The full original text survives classification: a step is never shortened by being typed.
    assert call.content.startswith("[tool_calls]")

    result = run.step_at(5)
    assert result is not None and result.kind == "tool_result"
    assert run.step_at(2).kind == "message"  # plain assistant turn
    assert run.step_at(3).kind == "message"  # simulated user


def test_one_agent_with_tools_is_not_a_multi_agent_run():
    """DEC-021 makes `label.agent` the thing that marks a run multi-agent. There is no agent to
    blame here, and saying so is accurate rather than a gap."""
    run = to_run(_record())
    assert run.agents == ["assistant"]
    assert run.n_agents == 1
    assert run.label.agent is None
    assert run.is_multi_agent is False


def test_non_contiguous_source_steps_are_refused():
    messages = [
        {"step": 0, "role": "system", "content": "p", "judgable": False},
        {"step": 2, "role": "assistant", "content": "a", "judgable": True},
    ]
    with pytest.raises(trajerrbench.UnusableRecord, match="contiguous"):
        to_run(_record(messages=messages))


# --------------------------------------------------------------- the label-discipline contract


def test_label_audit_records_counts_and_never_a_value():
    """DEC-099 forbids printing, counting or summarising the labels. `LabelAudit` is the boundary:
    it may say how many are valid and must not say what any of them is."""
    records = [
        _record(),
        _record(annotation={"critical_error_step": 1, "critical_error_type": None}),
    ]
    records[1] = SourceRecord(
        **{**records[1].__dict__, "uuid": "11111111-1111-1111-1111-111111111111"}
    )
    runs = [to_run(record) for record in records]
    audit = audit_labels(records, runs)

    assert audit.n_records == 2
    assert audit.n_step_present == 2
    assert audit.n_step_in_range == 2
    assert audit.n_type_present == 1
    assert audit.step_label_complete is True

    # Nothing in the audit may carry a step index or an error type. The file lists are FILENAMES,
    # which identify a record without saying anything about where its blame falls.
    serialised = json.dumps(audit.__dict__, default=str)
    assert "policy_violation" not in serialised
    for field_name, value in audit.__dict__.items():
        if field_name.startswith("files_"):
            assert all(item.endswith(".json") for item in value)
        else:
            assert isinstance(value, int)


# --------------------------------------------------------------- grouping and splitting


def _fake_embedder(texts: list[str]) -> np.ndarray:
    """One dimension per leading token, so 'a ...' texts are identical and 'b ...' texts differ."""
    table = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.7071, 0.7071]}
    return np.asarray([table[text.split()[0]] for text in texts], dtype=np.float32)


def test_near_duplicate_descriptions_land_in_one_group():
    grouping = third_split.group_runs(
        ["r1", "r2", "r3"],
        ["a one", "a two", "b three"],
        ["airline", "airline", "airline"],
        embedder=_fake_embedder,
    )
    assert grouping.n_groups == 2
    members = sorted(sorted(v) for v in grouping.groups.values())
    assert members == [["r1", "r2"], ["r3"]]


def test_identical_descriptions_in_different_domains_stay_apart():
    """A retail scenario and an airline scenario are different underlying tasks even when their
    wording is close: different policy, different tools."""
    grouping = third_split.group_runs(
        ["r1", "r2"], ["a one", "a two"], ["airline", "retail"], embedder=_fake_embedder
    )
    assert grouping.n_groups == 2


def test_split_never_puts_a_group_in_both_halves():
    groups = {f"g{i}": [f"r{i}_{j}" for j in range(1 + i % 4)] for i in range(60)}
    grouping = third_split.GroupResult(cosine=0.9, groups=groups)
    split = third_split.split_by_group(grouping, target_calibration=40)

    assert set(split.calibration).isdisjoint(split.test)
    assert set(split.calibration_groups).isdisjoint(split.test_groups)
    assert split.n_calibration + split.n_test == sum(len(v) for v in groups.values())
    for group, members in groups.items():
        side = "cal" if group in set(split.calibration_groups) else "test"
        pool = set(split.calibration if side == "cal" else split.test)
        assert set(members) <= pool, f"{group} straddles the split"


def test_split_is_reproducible_for_a_seed_and_changes_with_it():
    groups = {f"g{i}": [f"r{i}"] for i in range(50)}
    grouping = third_split.GroupResult(cosine=0.9, groups=groups)
    first = third_split.split_by_group(grouping, seed=42, target_calibration=15)
    again = third_split.split_by_group(grouping, seed=42, target_calibration=15)
    other = third_split.split_by_group(grouping, seed=7, target_calibration=15)

    assert first.calibration == again.calibration
    assert first.calibration != other.calibration


def test_split_lands_on_the_closest_whole_group_size_not_the_first_one_past_it():
    """Target 10 with groups of 8 and 7: taking both gives 15 (5 over), taking one gives 8 (2
    under). The closer figure wins, and nothing is dropped to reach exactly 10."""
    grouping = third_split.GroupResult(
        cosine=0.9,
        groups={"g1": [f"a{i}" for i in range(8)], "g2": [f"b{i}" for i in range(7)]},
    )
    split = third_split.split_by_group(grouping, target_calibration=10)
    assert {split.n_calibration, split.n_test} == {7, 8}
    assert split.n_calibration + split.n_test == 15


# --------------------------------------------------------------- the seal


def test_seal_round_trips_and_detects_tampering(tmp_path):
    sealed = tmp_path / "sealed.json"
    receipt = tmp_path / "receipt.json"
    labels = {"te_a": 4, "te_b": None, "te_c": 12}

    written = third_split.seal_test_labels(labels, sealed_path=sealed, receipt_path=receipt)
    assert written["n_run_ids"] == 3
    assert third_split.read_sealed_labels(sealed, receipt_path=receipt) == labels

    # The committed receipt must carry the hash and NOT the labels.
    receipt_text = receipt.read_text(encoding="utf-8")
    assert written["sha256"] in receipt_text
    assert "te_a" not in receipt_text

    sealed.write_text(sealed.read_text(encoding="utf-8").replace("4", "5"), encoding="utf-8")
    with pytest.raises(third_split.SealBroken, match="has changed since it was sealed"):
        third_split.read_sealed_labels(sealed, receipt_path=receipt)


def test_read_sealed_labels_checks_the_receipt_it_was_given(tmp_path):
    """Regression: `read_sealed_labels` used to verify an overridden file against the REPOSITORY's
    receipt, so any caller with its own seal saw a tamper error on a file nobody had touched."""
    sealed = tmp_path / "sealed.json"
    receipt = tmp_path / "receipt.json"
    third_split.seal_test_labels({"te_a": 1}, sealed_path=sealed, receipt_path=receipt)
    assert third_split.read_sealed_labels(sealed, receipt_path=receipt) == {"te_a": 1}


def test_verify_seal_complains_when_the_sealed_file_is_absent(tmp_path):
    sealed = tmp_path / "sealed.json"
    receipt = tmp_path / "receipt.json"
    third_split.seal_test_labels({"te_a": 1}, sealed_path=sealed, receipt_path=receipt)
    sealed.unlink()
    with pytest.raises(third_split.SealBroken, match="git-ignored by design"):
        third_split.verify_seal(sealed_path=sealed, receipt_path=receipt)


# --------------------------------------------------------------- prompt-length-tiered pricing


def test_haiku_55_prices_by_prompt_length():
    price = price_for("claude-haiku-5-5", "2026-12-25")
    assert price.is_tiered
    assert price.per_1m(batch=False, prompt_tokens=7_000) == (0.10, 0.50)
    assert price.per_1m(batch=True, prompt_tokens=7_000) == (0.05, 0.25)
    assert price.per_1m(batch=False, prompt_tokens=100_001) == (0.50, 2.50)
    assert price.per_1m(batch=True, prompt_tokens=100_001) == (0.25, 1.25)
    # Exactly at the threshold is the CHEAP tier: the page says "over 100,000 tokens".
    assert price.per_1m(batch=True, prompt_tokens=100_000) == (0.05, 0.25)


def test_a_tiered_price_refuses_to_guess_the_tier():
    price = price_for("claude-haiku-5-5", "2026-12-25")
    with pytest.raises(MissingPromptLength, match="priced by prompt length"):
        price.per_1m(batch=True, prompt_tokens=None)


def test_projection_tiers_on_the_per_call_prompt_not_the_aggregate():
    """The trap this guards: 400 calls x 6,000 tokens is 2.4M input tokens in total, which is far
    over the 100,000-token threshold that no single call comes near. Costing the aggregate would
    overstate Haiku 5.5 five-fold and could stop a group that is actually affordable."""
    projected = project_cost(
        "claude-haiku-5-5",
        n_calls=400,
        input_tokens_per_call=6_000,
        output_tokens_per_call=200,
        on="2026-12-25",
        batch=True,
    )
    expected = (400 * 6_000 / 1e6) * 0.05 + (400 * 200 / 1e6) * 0.25
    assert projected.list_usd == pytest.approx(expected)
    assert projected.list_usd == pytest.approx(0.14)


def test_budget_guard_batch_projection_tiers_per_call_too(tmp_path):
    from agentdoctor.data import db

    with db.open_db(tmp_path / "t.db") as conn:
        guard = BudgetGuard(conn=conn, cap_usd=20.0, caps={})
        projected = guard.project_batch(
            "claude-haiku-5-5",
            n_calls=400,
            input_tokens_per_call=6_000,
            max_output_tokens=1_600,
            batch=True,
        )
    expected = (400 * 6_000 / 1e6) * 0.05 + (400 * 1_600 / 1e6) * 0.25
    assert projected.list_usd == pytest.approx(expected)


def test_untiered_models_are_unaffected_by_the_new_field():
    """Every price that existed before DEC-099 must cost exactly as it did."""
    for model, batch_prices in (
        ("claude-sonnet-5-5", (1.0, 5.0)),
        ("claude-opus-5-6", (2.0, 10.0)),
    ):
        price = price_for(model, "2026-12-25")
        assert price.is_tiered is False
        assert price.per_1m(batch=True) == batch_prices
        # No prompt length needed, and supplying a huge one changes nothing.
        assert price.per_1m(batch=True, prompt_tokens=10_000_000) == batch_prices

    old = cost_of("openai/gpt-oss-20b", input_tokens=1_000_000, output_tokens=0, on="2026-12-25")
    assert old.list_usd == pytest.approx(0.17)
