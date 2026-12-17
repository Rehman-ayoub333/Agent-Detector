"""Task 8 tests: view rendering, prompt loading, the Diagnoser, dry runs, plan projection.

No API calls: the client is driven by the same FakeProvider pattern as the task-7 tests.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from agentdoctor.data import db
from agentdoctor.data.parse_wwp import parse_wwp
from agentdoctor.diagnose import diagnoser as dg
from agentdoctor.diagnose.arms import (
    ARMS,
    NeedsApproval,
    NotScored,
    dry_run_arm,
    run_arm,
)
from agentdoctor.diagnose.view import (
    build_diagnoser_input,
    filtered_drop,
    filtered_indices,
    render_full_log,
    render_step,
)
from agentdoctor.eval.plan_cost import TokenProfile, project_plan, r14_options
from agentdoctor.llm.client import LlmClient
from agentdoctor.llm.providers import ProviderResponse
from agentdoctor.schema import Label, Meta, Run, Step, Task
from conftest import needs_scorer_artefacts

GOOD = {
    "agent": "node_0",
    "step": 2,
    "failure_type": "reasoning",
    "confidence": 0.7,
    "evidence_steps": [2],
    "explanation": "wrong inference",
    "abstain": False,
}


@dataclass
class FakeProvider:
    name: str = "groq"
    replies: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    default: Any = None

    def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls.append(kwargs)
        if self.replies:
            reply = self.replies.pop(0)
        elif self.default is not None:
            reply = self.default
        else:
            raise AssertionError("no reply queued")
        if isinstance(reply, Exception):
            raise reply
        return reply


def reply(payload: dict | None = None) -> ProviderResponse:
    return ProviderResponse(
        text=json.dumps(GOOD if payload is None else payload),
        input_tokens=1200,
        output_tokens=90,
        thinking_tokens=40,
    )


def make_run(run_id: str = "r1", n_steps: int = 3, label_step: int = 2) -> Run:
    return Run(
        run_id=run_id,
        source="who_when_pro",
        task=Task(question="What is 2 + 2?", reference_answer="4"),
        agents=["node_0", "node_1"],
        steps=[
            Step(
                idx=i + 1,
                agent="node_0" if i % 2 == 0 else "node_1",
                kind="tool_call" if i == 1 else "message",
                content=f"body of step {i + 1}",
                tool_name="code_interpreter" if i == 1 else None,
                tool_args={"code": "print(1)"} if i == 1 else None,
                reasoning="thinking about it" if i == 1 else None,
            )
            for i in range(n_steps)
        ],
        label=Label(agent="node_0", step=label_step, mode="R.4", family="reasoning"),
        meta=Meta(framework="macnet", benchmark="humaneval", group_id="g"),
    )


def _score_run(conn: sqlite3.Connection, run: Run, *, order: list[int]) -> None:
    """Give one run a `step_scores` ranking, best first, so a filtered arm may run over it."""
    ranked = order + [step.idx for step in run.steps if step.idx not in order]
    conn.executemany(
        "INSERT OR REPLACE INTO step_scores (run_id, idx, scorer_version, score, rank) "
        "VALUES (?,?,?,?,?)",
        [
            (run.run_id, idx, "v1", 1.0 - 0.01 * rank, rank + 1)
            for rank, idx in enumerate(ranked)
        ],
    )
    conn.commit()



# --------------------------------------------------------------------------- view


def test_render_step_keeps_reasoning_and_tool_args() -> None:
    """03 §3.7: stripping decision content destroys origin-step accuracy."""
    run = make_run()
    rendered = render_step(run.steps[1])

    assert "[step 2]" in rendered
    assert "(node_1)" in rendered
    assert "tool_call" in rendered
    assert "tool=code_interpreter" in rendered
    assert "reasoning: thinking about it" in rendered
    assert "code=print(1)" in rendered
    assert "body of step 2" in rendered


def test_render_step_uses_original_indices() -> None:
    """A filtered view must stay comparable with a full view (DEC-011)."""
    run = make_run(n_steps=5)
    for step in run.steps:
        assert f"[step {step.idx}]" in render_step(step)


def test_render_step_clips_a_runaway_step() -> None:
    step = Step(idx=1, content="x" * 50_000)
    rendered = render_step(step)

    assert len(rendered) < 3000
    assert "[truncated]" in rendered


def test_render_full_log_lists_every_step_in_order() -> None:
    run = make_run(n_steps=4)
    text = render_full_log(run)

    positions = [text.index(f"[step {i}]") for i in range(1, 5)]
    assert positions == sorted(positions)


def test_build_diagnoser_input_withholds_the_reference_answer() -> None:
    """DEC-005 / 03 §1: the main setting shows no ground truth."""
    fields = build_diagnoser_input(make_run())

    assert fields["task"] == "What is 2 + 2?"
    assert fields["n_steps"] == 3
    assert fields["view"] == "full"
    assert "4" not in json.dumps({k: v for k, v in fields.items() if k != "steps_text"})
    assert "reference_answer" not in fields


def test_build_diagnoser_input_rejects_an_unknown_view() -> None:
    with pytest.raises(ValueError, match="unknown view"):
        build_diagnoser_input(make_run(), view="summary")


def test_filtered_view_is_dec_011s_shape() -> None:
    """task + agents + step 1 + top-k +/-1 + last step, with the original indices kept."""
    run = make_run(n_steps=10)

    assert filtered_indices(run, [5]) == [1, 4, 5, 6, 10]
    assert filtered_indices(run, [5, 8]) == [1, 4, 5, 6, 7, 8, 9, 10]
    assert filtered_drop(run, [5]) == [2, 3, 7, 8, 9]


def test_filtered_view_clamps_at_both_ends_and_never_duplicates() -> None:
    run = make_run(n_steps=4)

    assert filtered_indices(run, [1]) == [1, 2, 4], "step 0 does not exist"
    assert filtered_indices(run, [4]) == [1, 3, 4], "step 5 does not exist"
    assert filtered_indices(run, []) == [1, 4], "no ranking leaves only the fixed part"
    assert filtered_indices(make_run(n_steps=1, label_step=1), [1]) == [1]


def test_filtered_view_hides_the_other_steps_but_keeps_their_numbers() -> None:
    run = make_run(n_steps=10)
    fields = build_diagnoser_input(run, view="filtered", drop=filtered_drop(run, [5]))

    assert fields["view"] == "filtered"
    assert fields["n_steps"] == 10, "the answer space stays 1..n even when steps are hidden"
    for idx in (1, 4, 5, 6, 10):
        assert f"[step {idx}]" in fields["steps_text"]
    for idx in (2, 3, 7, 8, 9):
        assert f"[step {idx}]" not in fields["steps_text"]
    assert "trimmed" in fields["steps_text"], "a gap must be visible, not silent"


def test_the_filtered_view_is_smaller_than_the_full_one(conn: sqlite3.Connection) -> None:
    run = make_run(n_steps=12)
    db.write_runs(conn, [run])
    _score_run(conn, run, order=[6, 2, 11])

    full, _ = dg.capped_messages(conn, run, view="full")
    filtered, _ = dg.capped_messages(conn, run, view="filtered")

    assert LlmClient.estimate_input_tokens(filtered) < LlmClient.estimate_input_tokens(full)


# --------------------------------------------------------------------------- prompt


def test_prompt_v0_loads_and_hashes() -> None:
    prompt = dg.load_prompt()

    assert prompt.name == "diagnoser_v0"
    assert len(prompt.sha256) == 64
    assert len(prompt.short_hash) == 12
    assert "decisive error" in prompt.system
    assert "{steps_text}" in prompt.user


def test_prompt_hash_changes_with_the_text(tmp_path: Path) -> None:
    first = tmp_path / "a.md"
    first.write_text("## SYSTEM\nbe good\n## USER\n{steps_text}\n", encoding="utf-8")
    second = tmp_path / "b.md"
    second.write_text("## SYSTEM\nbe better\n## USER\n{steps_text}\n", encoding="utf-8")

    assert dg.load_prompt(first).sha256 != dg.load_prompt(second).sha256


def test_prompt_file_must_have_both_markers(tmp_path: Path) -> None:
    broken = tmp_path / "broken.md"
    broken.write_text("just instructions\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain"):
        dg.load_prompt(broken)


def test_prompt_v0_states_every_failure_type() -> None:
    system = dg.load_prompt().system
    for family in (
        "perception",
        "reasoning",
        "planning",
        "action",
        "verification",
        "coordination",
        "unknown",
    ):
        assert family in system


def test_prompt_v0_asks_for_the_earliest_step_and_allows_abstain() -> None:
    system = dg.load_prompt().system
    assert "earliest" in system.lower()
    assert "abstain" in system.lower()


def test_fewshot_examples_are_train_only() -> None:
    """03 §4: a val example would contaminate router-fit and prompt-dev."""
    examples = dg.load_fewshot()
    assert examples, "prompts/fewshot_wwp_train.json should be built"
    for example in examples:
        assert example["split"] == "train"
        assert example["run_id"]
        assert json.loads(example["output"])["step"]


def test_fewshot_rejects_a_non_train_example(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"examples": [{"run_id": "x", "split": "val", "input": "", "output": "{}"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="only the train split"):
        dg.load_fewshot(path)


def test_missing_fewshot_file_is_not_an_error(tmp_path: Path) -> None:
    assert dg.load_fewshot(tmp_path / "absent.json") == []


def test_build_messages_fills_every_placeholder() -> None:
    messages = dg.build_messages(make_run(), fewshot=[])

    assert [m["role"] for m in messages] == ["system", "user"]
    combined = messages[0]["content"] + messages[1]["content"]
    for placeholder in ("{task}", "{agents}", "{n_steps}", "{view}", "{steps_text}", "{fewshot}"):
        assert placeholder not in combined
    assert "What is 2 + 2?" in messages[1]["content"]
    assert "node_0, node_1" in messages[1]["content"]


# --------------------------------------------------------------------------- diagnoser


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def test_diagnose_run_parses_and_validates(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[reply()])
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    outcome = dg.diagnose_run(client, make_run(), role="cheap", purpose="pilot")

    assert outcome.diagnosis.step == 2
    assert outcome.diagnosis.agent == "node_0"
    assert outcome.abstained is False
    assert outcome.record.ok
    assert outcome.prompt_hash == dg.load_prompt().short_hash


def test_diagnose_run_abstains_on_an_out_of_range_step(conn: sqlite3.Connection) -> None:
    """04 §4.1 point 3: a step outside 1..n is invalid, so it becomes an abstain."""
    provider = FakeProvider(replies=[reply({**GOOD, "step": 99})])
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    outcome = dg.diagnose_run(client, make_run(n_steps=3), role="cheap")

    assert outcome.abstained is True
    assert outcome.diagnosis.step is None


def test_diagnose_run_abstains_on_unparseable_output(conn: sqlite3.Connection) -> None:
    broken = ProviderResponse(text="not json", input_tokens=10, output_tokens=5)
    provider = FakeProvider(replies=[broken, broken])
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    outcome = dg.diagnose_run(client, make_run(), role="cheap")

    assert outcome.abstained is True
    assert outcome.record.status == "invalid_json"


def test_diagnose_run_abstains_when_the_schema_is_violated(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[reply({**GOOD, "confidence": 5.0})])
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    outcome = dg.diagnose_run(client, make_run(), role="cheap")
    assert outcome.abstained is True


def test_a_model_abstain_is_passed_through(conn: sqlite3.Connection) -> None:
    payload = {**GOOD, "abstain": True, "step": None, "agent": None}
    provider = FakeProvider(replies=[reply(payload)])
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    outcome = dg.diagnose_run(client, make_run(), role="cheap")
    assert outcome.abstained is True


# --------------------------------------------------------------------------- arms


def test_arm_table_matches_the_spec() -> None:
    assert ARMS["A1"] == ("cheap", "full")
    assert ARMS["A2"] == ("strong", "full")
    assert ARMS["A3"] == ("cheap", "filtered")
    assert ARMS["A4"] == ("strong", "filtered")


def test_dry_run_calls_nothing_and_projects_a_cost(
    conn: sqlite3.Connection, wwp_jsonl: Path, tmp_path: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])

    projection = dry_run_arm(conn, arm="A1", dataset="val", seeds=(0,))

    assert projection.n_runs == 3
    assert projection.n_calls == 3
    assert projection.n_cached == 0
    assert projection.list_usd > 0
    assert projection.median_input_tokens > 0
    assert "DRY RUN" in projection.describe()
    assert conn.execute("SELECT COUNT(*) AS n FROM llm_calls").fetchone()["n"] == 0


def test_dry_run_scales_with_seeds(conn: sqlite3.Connection, wwp_jsonl: Path) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])

    one = dry_run_arm(conn, arm="A1", dataset="val", seeds=(0,))
    three = dry_run_arm(conn, arm="A1", dataset="val", seeds=(0, 1, 2))

    assert three.n_calls == 3 * one.n_calls
    assert three.list_usd == pytest.approx(3 * one.list_usd, rel=1e-6)


def test_dry_run_rejects_an_unknown_arm(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="unknown arm"):
        dry_run_arm(conn, arm="A9", dataset="val")


def test_a_filtered_arm_refuses_runs_the_scorer_has_not_scored(
    conn: sqlite3.Connection, wwp_jsonl: Path
) -> None:
    """DEC-011: with no ranking the filtered view is not the arm the paper names."""
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])

    with pytest.raises(NotScored, match="step scores"):
        dry_run_arm(conn, arm="A3", dataset="val")


def test_a3_is_cheaper_to_project_than_a1_on_the_same_set(
    conn: sqlite3.Connection, wwp_jsonl: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])
    for run in runs:
        _score_run(conn, run, order=[run.n_steps])

    full = dry_run_arm(conn, arm="A1", dataset="val")
    filtered = dry_run_arm(conn, arm="A3", dataset="val")

    assert filtered.n_calls == full.n_calls
    assert filtered.mean_input_tokens <= full.mean_input_tokens
    assert filtered.list_usd <= full.list_usd
    assert conn.execute("SELECT COUNT(*) AS n FROM llm_calls").fetchone()["n"] == 0


@needs_scorer_artefacts
def test_a3_runs_end_to_end_and_stores_its_own_predictions(
    conn: sqlite3.Connection, wwp_jsonl: Path, tmp_path: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])
    for run in runs:
        _score_run(conn, run, order=[2])

    provider = FakeProvider(default=reply())
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    result = run_arm(
        conn,
        arm="A3",
        dataset="val",
        client=client,
        purpose="pilot",
        run_log=tmp_path / "runs.md",
    )

    assert result.n_calls == 3
    stored = conn.execute(
        "SELECT COUNT(*) AS n FROM predictions WHERE system = 'A3'"
    ).fetchone()["n"]
    assert stored == 3
    assert (
        conn.execute("SELECT COUNT(*) AS n FROM predictions WHERE system = 'A1'").fetchone()["n"]
        == 0
    ), "A3 must not be stored as A1"

    sent = provider.calls[0]["messages"][-1]["content"]
    assert "filtered" in sent, "the view is named in the prompt the model is sent"


@needs_scorer_artefacts
def test_a3_and_a1_do_not_share_a_cache_entry(
    conn: sqlite3.Connection, wwp_jsonl: Path, tmp_path: Path
) -> None:
    """Different prompts, so different keys - otherwise A3 would be served A1's answers."""
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])
    for run in runs:
        _score_run(conn, run, order=[2])

    provider = FakeProvider(default=reply())
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)
    for arm in ("A1", "A3"):
        run_arm(
            conn,
            arm=arm,
            dataset="val",
            client=client,
            purpose="pilot",
            run_log=tmp_path / "runs.md",
        )

    keys = conn.execute("SELECT COUNT(DISTINCT cache_key) AS n FROM llm_calls").fetchone()["n"]
    assert keys == 6, "3 runs x 2 views, with nothing served from the other view's cache"


@needs_scorer_artefacts
def test_a4_runs_end_to_end_over_the_filtered_view(
    conn: sqlite3.Connection, wwp_jsonl: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A4 is the strong model over the filtered view (DEC-011). No real call is made."""
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])
    for run in runs:
        _score_run(conn, run, order=[2])

    provider = FakeProvider(name="anthropic", default=reply())
    client = LlmClient(conn=conn, providers={"anthropic": provider}, sleep=lambda _s: None)
    monkeypatch.setattr("agentdoctor.diagnose.arms.uses_batch", lambda role: False)

    result = run_arm(
        conn,
        arm="A4",
        dataset="val",
        client=client,
        purpose="pilot",
        approve_over_limit=True,
        run_log=tmp_path / "runs.md",
    )

    assert result.n_calls == 3
    assert (
        conn.execute("SELECT COUNT(*) AS n FROM predictions WHERE system = 'A4'").fetchone()["n"]
        == 3
    )


def test_run_arm_refuses_a_batch_over_the_ask_first_limit(
    conn: sqlite3.Connection, wwp_jsonl: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """docs/09 rule 5: over $0.10 projected paid, stop and ask."""
    from agentdoctor.diagnose import arms as arms_mod

    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])
    monkeypatch.setattr(arms_mod, "ASK_FIRST_USD", 0.0)

    provider = FakeProvider(default=reply())
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    with pytest.raises(NeedsApproval, match="rule 5"):
        run_arm(conn, arm="A1", dataset="val", client=client, run_log=tmp_path / "runs.md")

    assert provider.calls == [], "nothing may be sent before approval"


@needs_scorer_artefacts
def test_run_arm_stores_predictions_and_tokens(
    conn: sqlite3.Connection, wwp_jsonl: Path, tmp_path: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])

    provider = FakeProvider(default=reply())
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    result = run_arm(
        conn,
        arm="A1",
        dataset="val",
        client=client,
        purpose="pilot",
        # Never the real results/arm_runs.md: a test row in a committed file reads as a real run.
        run_log=tmp_path / "runs.md",
    )

    assert result.n_calls == 3
    assert len(result.input_tokens) == 3
    assert result.list_usd > 0
    assert result.n_abstain == 0

    stored = conn.execute(
        "SELECT run_id, step, agent, family, confidence, abstain FROM predictions "
        "WHERE system = 'A1' ORDER BY run_id"
    ).fetchall()
    assert len(stored) == 3
    assert stored[0]["step"] == 2
    assert stored[0]["family"] == "reasoning"
    assert stored[0]["confidence"] == pytest.approx(0.7)
    assert stored[0]["abstain"] == 0


@needs_scorer_artefacts
def test_run_arm_second_pass_is_served_from_the_cache(
    conn: sqlite3.Connection, wwp_jsonl: Path, tmp_path: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])

    provider = FakeProvider(default=reply())
    client = LlmClient(conn=conn, providers={"groq": provider}, sleep=lambda _s: None)

    log = tmp_path / "runs.md"  # never the committed results/arm_runs.md
    run_arm(conn, arm="A1", dataset="val", client=client, run_log=log)
    sent = len(provider.calls)
    second = run_arm(conn, arm="A1", dataset="val", client=client, run_log=log)

    assert len(provider.calls) == sent, "no new provider calls"
    assert second.n_cached == 3
    assert second.paid_usd == 0.0

    dry = dry_run_arm(conn, arm="A1", dataset="val", seeds=(0,))
    assert dry.n_cached == 3
    assert dry.n_calls == 0
    assert dry.paid_usd == 0.0


# --------------------------------------------------------------------------- plan projection


def cheap_profile(**kwargs: Any) -> TokenProfile:
    defaults = {
        "model": "openai/gpt-oss-20b",
        "input_tokens": 1000.0,
        "output_tokens": 100.0,
        "thinking_tokens": 0.0,
    }
    return TokenProfile(**{**defaults, **kwargs})


def strong_profile(**kwargs: Any) -> TokenProfile:
    defaults = {
        "model": "gemini-4-hydrogen",
        "input_tokens": 1000.0,
        "output_tokens": 100.0,
        "thinking_tokens": 50.0,
    }
    return TokenProfile(**{**defaults, **kwargs})


def test_plan_projection_with_fixed_token_numbers() -> None:
    """Hand-computed: one arm, one set, so the arithmetic can be checked by hand."""
    projection = project_plan(
        {"cheap": cheap_profile()},
        sets={"testA": 100},
        arms={"A1": ("cheap", "full")},
        on="2026-12-11",
    )

    assert len(projection.lines) == 1
    line = projection.lines[0]
    assert line.n_calls == 300  # 100 runs x 3 seeds (DEC-033)
    # input 300 * 1000 = 300k tokens at $0.17/1M = $0.051
    # output 300 * 100 = 30k tokens at $0.36/1M = $0.0108
    assert line.list_usd == pytest.approx(0.051 + 0.0108)
    assert projection.paid_usd == pytest.approx(0.0618)


def test_plan_projection_uses_one_seed_for_strong_arms() -> None:
    """DEC-033."""
    projection = project_plan(
        {"cheap": cheap_profile(), "strong": strong_profile()},
        sets={"testA": 100},
        arms={"A1": ("cheap", "full"), "A2": ("strong", "full")},
        on="2026-12-11",
    )
    by_arm = {line.arm: line for line in projection.lines}

    assert by_arm["A1"].seeds == 3
    assert by_arm["A1"].n_calls == 300
    assert by_arm["A2"].seeds == 1
    assert by_arm["A2"].n_calls == 100


def test_plan_projection_bills_thinking_tokens_as_output() -> None:
    with_thinking = project_plan(
        {"strong": strong_profile(thinking_tokens=100.0)},
        sets={"testA": 10},
        arms={"A2": ("strong", "full")},
        on="2026-12-11",
    )
    without = project_plan(
        {"strong": strong_profile(thinking_tokens=0.0)},
        sets={"testA": 10},
        arms={"A2": ("strong", "full")},
        on="2026-12-11",
    )
    assert with_thinking.paid_usd > without.paid_usd


def test_filtered_arms_are_cheaper_than_full_arms() -> None:
    projection = project_plan(
        {"cheap": cheap_profile()},
        sets={"testA": 100},
        arms={"A1": ("cheap", "full"), "A3": ("cheap", "filtered")},
        filtered_fraction=0.5,
        on="2026-12-11",
    )
    by_arm = {line.arm: line for line in projection.lines}

    assert by_arm["A3"].input_tokens == pytest.approx(0.5 * by_arm["A1"].input_tokens)
    assert by_arm["A3"].list_usd < by_arm["A1"].list_usd


def test_free_tier_profile_zeroes_the_paid_total_but_not_the_list() -> None:
    projection = project_plan(
        {"strong": strong_profile(free_tier=True)},
        sets={"testA": 100},
        arms={"A2": ("strong", "full")},
        on="2026-12-11",
    )
    assert projection.paid_usd == 0.0
    assert projection.list_usd > 0.0


def test_fits_budget_and_r14_options() -> None:
    cheap = project_plan(
        {"cheap": cheap_profile()}, sets={"testA": 10}, arms={"A1": ("cheap", "full")},
        on="2026-12-11",
    )
    assert cheap.fits_budget(20.0)

    expensive = project_plan(
        {"strong": strong_profile(input_tokens=200_000.0, output_tokens=5000.0)},
        sets={"testA": 184},
        arms={"A2": ("strong", "full")},
        on="2026-12-11",
    )
    assert not expensive.fits_budget(20.0)

    options = r14_options(expensive, 20.0)
    assert any("over" in option for option in options)
    assert any("Batch API" in option for option in options)
    assert any("flash-lite" in option for option in options)


def test_projection_skips_roles_with_no_profile() -> None:
    projection = project_plan({"cheap": cheap_profile()}, on="2026-12-11")
    assert {line.arm for line in projection.lines} == {"A1", "A3"}
    assert projection.assumptions


# ------------------------------------------------- DEC-070 daily runner: prediction accumulation


def _arm_result(runs: list[tuple[str, int]], *, dataset: str = "testB") -> Any:
    """An ArmResult carrying just the predictions a single invocation produced."""
    from agentdoctor.diagnose.arms import ArmResult

    result = ArmResult(arm="A1", dataset=dataset, model="m", prompt_hash="71f39b0e3c38")
    result.predictions = [
        (run_id, seed, 3, "agent_0", "reasoning", 0.8, False) for run_id, seed in runs
    ]
    return result


def _seed_runs(conn: sqlite3.Connection, run_ids: list[str]) -> None:
    """`predictions.run_id` is a foreign key, so the runs have to exist first."""
    conn.executemany(
        "INSERT OR IGNORE INTO runs (run_id, source, n_steps, n_agents, is_multi_agent, "
        "agents_json) VALUES (?,?,?,?,?,?)",
        [(run_id, "wwp", 6, 2, 1, "[]") for run_id in run_ids],
    )
    conn.commit()


def _stored(conn: sqlite3.Connection, seed: int = 0) -> set[str]:
    return {
        row["run_id"]
        for row in conn.execute(
            "SELECT run_id FROM predictions WHERE system = 'A1' AND COALESCE(seed, 0) = ?",
            (seed,),
        )
    }


def test_a_later_daily_slice_does_not_wipe_an_earlier_one(conn: sqlite3.Connection) -> None:
    """Regression, 15 Dec 2026.

    DEC-070's runner calls the arm once a day on a *slice* of a set. The stale-row delete used to
    cover the whole (arm, set, seed), while the insert only covered the current invocation, so
    each day erased the previous days' rows: Test B went from 34 stored to 23 on 15 Dec. DEC-070
    promises the runner is resume-safe and skips a set whose predictions are all stored for that
    seed, so the wide delete broke a documented guarantee, not just tidiness.
    """
    from agentdoctor.diagnose.arms import _store_arm_predictions

    _seed_runs(conn, ["r1", "r2", "r3", "r4"])
    _store_arm_predictions(conn, _arm_result([("r1", 0), ("r2", 0)]))
    _store_arm_predictions(conn, _arm_result([("r3", 0), ("r4", 0)]))

    assert _stored(conn) == {"r1", "r2", "r3", "r4"}, "day 2 must not erase day 1"


def test_rewriting_the_same_run_replaces_rather_than_duplicates(conn: sqlite3.Connection) -> None:
    """The per-run delete must still clear that run's stale row, or a replay would double it."""
    from agentdoctor.diagnose.arms import _store_arm_predictions

    _seed_runs(conn, ["r1"])
    _store_arm_predictions(conn, _arm_result([("r1", 0)]))
    _store_arm_predictions(conn, _arm_result([("r1", 0)]))

    rows = conn.execute(
        "SELECT COUNT(*) AS n FROM predictions WHERE run_id = 'r1' AND system = 'A1'"
    ).fetchone()
    assert rows["n"] == 1


def test_one_seed_does_not_disturb_another(conn: sqlite3.Connection) -> None:
    """DEC-033's three seeds are run in separate sessions, so they must not overwrite each other."""
    from agentdoctor.diagnose.arms import _store_arm_predictions

    _seed_runs(conn, ["r1", "r2"])
    _store_arm_predictions(conn, _arm_result([("r1", 0), ("r2", 0)]))
    _store_arm_predictions(conn, _arm_result([("r1", 1), ("r2", 1)]))

    assert _stored(conn, seed=0) == {"r1", "r2"}
    assert _stored(conn, seed=1) == {"r1", "r2"}


def test_one_set_does_not_disturb_another(conn: sqlite3.Connection) -> None:
    """`config_hash` carries the dataset, so routerfit's rows must survive a testB write."""
    from agentdoctor.diagnose.arms import _store_arm_predictions

    _seed_runs(conn, ["r1", "r2"])
    _store_arm_predictions(conn, _arm_result([("r1", 0)], dataset="routerfit"))
    _store_arm_predictions(conn, _arm_result([("r2", 0)], dataset="testB"))

    assert _stored(conn) == {"r1", "r2"}
