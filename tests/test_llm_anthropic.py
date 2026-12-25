"""DEC-064 tests: the Anthropic provider, the batch transport and the batch price.

Every call here goes through a fake client, so no key and no network are involved (docs/09 rule 6).
The live smoke test stays in `test_llm_live.py` behind the `live` marker.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agentdoctor.data import db
from agentdoctor.llm.batch import (
    AnthropicBatchRunner,
    BatchItem,
    run_with_fallback,
    safe_custom_id,
)
from agentdoctor.llm.budget import BudgetExceeded, BudgetGuard, read_spend
from agentdoctor.llm.client import LlmClient
from agentdoctor.llm.pricing import NoBatchPrice, cost_of, model_for_role, price_for
from agentdoctor.llm.providers import (
    AnthropicProvider,
    ProviderError,
    build_anthropic_request,
    provider_for,
    split_system,
)
from agentdoctor.llm.schema_convert import UnsupportedSchemaKeyword, to_anthropic_schema
from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA, Diagnosis

MODEL = "claude-sonnet-5-5"
MESSAGES = [
    {"role": "system", "content": "diagnose the failure"},
    {"role": "user", "content": "trace text"},
]
PARAMS = {"temperature": 0, "max_output_tokens": 1600, "effort": "low"}

GOOD = {
    "agent": "Researcher",
    "step": 2,
    "failure_type": "reasoning",
    "confidence": 0.7,
    "evidence_steps": [1, 2],
    "explanation": "wrong inference",
    "abstain": False,
}


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def items(n: int = 3) -> list[BatchItem]:
    return [
        BatchItem(
            custom_id=f"wwp/run.{index}",
            messages=[
                {"role": "system", "content": "diagnose the failure"},
                {"role": "user", "content": f"trace {index}"},
            ],
            run_id=f"wwp/run.{index}",
        )
        for index in range(n)
    ]


def succeeded(
    custom_id: str,
    payload: Any = None,
    *,
    text: str | None = None,
    input_tokens: int = 4000,
    output_tokens: int = 150,
):
    """One `succeeded` batch result, in the dict shape the fake client returns.

    `text` sends raw, unparsable output (what an invalid-JSON reply actually looks like); `payload`
    sends a JSON-encoded object.
    """
    body = text if text is not None else json.dumps(GOOD if payload is None else payload)
    return {
        "custom_id": custom_id,
        "result": {
            "type": "succeeded",
            "message": {
                "content": [{"type": "text", "text": body}],
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
                "stop_reason": "end_turn",
            },
        },
    }


@dataclass
class FakeBatches:
    results_by_batch: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    statuses: list[str] = field(default_factory=lambda: ["ended"])
    created: list[dict[str, Any]] = field(default_factory=list)
    retrieves: int = 0
    create_error: Exception | None = None

    def create(self, *, requests: list[dict[str, Any]]) -> dict[str, Any]:
        if self.create_error is not None:
            raise self.create_error
        self.created.append({"requests": requests})
        return {"id": "batch_test_1"}

    def retrieve(self, batch_id: str) -> dict[str, Any]:
        self.retrieves += 1
        status = self.statuses[min(self.retrieves - 1, len(self.statuses) - 1)]
        return {"id": batch_id, "processing_status": status}

    def results(self, batch_id: str):
        return iter(self.results_by_batch.get(batch_id, []))


@dataclass
class FakeAnthropic:
    """Stands in for `anthropic.Anthropic`: only the surface we actually call."""

    batches: FakeBatches = field(default_factory=FakeBatches)
    messages_replies: list[Any] = field(default_factory=list)
    messages_calls: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.messages = _FakeMessages(self)


@dataclass
class _FakeMessages:
    parent: FakeAnthropic

    @property
    def batches(self) -> FakeBatches:
        return self.parent.batches

    def create(self, **kwargs: Any) -> Any:
        self.parent.messages_calls.append(kwargs)
        if not self.parent.messages_replies:
            raise AssertionError("FakeAnthropic ran out of queued message replies")
        reply = self.parent.messages_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_runner(conn: sqlite3.Connection, client: FakeAnthropic, **kwargs: Any):
    slept: list[float] = []
    ticks = iter(range(0, 100_000, 10))

    runner = AnthropicBatchRunner(
        conn,
        client=client,
        sleep=slept.append,
        clock=lambda: float(next(ticks)),
        poll_seconds=30.0,
        **kwargs,
    )
    return runner, slept


# --------------------------------------------------------------------------- config


def test_strong_role_is_sonnet_55_on_the_batch_api() -> None:
    """DEC-064: the model id and provider come from config, never from Python (docs/09 rule 11)."""
    model, provider, params = model_for_role("strong")
    assert (model, provider) == (MODEL, "anthropic")
    assert params["effort"] == "low"
    assert params["max_output_tokens"] == 1600

    fallback_model, fallback_provider, _ = model_for_role("strong_fallback")
    assert (fallback_model, fallback_provider) == (MODEL, "anthropic")


def test_gemini_models_are_forbidden_now() -> None:
    """DEC-064 drops Gemini, so both of DEC-046's models join the `forbidden` list."""
    from agentdoctor.llm.pricing import load_models

    config = load_models()
    assert {"gemini-4-hydrogen", "gemini-3.5-flash-lite"} <= set(config["forbidden"])
    # No active role may point at a forbidden model.
    for role in config["roles"]:
        assert model_for_role(role)[0] not in set(config["forbidden"])


def test_provider_for_builds_the_anthropic_provider() -> None:
    assert isinstance(provider_for("anthropic"), AnthropicProvider)
    with pytest.raises(ValueError, match="DEC-064"):
        provider_for("openai")


# --------------------------------------------------------------------------- pricing


def test_batch_price_is_half_the_standard_price() -> None:
    price = price_for(MODEL, "2026-12-12")
    assert (price.input_per_1m, price.output_per_1m) == (2.00, 10.00)
    assert (price.input_batch_per_1m, price.output_batch_per_1m) == (1.00, 5.00)
    assert price.source.startswith("https://platform.claude.com")
    assert price.checked == "2026-12-12"


def test_cost_of_uses_the_batch_price_when_asked() -> None:
    standard = cost_of(MODEL, input_tokens=1_000_000, output_tokens=100_000, on="2026-12-12")
    batched = cost_of(
        MODEL, input_tokens=1_000_000, output_tokens=100_000, on="2026-12-12", batch=True
    )
    assert standard.list_usd == pytest.approx(2.0 + 1.0)
    assert batched.list_usd == pytest.approx(1.0 + 0.5)
    assert batched.batch is True


def test_batch_price_missing_raises_rather_than_guessing() -> None:
    """A model with no batch price must not be costed at half the standard price by assumption."""
    with pytest.raises(NoBatchPrice):
        cost_of("openai/gpt-oss-20b", input_tokens=1000, output_tokens=10, batch=True)


# --------------------------------------------------------------------------- request shape


def test_request_drops_temperature_and_lifts_the_system_prompt() -> None:
    request = build_anthropic_request(
        model=MODEL, messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )
    # claude-sonnet-5-5 rejects a non-default temperature with a 400 (DEC-064).
    assert "temperature" not in request
    assert request["system"] == "diagnose the failure"
    assert request["messages"] == [{"role": "user", "content": "trace text"}]
    assert request["max_tokens"] == 1600
    assert request["output_config"]["effort"] == "low"
    assert request["output_config"]["format"]["type"] == "json_schema"


def test_split_system_always_leaves_a_first_user_message() -> None:
    system, chat = split_system([{"role": "system", "content": "only a system prompt"}])
    assert system == "only a system prompt"
    assert chat == [{"role": "user", "content": ""}]


def test_anthropic_schema_rewrites_nullable_unions() -> None:
    converted = to_anthropic_schema(DIAGNOSER_JSON_SCHEMA)
    assert converted["properties"]["agent"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}]
    }
    assert converted["properties"]["step"] == {
        "anyOf": [{"type": "integer"}, {"type": "null"}]
    }
    # Anthropic needs these two; they are not in the dropped set.
    assert converted["additionalProperties"] is False
    assert "abstain" in converted["required"]


def test_anthropic_schema_drops_only_constraints_pydantic_still_enforces() -> None:
    """The dropped keywords are unsupported by the API — but `Diagnosis` re-checks every one."""
    converted = to_anthropic_schema(DIAGNOSER_JSON_SCHEMA)
    assert "maximum" not in converted["properties"]["confidence"]
    assert "maxItems" not in converted["properties"]["evidence_steps"]
    assert "maxLength" not in converted["properties"]["explanation"]

    with pytest.raises(ValidationError):
        Diagnosis(**{**GOOD, "confidence": 1.5})  # `maximum: 1`
    with pytest.raises(ValidationError):
        Diagnosis(**{**GOOD, "evidence_steps": [1, 2, 3, 4]})  # `maxItems: 3`
    with pytest.raises(ValidationError):
        Diagnosis(**{**GOOD, "explanation": "x" * 401})  # `maxLength: 400`


def test_anthropic_schema_raises_on_an_unknown_keyword() -> None:
    with pytest.raises(UnsupportedSchemaKeyword):
        to_anthropic_schema({"type": "object", "patternProperties": {}})


# --------------------------------------------------------------------------- the batch


def test_batch_logs_every_item_with_batch_pricing(conn: sqlite3.Connection) -> None:
    batch_items = items(3)
    client = FakeAnthropic()
    client.batches.results_by_batch["batch_test_1"] = [
        succeeded(safe_custom_id(2)),  # deliberately out of order
        succeeded(safe_custom_id(0)),
        succeeded(safe_custom_id(1)),
    ]
    runner, _ = make_runner(conn, client)

    run = runner.run(
        model=MODEL,
        items=batch_items,
        schema=DIAGNOSER_JSON_SCHEMA,
        params=PARAMS,
        purpose="promptdev",
    )

    assert run.counts == {"ok": 3}
    # Results come back in any order, so outcomes are matched by id and re-sorted to item order.
    assert [outcome.custom_id for outcome in run.outcomes] == [i.custom_id for i in batch_items]
    assert all(outcome.parsed == GOOD for outcome in run.outcomes)

    rows = conn.execute(
        "SELECT provider, model, purpose, run_id, input_tokens, output_tokens, "
        "list_price_usd, status FROM llm_calls ORDER BY run_id"
    ).fetchall()
    assert len(rows) == 3
    assert {row["provider"] for row in rows} == {"anthropic"}
    assert {row["status"] for row in rows} == {"ok"}
    # 4000 in / 150 out at the batch price: 4000/1e6*1.00 + 150/1e6*5.00
    assert rows[0]["list_price_usd"] == pytest.approx(0.004 + 0.00075)
    assert read_spend(conn).paid_usd == pytest.approx(3 * (0.004 + 0.00075))


def test_batch_serves_repeats_from_the_cache_and_submits_nothing(
    conn: sqlite3.Connection,
) -> None:
    batch_items = items(2)
    client = FakeAnthropic()
    client.batches.results_by_batch["batch_test_1"] = [
        succeeded(safe_custom_id(0)),
        succeeded(safe_custom_id(1)),
    ]
    runner, _ = make_runner(conn, client)
    first = runner.run(
        model=MODEL, items=batch_items, schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )
    assert first.submitted == 2

    second = runner.run(
        model=MODEL, items=batch_items, schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )
    assert second.served_from_cache == 2
    assert second.submitted == 0
    assert second.batch_id is None
    assert len(client.batches.created) == 1  # the second run never submitted
    assert second.billed_usd == 0.0
    assert [outcome.parsed for outcome in second.outcomes] == [GOOD, GOOD]


def test_errored_expired_and_invalid_items_are_logged_at_zero_or_cost(
    conn: sqlite3.Connection,
) -> None:
    batch_items = items(4)
    client = FakeAnthropic()
    client.batches.results_by_batch["batch_test_1"] = [
        succeeded(safe_custom_id(0)),
        {
            "custom_id": safe_custom_id(1),
            "result": {
                "type": "errored",
                "error": {"type": "invalid_request", "message": "max_tokens too large"},
            },
        },
        {"custom_id": safe_custom_id(2), "result": {"type": "expired"}},
        succeeded(safe_custom_id(3), text="I think step 2 failed."),
    ]
    runner, _ = make_runner(conn, client)
    run = runner.run(
        model=MODEL, items=batch_items, schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )

    statuses = {outcome.custom_id: outcome.status for outcome in run.outcomes}
    assert statuses[batch_items[0].custom_id] == "ok"
    assert statuses[batch_items[1].custom_id] == "error_batch_item"
    assert statuses[batch_items[2].custom_id] == "expired"
    assert statuses[batch_items[3].custom_id] == "invalid_json"

    # The provider's own error text is stored, which is what let the M1 failures be diagnosed
    # afterwards without paying to reproduce them.
    errored = conn.execute(
        "SELECT response_json FROM llm_calls WHERE status = 'error_batch_item'"
    ).fetchone()
    assert "max_tokens too large" in errored["response_json"]

    # An unanswered item costs nothing; an invalid-JSON item was generated, so it is charged.
    assert run.failed() == [
        batch_items[1].custom_id,
        batch_items[2].custom_id,
        batch_items[3].custom_id,
    ]
    paid = conn.execute(
        "SELECT status, billed_usd FROM llm_calls WHERE status != 'ok'"
    ).fetchall()
    by_status = {row["status"]: row["billed_usd"] for row in paid}
    assert by_status["error_batch_item"] == 0.0
    assert by_status["expired"] == 0.0
    assert by_status["invalid_json"] > 0.0


def test_poll_waits_on_the_injected_clock_until_the_batch_ends(
    conn: sqlite3.Connection,
) -> None:
    client = FakeAnthropic()
    client.batches.statuses = ["in_progress", "in_progress", "ended"]
    client.batches.results_by_batch["batch_test_1"] = [succeeded(safe_custom_id(0))]
    runner, slept = make_runner(conn, client)

    run = runner.run(
        model=MODEL, items=items(1), schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )

    assert run.counts == {"ok": 1}
    assert client.batches.retrieves == 3
    assert slept == [30.0, 30.0]  # two waits, no real sleeping
    assert run.turnaround_seconds > 0
    assert run.polls == 3


def test_poll_gives_up_at_the_deadline_and_logs_every_item(conn: sqlite3.Connection) -> None:
    client = FakeAnthropic()
    client.batches.statuses = ["in_progress"]
    runner, slept = make_runner(conn, client, max_wait_seconds=60.0)

    run = runner.run(
        model=MODEL, items=items(2), schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )

    assert set(run.counts) == {"error_batch_timeout"}
    assert len(slept) <= 7  # bounded by max_wait_seconds / poll_seconds, not unbounded
    rows = conn.execute("SELECT COUNT(*) AS n FROM llm_calls").fetchone()
    assert rows["n"] == 2


def test_missing_result_is_reported_not_silently_dropped(conn: sqlite3.Connection) -> None:
    client = FakeAnthropic()
    client.batches.results_by_batch["batch_test_1"] = [succeeded(safe_custom_id(0))]
    runner, _ = make_runner(conn, client)

    run = runner.run(
        model=MODEL, items=items(2), schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )
    assert run.counts == {"ok": 1, "missing": 1}


def test_budget_guard_refuses_the_batch_before_submitting(conn: sqlite3.Connection) -> None:
    client = FakeAnthropic()
    runner, _ = make_runner(conn, client, guard=BudgetGuard(conn, cap_usd=0.0001, caps={}))

    with pytest.raises(BudgetExceeded):
        runner.run(model=MODEL, items=items(3), schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS)

    assert client.batches.created == []  # nothing was submitted
    assert conn.execute("SELECT COUNT(*) AS n FROM llm_calls").fetchone()["n"] == 0


def test_submit_failure_is_logged_for_every_item_then_raised(conn: sqlite3.Connection) -> None:
    client = FakeAnthropic()
    client.batches.create_error = RuntimeError("500 server error")
    runner, _ = make_runner(conn, client)

    with pytest.raises(ProviderError):
        runner.run(model=MODEL, items=items(2), schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS)

    rows = conn.execute("SELECT status, billed_usd FROM llm_calls").fetchall()
    assert len(rows) == 2
    assert {row["status"] for row in rows} == {"error_batch_submit"}
    assert {row["billed_usd"] for row in rows} == {0.0}


# --------------------------------------------------------------------------- fallback


class FakeStandardProvider:
    """The standard-API provider, as `LlmClient` sees it."""

    name = "anthropic"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete(self, **kwargs: Any):
        from agentdoctor.llm.providers import ProviderResponse

        self.calls.append(kwargs)
        return ProviderResponse(
            text=json.dumps(GOOD), input_tokens=4000, output_tokens=150, thinking_tokens=0
        )


def test_fallback_reruns_only_the_items_the_batch_failed(conn: sqlite3.Connection) -> None:
    batch_items = items(3)
    client = FakeAnthropic()
    client.batches.results_by_batch["batch_test_1"] = [
        succeeded(safe_custom_id(0)),
        {"custom_id": safe_custom_id(1), "result": {"type": "expired"}},
        succeeded(safe_custom_id(2), text="I think step 2 failed."),
    ]
    runner, _ = make_runner(conn, client)

    standard = FakeStandardProvider()
    fallback = LlmClient(conn, guard=runner.guard, providers={"anthropic": standard}, pacing={})

    run = run_with_fallback(
        runner,
        model=MODEL,
        items=batch_items,
        schema=DIAGNOSER_JSON_SCHEMA,
        params=PARAMS,
        purpose="promptdev",
        fallback_client=fallback,
    )

    assert len(standard.calls) == 2  # only the expired and invalid-JSON items
    assert run.counts == {"ok": 3}
    assert [outcome.custom_id for outcome in run.outcomes] == [i.custom_id for i in batch_items]
    transports = {outcome.custom_id: outcome.transport for outcome in run.outcomes}
    assert transports[batch_items[1].custom_id] == "standard"
    assert transports[batch_items[0].custom_id] == "batch"

    # The fallback item is charged at the **standard** price, the batch items at the batch price.
    prices = [
        row["list_price_usd"]
        for row in conn.execute(
            "SELECT list_price_usd FROM llm_calls WHERE status = 'ok' ORDER BY list_price_usd"
        ).fetchall()
    ]
    assert prices[0] == pytest.approx(0.004 + 0.00075)  # batch
    assert prices[-1] == pytest.approx(0.008 + 0.0015)  # standard, exactly double


def test_fallback_is_skipped_when_the_batch_answered_everything(
    conn: sqlite3.Connection,
) -> None:
    client = FakeAnthropic()
    client.batches.results_by_batch["batch_test_1"] = [
        succeeded(safe_custom_id(0)),
        succeeded(safe_custom_id(1)),
    ]
    runner, _ = make_runner(conn, client)
    standard = FakeStandardProvider()
    fallback = LlmClient(conn, guard=runner.guard, providers={"anthropic": standard}, pacing={})

    run = run_with_fallback(
        runner,
        model=MODEL,
        items=items(2),
        schema=DIAGNOSER_JSON_SCHEMA,
        params=PARAMS,
        fallback_client=fallback,
    )
    assert run.counts == {"ok": 2}
    assert standard.calls == []


def test_standard_provider_refusal_becomes_a_provider_error() -> None:
    client = FakeAnthropic()
    client.messages_replies = [
        type(
            "Msg",
            (),
            {
                "stop_reason": "refusal",
                "content": [],
                "usage": type("U", (), {"input_tokens": 10, "output_tokens": 0})(),
                "id": "msg_1",
                "model": MODEL,
            },
        )()
    ]
    provider = AnthropicProvider(_client=client)
    with pytest.raises(ProviderError, match="refusal"):
        provider.complete(
            model=MODEL, messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS, seed=None
        )


def test_standard_provider_reports_tokens_without_double_counting_thinking() -> None:
    client = FakeAnthropic()
    client.messages_replies = [
        {
            "stop_reason": "end_turn",
            "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "{}"}],
            "usage": {"input_tokens": 4000, "output_tokens": 900},
            "id": "msg_2",
            "model": MODEL,
        }
    ]
    provider = AnthropicProvider(_client=client)
    response = provider.complete(
        model=MODEL, messages=MESSAGES, schema=None, params=PARAMS, seed=None
    )
    assert (response.input_tokens, response.output_tokens) == (4000, 900)
    # Anthropic counts thinking inside output_tokens, so a separate field would double-charge it.
    assert response.thinking_tokens == 0
    assert response.text == "{}"


# ------------------------------------------------------- resuming an orphaned batch (DEC-099)


def test_resume_collects_an_existing_batch_without_submitting_a_second_one(
    conn: sqlite3.Connection,
) -> None:
    """`_record_submission` has always persisted the batch id so a killed poller need not pay
    twice; until DEC-099 nothing could use it. Twice on 25 Dec 2026 the environment killed every
    background task at once and orphaned a submitted batch."""
    batch_items = items(3)
    client = FakeAnthropic()
    client.batches.results_by_batch["msgbatch_orphan"] = [
        succeeded(safe_custom_id(index)) for index in range(len(batch_items))
    ]
    runner, _ = make_runner(conn, client)

    run = runner.run(
        model=MODEL,
        items=batch_items,
        schema=DIAGNOSER_JSON_SCHEMA,
        params=PARAMS,
        purpose="promptdev",
        resume_batch_id="msgbatch_orphan",
    )

    # Nothing was submitted, and the results of the named batch were collected.
    assert client.batches.created == []
    assert run.batch_id == "msgbatch_orphan"
    assert run.submitted == len(batch_items)
    assert run.counts == {"ok": len(batch_items)}


def test_resume_parses_answers_as_answers_and_not_as_abstentions(
    conn: sqlite3.Connection,
) -> None:
    """THE BUG THIS TEST EXISTS FOR, found by DEC-099's smoke test on 25 Dec 2026.

    The first resume branch did not forward `schema` to `_finish`, which defaulted it to None, so
    `_collect` validated every reply against no schema at all: five `claude-sonnet-5-5` answers
    carrying a real step, three evidence steps and `abstain: false` were stored as five
    abstentions. The raw responses in the ledger were correct the whole time, which is exactly the
    shape of fault that survives a casual look at the numbers.
    """
    batch_items = items(3)
    answer = {
        "agent": "assistant",
        "step": 24,
        "failure_type": "reasoning",
        "confidence": 0.55,
        "evidence_steps": [22, 24, 40],
        "explanation": "treated the round-trip price as the total for three passengers",
        "abstain": False,
    }
    client = FakeAnthropic()
    client.batches.results_by_batch["msgbatch_orphan"] = [
        succeeded(safe_custom_id(index), payload=answer) for index in range(len(batch_items))
    ]
    runner, _ = make_runner(conn, client)

    run = runner.run(
        model=MODEL,
        items=batch_items,
        schema=DIAGNOSER_JSON_SCHEMA,
        params=PARAMS,
        purpose="promptdev",
        resume_batch_id="msgbatch_orphan",
    )

    assert run.counts == {"ok": len(batch_items)}
    for outcome in run.outcomes:
        assert outcome.parsed is not None, "a resumed answer must not parse as nothing"
        assert outcome.parsed["step"] == 24
        assert outcome.parsed["abstain"] is False


def test_resume_and_a_normal_run_produce_the_same_outcomes(
    conn: sqlite3.Connection,
) -> None:
    """The resume path shares `_finish` with the submit path precisely so the two cannot drift.
    Asserted on the outcomes rather than trusted to the refactor."""
    batch_items = items(3)
    payload = {
        "agent": "assistant",
        "step": 7,
        "failure_type": "action",
        "confidence": 0.5,
        "evidence_steps": [7],
        "explanation": "cancelled without confirming",
        "abstain": False,
    }
    results = [succeeded(safe_custom_id(i), payload=payload) for i in range(len(batch_items))]

    submitted_client = FakeAnthropic()
    submitted_client.batches.results_by_batch["batch_test_1"] = results
    submit_runner, _ = make_runner(conn, submitted_client, use_cache=False)
    submitted = submit_runner.run(
        model=MODEL, items=batch_items, schema=DIAGNOSER_JSON_SCHEMA, params=PARAMS
    )

    resumed_client = FakeAnthropic()
    resumed_client.batches.results_by_batch["msgbatch_orphan"] = results
    resume_runner, _ = make_runner(conn, resumed_client, use_cache=False)
    resumed = resume_runner.run(
        model=MODEL,
        items=batch_items,
        schema=DIAGNOSER_JSON_SCHEMA,
        params=PARAMS,
        resume_batch_id="msgbatch_orphan",
    )

    assert submitted.counts == resumed.counts
    assert [o.parsed for o in submitted.outcomes] == [o.parsed for o in resumed.outcomes]
    assert [o.status for o in submitted.outcomes] == [o.status for o in resumed.outcomes]
