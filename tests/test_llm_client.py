"""Task 7 tests: client, cache, budget guard, retries. Every LLM call here is mocked.

The real providers are never constructed: `LlmClient.providers` is pre-populated with a fake, so
no network call and no API key is involved (docs/09 rule 6).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from agentdoctor.data import db
from agentdoctor.llm import cache as cache_mod
from agentdoctor.llm.budget import BudgetExceeded, BudgetGuard, format_budget_report, read_spend
from agentdoctor.llm.client import (
    REPAIR_REMINDER,
    LlmClient,
    backoff_seconds,
    extract_json,
)
from agentdoctor.llm.providers import ProviderError, ProviderResponse, RateLimited
from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA, Diagnosis

MODEL = "openai/gpt-oss-20b"  # a model the real pricing.yaml knows
MESSAGES = [{"role": "system", "content": "diagnose"}, {"role": "user", "content": "trace"}]

GOOD_DIAGNOSIS = {
    "agent": "Researcher",
    "step": 2,
    "failure_type": "reasoning",
    "confidence": 0.7,
    "evidence_steps": [1, 2],
    "explanation": "wrong inference",
    "abstain": False,
}


@dataclass
class FakeProvider:
    """Returns queued replies, or raises queued exceptions, and counts its calls."""

    name: str = "groq"
    replies: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls.append(kwargs)
        if not self.replies:
            raise AssertionError("FakeProvider ran out of queued replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def ok_response(payload: Any = None, *, input_tokens: int = 1000, output_tokens: int = 100):
    body = json.dumps(GOOD_DIAGNOSIS if payload is None else payload)
    return ProviderResponse(
        text=body,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=0,
    )


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def make_client(conn: sqlite3.Connection, provider: FakeProvider, **kwargs: Any) -> LlmClient:
    """A client whose sleeps are recorded instead of taken.

    Pacing (DEC-061) is off unless a test asks for it: otherwise every retry assertion would also
    see the pacing sleep and the two would be impossible to tell apart.
    """
    slept: list[float] = []
    kwargs.setdefault("pacing", {})
    client = LlmClient(
        conn=conn,
        providers={provider.name: provider},
        sleep=slept.append,
        **kwargs,
    )
    client.slept = slept  # type: ignore[attr-defined]
    return client


def call(client: LlmClient, **kwargs: Any):
    defaults: dict[str, Any] = {
        "model": MODEL,
        "provider": "groq",
        "messages": MESSAGES,
        "schema": DIAGNOSER_JSON_SCHEMA,
        "seed": 0,
        "purpose": "pilot",
        "run_id": "r1",
        "params": {"temperature": 0, "max_output_tokens": 800},
    }
    return client.complete(**{**defaults, **kwargs})


# --------------------------------------------------------------------------- JSON extraction


def test_extract_json_handles_plain_and_fenced() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('```\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('  {"a": 1}  ') == {"a": 1}


@pytest.mark.parametrize("text", ["", "   ", "not json", "{broken", "```json\nnope\n```"])
def test_extract_json_rejects_junk(text: str) -> None:
    with pytest.raises(ValueError):
        extract_json(text)


# --------------------------------------------------------------------------- happy path


def test_successful_call_is_parsed_logged_and_charged(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider)

    parsed, record = call(client)

    assert parsed == GOOD_DIAGNOSIS
    assert record.ok and record.cached is False and record.attempts == 1
    assert record.input_tokens == 1000 and record.output_tokens == 100
    # 1000/1e6 * 0.17 + 100/1e6 * 0.36
    assert record.list_price_usd == pytest.approx(0.00017 + 0.000036)
    assert record.billed_usd == pytest.approx(record.list_price_usd)

    row = conn.execute("SELECT * FROM llm_calls").fetchone()
    assert row["status"] == "ok"
    assert row["purpose"] == "pilot"
    assert row["run_id"] == "r1"
    assert row["cache_key"] == record.cache_key


def test_role_resolves_the_model_from_config(conn: sqlite3.Connection) -> None:
    """Model IDs must come from configs/models.yaml only (docs/09 rule 11)."""
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider)

    _, record = client.complete(
        role="cheap", messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA, purpose="pilot"
    )

    assert record.model == "openai/gpt-oss-20b"
    assert record.provider == "groq"


def test_groq_request_uses_strict_json_schema(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider)

    call(client, params={"max_output_tokens": 800, "strict_json_schema": True})

    sent = provider.calls[0]
    assert sent["schema"] == DIAGNOSER_JSON_SCHEMA
    assert sent["seed"] == 0


def test_parsed_output_validates_against_the_pydantic_model(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider)

    parsed, _ = call(client)
    diagnosis = Diagnosis.model_validate(parsed)

    assert diagnosis.step == 2
    assert diagnosis.failure_type == "reasoning"
    assert diagnosis.abstain is False


# --------------------------------------------------------------------------- cache


def test_cache_hit_means_no_second_call_and_no_second_charge(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider)

    first_parsed, first = call(client)
    second_parsed, second = call(client)

    assert len(provider.calls) == 1, "the second call must be served from the cache"
    assert first_parsed == second_parsed
    assert second.cached is True
    assert second.billed_usd == 0.0
    assert second.list_price_usd == first.list_price_usd

    spend = read_spend(conn)
    assert spend.n_calls == 1
    assert spend.paid_usd == pytest.approx(first.billed_usd)


def test_cache_key_changes_with_model_messages_schema_params_and_seed() -> None:
    base = {
        "model": MODEL,
        "messages": MESSAGES,
        "schema": DIAGNOSER_JSON_SCHEMA,
        "params": {"temperature": 0},
        "seed": 0,
    }
    key = cache_mod.cache_key(**base)

    assert key == cache_mod.cache_key(**base), "must be stable"
    assert key != cache_mod.cache_key(**{**base, "model": "other"})
    assert key != cache_mod.cache_key(**{**base, "seed": 1})
    assert key != cache_mod.cache_key(**{**base, "schema": None})
    assert key != cache_mod.cache_key(**{**base, "params": {"temperature": 1}})
    assert key != cache_mod.cache_key(
        **{**base, "messages": [{"role": "user", "content": "other"}]}
    )


def test_cache_key_ignores_params_that_do_not_change_the_reply() -> None:
    base = {
        "model": MODEL,
        "messages": MESSAGES,
        "schema": None,
        "params": {"temperature": 0},
        "seed": 0,
    }
    with_timeout = {**base, "params": {"temperature": 0, "timeout": 30}}
    assert cache_mod.cache_key(**base) == cache_mod.cache_key(**with_timeout)


def test_a_different_seed_is_a_separate_call(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response(), ok_response()])
    client = make_client(conn, provider)

    call(client, seed=0)
    call(client, seed=1)

    assert len(provider.calls) == 2
    assert read_spend(conn).n_calls == 2


def test_cache_can_be_switched_off(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response(), ok_response()])
    client = make_client(conn, provider, use_cache=False)

    call(client)
    call(client)

    assert len(provider.calls) == 2


def test_a_failed_call_does_not_poison_the_cache(conn: sqlite3.Connection) -> None:
    """A failure is logged with a NULL cache key, so the successful retry still records its cost."""
    provider = FakeProvider(
        replies=[
            ProviderResponse(text="{broken", input_tokens=10, output_tokens=5),
            ok_response(),
        ]
    )
    client = make_client(conn, provider)

    parsed, record = call(client)

    assert parsed == GOOD_DIAGNOSIS
    assert record.ok
    rows = conn.execute("SELECT status, cache_key FROM llm_calls ORDER BY status").fetchall()
    statuses = {row["status"] for row in rows}
    assert statuses == {"invalid_json", "ok"}
    assert [row["cache_key"] for row in rows if row["status"] == "invalid_json"] == [None]
    assert read_spend(conn).n_calls == 2, "both the failure and the success are logged"


# --------------------------------------------------------------------------- budget guard


def test_guard_refuses_a_call_at_the_cap(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider, guard=BudgetGuard(conn, cap_usd=0.0, caps={}))

    with pytest.raises(BudgetExceeded, match="would exceed"):
        call(client)

    assert provider.calls == [], "nothing may be sent once the cap is reached"
    assert read_spend(conn).n_calls == 0


def seed_ledger(conn: sqlite3.Connection, *, paid: float, purpose: str = "pilot") -> None:
    """Put an earlier call in the ledger, so the guard sees real prior spend."""
    conn.execute(
        "INSERT INTO llm_calls (call_id, cache_key, provider, model, purpose, input_tokens, "
        "output_tokens, thinking_tokens, list_price_usd, billed_usd, free_tier, status, "
        "created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            f"seed-{purpose}-{paid}",
            None,
            "groq",
            MODEL,
            purpose,
            0,
            0,
            0,
            paid,
            paid,
            0,
            "ok",
            "2026-12-11T00:00:00Z",
        ),
    )
    conn.commit()


def test_guard_allows_a_call_under_the_cap_then_refuses_the_next(
    conn: sqlite3.Connection,
) -> None:
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider, guard=BudgetGuard(conn, cap_usd=1.00, caps={}))

    _, record = call(client)
    assert record.ok

    # now the ledger is nearly at the cap, so the next call must be refused
    seed_ledger(conn, paid=0.9999)
    provider.replies = [ok_response()]
    with pytest.raises(BudgetExceeded, match="would exceed"):
        call(client, seed=1)  # a new seed, so the cache cannot serve it

    assert len(provider.calls) == 1, "the refused call never reached the provider"


def test_guard_enforces_the_per_experiment_cap(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response()])
    guard = BudgetGuard(conn, cap_usd=20.0, caps={"pilot": 0.10})
    client = make_client(conn, provider, guard=guard)

    seed_ledger(conn, paid=0.0999, purpose="pilot")

    with pytest.raises(BudgetExceeded, match="purpose 'pilot'"):
        call(client)
    assert provider.calls == []

    # a different purpose has its own cap, so it is unaffected
    _, record = call(client, purpose="arm_a1")
    assert record.ok


def test_guard_projection_uses_max_output_not_actual(conn: sqlite3.Connection) -> None:
    """The projection must assume the worst case output, or the cap could be overshot."""
    guard = BudgetGuard(conn, cap_usd=20.0, caps={})
    projection = guard.project(MODEL, input_tokens=1000, max_output_tokens=800)

    assert projection.output_usd == pytest.approx(800 / 1e6 * 0.36)
    assert projection.input_usd == pytest.approx(1000 / 1e6 * 0.17)


def test_guard_input_estimate_is_close_to_the_real_token_count() -> None:
    """The projection's only slack is the local tokeniser, so it must track the real prompt."""
    text = "The agent failed to collect the price data for the season pass. " * 200
    messages = [{"role": "user", "content": text}]

    estimated = LlmClient.estimate_input_tokens(messages)

    # roughly 13 tokens per repetition of that sentence; allow a wide but finite band
    assert 1500 <= estimated <= 4000, estimated


def test_batch_projection_scales_with_call_count(conn: sqlite3.Connection) -> None:
    """What `--dry-run` reports before a batch."""
    guard = BudgetGuard(conn, cap_usd=20.0, caps={})
    one = guard.project_batch(
        MODEL, n_calls=1, input_tokens_per_call=2000, max_output_tokens=800
    )
    thirty = guard.project_batch(
        MODEL, n_calls=30, input_tokens_per_call=2000, max_output_tokens=800
    )

    assert thirty.list_usd == pytest.approx(30 * one.list_usd)


def test_guard_ignores_free_tier_spend_but_records_list_price(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response(input_tokens=1_000_000, output_tokens=0)])
    client = make_client(conn, provider, guard=BudgetGuard(conn, cap_usd=0.01, caps={}))

    _, record = call(client, free_tier=True)

    assert record.billed_usd == 0.0
    assert record.list_price_usd == pytest.approx(0.17)
    spend = read_spend(conn)
    assert spend.paid_usd == 0.0
    assert spend.list_usd == pytest.approx(0.17)


def test_budget_cap_cannot_be_raised_above_twenty(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentdoctor.llm import budget

    monkeypatch.setenv("BUDGET_USD", "500")
    assert budget.budget_usd() == 20.0

    monkeypatch.setenv("BUDGET_USD", "5")
    assert budget.budget_usd() == 5.0

    monkeypatch.setenv("BUDGET_USD", "nonsense")
    assert budget.budget_usd() == 20.0

    monkeypatch.delenv("BUDGET_USD")
    assert budget.budget_usd() == 20.0


def test_budget_report_shows_calls_by_purpose(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response(), ok_response()])
    client = make_client(conn, provider)
    call(client, purpose="pilot")
    call(client, purpose="arm_a1", seed=1)

    spend = read_spend(conn)
    text = format_budget_report(spend, 20.0)

    assert spend.n_calls == 2
    assert set(spend.by_purpose) == {"pilot", "arm_a1"}
    assert "pilot" in text and "arm_a1" in text
    assert "of $20.00 cap" in text


def test_budget_report_says_nothing_spent_when_empty(conn: sqlite3.Connection) -> None:
    text = format_budget_report(read_spend(conn), 20.0)
    assert "no API calls yet" in text


# --------------------------------------------------------------------------- retries


def test_invalid_json_is_repaired_once_then_succeeds(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(
        replies=[ProviderResponse(text="sorry, here you go", input_tokens=10, output_tokens=5),
                 ok_response()]
    )
    client = make_client(conn, provider)

    parsed, record = call(client)

    assert parsed == GOOD_DIAGNOSIS
    assert record.ok
    assert record.repairs == 1
    assert len(provider.calls) == 2
    # the repair attempt carries the reminder as an extra user message
    assert "only valid JSON" in provider.calls[1]["messages"][-1]["content"]


def test_two_invalid_replies_give_up_and_let_the_caller_abstain(
    conn: sqlite3.Connection,
) -> None:
    """DEC-034: one repair retry, then abstain."""
    broken = ProviderResponse(text="still not json", input_tokens=10, output_tokens=5)
    provider = FakeProvider(replies=[broken, broken])
    client = make_client(conn, provider)

    parsed, record = call(client)

    assert parsed is None
    assert record.status == "invalid_json"
    assert record.repairs == 1
    assert len(provider.calls) == 2, "exactly one repair, not more"

    # the caller turns this into an abstain, which is counted wrong
    diagnosis = Diagnosis(abstain=True)
    assert diagnosis.abstain is True


def test_invalid_json_is_still_charged(conn: sqlite3.Connection) -> None:
    """The tokens were spent even though the reply was unusable, so the ledger must show it."""
    broken = ProviderResponse(text="nope", input_tokens=1_000_000, output_tokens=0)
    provider = FakeProvider(replies=[broken, broken])
    client = make_client(conn, provider)

    call(client)

    spend = read_spend(conn)
    assert spend.paid_usd == pytest.approx(2 * 0.17)


def test_step_outside_one_to_n_is_invalid() -> None:
    """04 §4.1 point 3."""
    assert Diagnosis(step=2, agent="a").is_valid_for(3) is True
    assert Diagnosis(step=3, agent="a").is_valid_for(3) is True
    assert Diagnosis(step=4, agent="a").is_valid_for(3) is False
    assert Diagnosis(step=0, agent="a").is_valid_for(3) is False
    assert Diagnosis(step=-1, agent="a").is_valid_for(3) is False
    assert Diagnosis(step=None, agent="a").is_valid_for(3) is False
    # an abstain is a valid answer, just a wrong one for accuracy purposes
    assert Diagnosis(step=None, abstain=True).is_valid_for(3) is True


def test_429_backs_off_and_retries(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(
        replies=[RateLimited("slow down", retry_after=7), ok_response()]
    )
    client = make_client(conn, provider)

    parsed, record = call(client)

    assert parsed == GOOD_DIAGNOSIS
    assert record.attempts == 2
    assert client.slept == [7.0], "retry-after must be honoured exactly"


def test_429_gives_up_after_the_attempt_limit(conn: sqlite3.Connection) -> None:
    from agentdoctor.llm.client import MAX_ATTEMPTS

    provider = FakeProvider(replies=[RateLimited("429") for _ in range(MAX_ATTEMPTS)])
    client = make_client(conn, provider)

    parsed, record = call(client)

    assert parsed is None
    assert record.status == "error_429"
    assert MAX_ATTEMPTS == 8, "DEC-061 raised the limit from 5 to 8"
    assert len(provider.calls) == MAX_ATTEMPTS
    assert len(client.slept) == MAX_ATTEMPTS - 1, "no sleep after the final attempt"


def test_pacing_spaces_consecutive_calls_to_one_provider(conn: sqlite3.Connection) -> None:
    """DEC-061: two calls one second apart must wait out the rest of the 2 s groq interval."""
    now = [100.0]
    provider = FakeProvider(replies=[ok_response(), ok_response()])
    client = make_client(conn, provider, pacing={"groq": 2.0}, clock=lambda: now[0])

    call(client, seed=0)
    assert client.slept == [], "the first call has nothing to wait for"

    now[0] += 1.0  # only 1 s of the 2 s interval has passed
    call(client, seed=1)

    assert client.slept == [1.0], "waited the remaining second"
    assert len(provider.calls) == 2


def test_pacing_does_not_wait_when_enough_time_has_passed(conn: sqlite3.Connection) -> None:
    now = [0.0]
    provider = FakeProvider(replies=[ok_response(), ok_response()])
    client = make_client(conn, provider, pacing={"groq": 2.0}, clock=lambda: now[0])

    call(client, seed=0)
    now[0] += 5.0
    call(client, seed=1)

    assert client.slept == [], "5 s is already past the 2 s interval"


def test_pacing_is_per_provider() -> None:
    """A gemini wait must not be charged to groq, or one slow provider throttles the other."""
    import sqlite3 as sqlite

    from agentdoctor.data import db

    conn = db.connect(Path(":memory:"))
    try:
        now = [0.0]
        slept: list[float] = []
        client = LlmClient(
            conn=conn,
            sleep=slept.append,
            clock=lambda: now[0],
            pacing={"groq": 2.0, "gemini": 15.0},
        )
        assert client.pace("groq") == 0.0
        assert client.pace("gemini") == 0.0

        now[0] += 1.0
        assert client.pace("groq") == pytest.approx(1.0)
        assert client.pace("gemini") == pytest.approx(14.0)
    finally:
        assert isinstance(conn, sqlite.Connection)
        conn.close()


def test_pacing_of_zero_or_unknown_provider_never_waits() -> None:
    from agentdoctor.data import db

    conn = db.connect(Path(":memory:"))
    try:
        slept: list[float] = []
        client = LlmClient(conn=conn, sleep=slept.append, pacing={"groq": 0.0})
        assert client.pace("groq") == 0.0
        assert client.pace("not-a-provider") == 0.0
        assert slept == []
    finally:
        conn.close()


def test_real_config_sets_the_dec061_budgets_and_pacing() -> None:
    from agentdoctor.llm.pricing import load_models, model_for_role, pacing_seconds

    load_models.cache_clear()
    assert model_for_role("cheap")[2]["max_output_tokens"] == 2000
    assert model_for_role("strong")[2]["max_output_tokens"] == 1600
    assert model_for_role("strong_fallback")[2]["max_output_tokens"] == 1600

    # DEC-066 replaced DEC-061's fixed `groq: 2.0` with a token-aware budget, and DEC-064 removed
    # Gemini entirely (the Batches API queues server-side, so Anthropic needs no pacing).
    # DEC-088 (23 Dec 2026) amended the frozen value from the free tier's 8,000 to the Developer
    # tier's measured 250,000 — the one frozen value that may move, because a client-side rate
    # limiter cannot change a prompt or a returned token. The prompt cap is pinned separately by
    # `GROQ_TPM = 8000` in `diagnose/trim.py` and deliberately did NOT move with it.
    paces = pacing_seconds()
    assert paces == {"groq_tpm": 250_000.0}


def test_backoff_is_exponential_without_retry_after() -> None:
    assert backoff_seconds(1) == 2.0
    assert backoff_seconds(2) == 4.0
    assert backoff_seconds(3) == 8.0
    assert backoff_seconds(20) == 120.0, "capped at DEC-061's 120 s"
    assert backoff_seconds(1, retry_after=3) == 3.0
    assert backoff_seconds(1, retry_after=9999) == 120.0, "capped"


def test_5xx_is_retried_but_4xx_is_not(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ProviderError("boom", status=503), ok_response()])
    client = make_client(conn, provider)
    parsed, record = call(client)
    assert parsed == GOOD_DIAGNOSIS
    assert record.attempts == 2

    provider_400 = FakeProvider(replies=[ProviderError("bad request", status=400)])
    client_400 = make_client(conn, provider_400)
    parsed, record = call(client_400, seed=99)
    assert parsed is None
    assert record.status == "error_400"
    assert len(provider_400.calls) == 1, "a 4xx must not be retried"


def test_a_failed_call_records_the_provider_error_text(conn: sqlite3.Connection) -> None:
    """Without this the ledger says only 'error_400' and the cause cannot be diagnosed later.

    Two replies are queued, not one: a `json_validate_failed` 400 now earns DEC-034's single
    repair retry (the provider rejected the model's own generation against the schema, which is
    the invalid-reply case reported as a status code). Both attempts must still be logged with
    their error text.
    """
    failure = ProviderError("json_validate_failed: empty", status=400)
    provider = FakeProvider(replies=[failure, failure])
    client = make_client(conn, provider)

    call(client)

    row = conn.execute(
        "SELECT status, response_json FROM llm_calls WHERE status != 'ok'"
    ).fetchone()
    assert row["status"] == "error_400"
    payload = json.loads(row["response_json"])
    assert "json_validate_failed" in payload["error"]
    assert payload["attempts"] >= 1


def test_a_successful_call_still_stores_its_parsed_response(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ok_response()])
    client = make_client(conn, provider)

    call(client)

    row = conn.execute("SELECT response_json FROM llm_calls WHERE status = 'ok'").fetchone()
    assert json.loads(row["response_json"]) == GOOD_DIAGNOSIS


def test_every_failure_is_logged_in_llm_calls(conn: sqlite3.Connection) -> None:
    """06 §7.3: every call is recorded, failures included."""
    provider = FakeProvider(replies=[RateLimited("429"), ProviderError("boom", 503), ok_response()])
    client = make_client(conn, provider)

    call(client)

    statuses = [
        row["status"] for row in conn.execute("SELECT status FROM llm_calls ORDER BY created_at")
    ]
    assert "error_429" in statuses
    assert "error_503" in statuses
    assert "ok" in statuses


# ------------------------------------------------- transient and schema failures (13 Dec fixes)


def test_a_timeout_is_retried(conn: sqlite3.Connection) -> None:
    """Found on the router-fit run: `Request timed out.` carries no HTTP status.

    The original `is_retryable` tested `status is not None`, so the most obviously transient
    failure there is was treated as permanent and the call was abandoned after one attempt.
    """
    provider = FakeProvider(replies=[ProviderError("Request timed out."), ok_response()])
    client = make_client(conn, provider)

    parsed, record = client.complete(
        model=MODEL, provider="groq", messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA,
        purpose="test",
    )

    assert parsed == GOOD_DIAGNOSIS
    assert record.ok
    assert record.attempts == 2
    assert client.slept == [2.0], "one backoff before the retry"


def test_a_connection_error_is_retried(conn: sqlite3.Connection) -> None:
    provider = FakeProvider(replies=[ProviderError("Connection error."), ok_response()])
    client = make_client(conn, provider)
    parsed, record = client.complete(
        model=MODEL, provider="groq", messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA,
        purpose="test",
    )
    assert record.ok and parsed == GOOD_DIAGNOSIS


def test_a_plain_400_is_still_not_retried(conn: sqlite3.Connection) -> None:
    """Only transport failures and schema rejections get another attempt."""
    provider = FakeProvider(replies=[ProviderError("Bad request: model not found", status=400)])
    client = make_client(conn, provider)

    parsed, record = client.complete(
        model=MODEL, provider="groq", messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA,
        purpose="test",
    )

    assert parsed is None
    assert record.status == "error_400"
    assert record.attempts == 1
    assert len(provider.calls) == 1


def test_a_strict_schema_400_gets_one_repair_retry(conn: sqlite3.Connection) -> None:
    """DEC-034 allows one repair. Groq reports this case as a 400, not as unparsable text."""
    failure = ProviderError(
        "Error code: 400 - {'error': {'message': \"Failed to validate JSON. Please adjust your "
        "prompt. See 'failed_generation'\", 'code': 'json_validate_failed'}}",
        status=400,
    )
    provider = FakeProvider(replies=[failure, ok_response()])
    client = make_client(conn, provider)

    parsed, record = client.complete(
        model=MODEL, provider="groq", messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA,
        purpose="test",
    )

    assert parsed == GOOD_DIAGNOSIS
    assert record.repairs == 1
    # The retry carries the reminder, exactly as the text-invalid path does.
    assert provider.calls[1]["messages"][-1]["content"] == REPAIR_REMINDER


def test_a_strict_schema_400_repairs_only_once(conn: sqlite3.Connection) -> None:
    """One repair, then abstain: DEC-034 does not allow an unbounded loop."""
    failure = ProviderError(
        "Error code: 400 - Failed to validate JSON. See 'failed_generation'", status=400
    )
    provider = FakeProvider(replies=[failure, failure])
    client = make_client(conn, provider)

    parsed, record = client.complete(
        model=MODEL, provider="groq", messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA,
        purpose="test",
    )

    assert parsed is None
    assert record.status == "error_400"
    assert len(provider.calls) == 2


def test_a_tpm_413_is_retried_but_an_oversized_request_is_not() -> None:
    """Groq reports a tokens-per-minute breach as 413, and that clears by waiting.

    Measured on the router-fit run: two prompts whose own metered size was ~7,458 and ~7,085
    were refused with `Requested 8301` and `Requested 8111`. The excess over the request was 843
    and 1,026 - not constant - so `Requested` counts usage still inside the rolling window. The
    condition therefore clears on its own and is worth retrying.
    """
    tpm = ProviderError(
        "Error code: 413 - Request too large for model `openai/gpt-oss-20b` ... on tokens per "
        "minute (TPM): Limit 8000, Requested 8301",
        status=413,
    )
    assert tpm.is_tpm_window_error is True
    assert tpm.is_retryable is True

    # A 413 that is genuinely about payload size is permanent: waiting does not shrink it.
    payload = ProviderError("Error code: 413 - request body too large", status=413)
    assert payload.is_tpm_window_error is False
    assert payload.is_retryable is False


def test_a_tpm_413_recovers_on_the_retry(conn: sqlite3.Connection) -> None:
    tpm = ProviderError(
        "Error code: 413 - on tokens per minute (TPM): Limit 8000, Requested 8301", status=413
    )
    provider = FakeProvider(replies=[tpm, ok_response()])
    client = make_client(conn, provider)

    parsed, record = client.complete(
        model=MODEL, provider="groq", messages=MESSAGES, schema=DIAGNOSER_JSON_SCHEMA,
        purpose="test",
    )

    assert parsed == GOOD_DIAGNOSIS
    assert record.attempts == 2
    assert client.slept == [2.0]
    # The refused attempt is still in the ledger, at zero cost, with its error text.
    failed = conn.execute(
        "SELECT status, response_json FROM llm_calls WHERE status = 'error_413'"
    ).fetchone()
    assert "tokens per minute" in failed["response_json"]
