"""DEC-066 tests: token-aware Groq pacing. Nothing sleeps and nothing is called.

`clock` and `sleep` are injected, so every assertion is on arithmetic: the clock is a list of
timestamps the test controls, and `sleep` only records what it was asked to wait for.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from agentdoctor.data import db
from agentdoctor.llm.client import TPM_WINDOW_SECONDS, LlmClient

TPM = 8000.0  # Groq's FREE-tier limit, from its own 413 text. Still the right number for the
# unit tests below: they drive a fake clock to prove the pacer's arithmetic, and that arithmetic
# is the same whatever the limit is. The LIVE config moved to the Developer tier's 250,000 under
# DEC-088; `test_pacing_comes_from_the_real_config` is the one test that reads the real file.
LIVE_TPM = 250000.0  # DEC-086 measured, DEC-088 amended the freeze to it (prompt-freeze-v1.1)


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


class Clock:
    """A clock the test moves by hand, and which `sleep` advances."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_client(conn: sqlite3.Connection, **pacing: Any) -> tuple[LlmClient, Clock]:
    clock = Clock()
    client = LlmClient(
        conn,
        providers={},
        sleep=clock.sleep,
        clock=clock,
        pacing=pacing or {"groq_tpm": TPM},
    )
    return client, clock


def test_first_call_never_waits(conn: sqlite3.Connection) -> None:
    client, clock = make_client(conn)
    assert client.pace("groq", 4000) == 0.0
    assert clock.slept == []


def test_two_calls_inside_the_budget_do_not_wait(conn: sqlite3.Connection) -> None:
    """3,000 + 4,000 = 7,000 tokens, under 8,000, so both go straight through."""
    client, clock = make_client(conn)
    assert client.pace("groq", 3000) == 0.0
    assert client.pace("groq", 4000) == 0.0
    assert clock.slept == []


def test_a_call_that_would_breach_the_budget_waits_for_the_window(
    conn: sqlite3.Connection,
) -> None:
    """5,000 then 4,000 is 9,000 in one minute, so the second waits out the first."""
    client, clock = make_client(conn)
    client.pace("groq", 5000)
    clock.advance(10.0)  # 10 s of the 60 s window has passed

    waited = client.pace("groq", 4000)

    # The first request leaves the window 60 s after it was made, i.e. 50 s from now.
    assert waited == pytest.approx(TPM_WINDOW_SECONDS - 10.0)
    assert clock.slept == [pytest.approx(50.0)]


def test_waiting_drops_only_as_many_old_requests_as_needed(
    conn: sqlite3.Connection,
) -> None:
    """Three 3,000-token calls: the third needs just the first to age out, not both."""
    client, clock = make_client(conn)
    client.pace("groq", 3000)  # t=1000
    clock.advance(5.0)
    client.pace("groq", 3000)  # t=1005, window holds 6,000
    clock.advance(5.0)  # now t=1010

    waited = client.pace("groq", 3000)  # 6,000 + 3,000 > 8,000

    # Dropping the first call leaves 3,000 + 3,000 = 6,000, which fits — so it waits only until
    # that first call expires (t=1060), not until the second one does.
    assert waited == pytest.approx(50.0)
    assert len(clock.slept) == 1


def test_a_request_outside_the_window_costs_nothing(conn: sqlite3.Connection) -> None:
    client, clock = make_client(conn)
    client.pace("groq", 8000)
    clock.advance(TPM_WINDOW_SECONDS + 1)  # the whole window has aged out

    assert client.pace("groq", 8000) == 0.0
    assert clock.slept == []


def test_a_single_request_over_the_whole_budget_does_not_hang(
    conn: sqlite3.Connection,
) -> None:
    """8,809 tokens cannot ever fit 8,000 TPM. It must not wait forever (DEC-065's case)."""
    client, clock = make_client(conn)
    client.pace("groq", 3000)
    clock.advance(10.0)

    waited = client.pace("groq", 8809)

    # The most that can be done is drain the window, then let the provider reject it.
    assert waited == pytest.approx(50.0)
    assert len(clock.slept) == 1


def test_the_budget_holds_over_a_long_run_of_calls(conn: sqlite3.Connection) -> None:
    """The invariant that matters: no 60 s window ever exceeds the budget."""
    client, clock = make_client(conn)
    history: list[tuple[float, int]] = []

    for _ in range(20):
        requested = 3000
        client.pace("groq", requested)
        history.append((clock.now, requested))
        clock.advance(1.0)  # a fast caller, so pacing is the only thing holding the rate

    for at, _ in history:
        in_window = sum(
            tokens for when, tokens in history if at - TPM_WINDOW_SECONDS < when <= at
        )
        assert in_window <= TPM, f"window ending {at} holds {in_window} tokens"


def test_the_fixed_gap_pacer_still_works_for_a_request_rate_limit(
    conn: sqlite3.Connection,
) -> None:
    """DEC-061's seconds-based form is kept for a provider that limits by request count."""
    client, clock = make_client(conn, groq=2.0)
    assert client.pace("groq", 99_999) == 0.0  # tokens are irrelevant in this mode
    assert client.pace("groq", 99_999) == pytest.approx(2.0)
    clock.advance(5.0)
    assert client.pace("groq") == 0.0


def test_a_provider_with_no_pacing_is_not_delayed(conn: sqlite3.Connection) -> None:
    """Anthropic is not paced: the Batches API queues server-side (DEC-066)."""
    client, clock = make_client(conn)
    for _ in range(5):
        assert client.pace("anthropic", 100_000) == 0.0
    assert clock.slept == []


def test_pacing_comes_from_the_real_config() -> None:
    from agentdoctor.llm.pricing import load_models, pacing_seconds

    load_models.cache_clear()
    paces = pacing_seconds()
    assert paces == {"groq_tpm": LIVE_TPM}, (
        "DEC-066 replaced the fixed groq gap with a TPM budget, and DEC-088 amended the frozen "
        "value from the free tier's 8,000 to the Developer tier's measured 250,000"
    )


def test_the_call_path_paces_on_input_plus_output_budget(conn: sqlite3.Connection) -> None:
    """The quantity paced on must be input + max_output_tokens, which is what Groq meters."""
    import json

    from agentdoctor.llm.providers import ProviderResponse

    class Fake:
        name = "groq"

        def complete(self, **kwargs: Any) -> ProviderResponse:
            return ProviderResponse(
                text=json.dumps({"ok": True}), input_tokens=10, output_tokens=5
            )

    clock = Clock()
    client = LlmClient(
        conn,
        providers={"groq": Fake()},
        sleep=clock.sleep,
        clock=clock,
        pacing={"groq_tpm": TPM},
    )

    seen: list[tuple[int, int | None]] = []
    original = client.pace

    def spy(provider: str, requested: int = 0, metered_tokens: int | None = None) -> float:
        seen.append((requested, metered_tokens))
        return 0.0

    client.pace = spy  # type: ignore[assignment]

    messages = [{"role": "user", "content": "x" * 400}]
    client.complete(
        model="openai/gpt-oss-20b",
        provider="groq",
        messages=messages,
        schema=None,
        params={"max_output_tokens": 2000},
        purpose="test",
    )
    client.pace = original  # type: ignore[assignment]

    assert len(seen) == 1
    estimated = LlmClient.estimate_input_tokens(messages)
    requested, metered = seen[0]
    # The window is budgeted conservatively: input + the whole output budget.
    assert requested == estimated + 2000
    # Unservability is judged on what Groq will really meter: input + 276 + 485 (DEC-065).
    from agentdoctor.llm.client import GROQ_METERED_OVERHEAD

    assert GROQ_METERED_OVERHEAD == 761
    assert metered == estimated + GROQ_METERED_OVERHEAD


def test_a_prompt_at_the_cap_is_not_called_unservable(conn: sqlite3.Connection) -> None:
    """The false alarm DEC-065's measurement exposed: a 7,198-token prompt does fit 8,000 TPM.

    Budgeted as input + max_output it looks like 9,198 and used to be reported as unservable, but
    Groq meters it at 7,198 + 761 = 7,959, and the real call succeeded.
    """
    from agentdoctor.llm.client import GROQ_METERED_OVERHEAD

    client, clock = make_client(conn)
    at_cap = 7198
    waited = client.pace(
        "groq", at_cap + 2000, metered_tokens=at_cap + GROQ_METERED_OVERHEAD
    )

    assert at_cap + GROQ_METERED_OVERHEAD <= TPM
    assert waited == 0.0
    # The conservative figure is still what occupies the window.
    assert client._token_window["groq"][-1][1] == at_cap + 2000
