"""Live provider smoke tests. **Skipped by default.**

Run them by hand once the keys are in `.env`:

    uv run pytest -m live -v

Each test makes **one** tiny call with a short prompt, so the pair costs well under $0.01
(docs/09 rule 6). Both go through the real client, so they also prove the ledger, the cache and
the budget guard work end to end against the live APIs.

They use the configured `max_output_tokens` rather than a smaller override: `gpt-oss-20b` spends
completion tokens on reasoning before it emits the JSON, and a 300-token cap made Groq return an
empty generation and reject it with `json_validate_failed`.
"""

from __future__ import annotations

import os
import sqlite3

import pytest

from agentdoctor.data import db
from agentdoctor.llm.budget import read_spend
from agentdoctor.llm.client import LlmClient
from agentdoctor.llm.pricing import model_for_role
from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA, Diagnosis

pytestmark = pytest.mark.live

# A three-step toy trace, so the whole prompt is a few hundred tokens.
SMOKE_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You find the decisive error in a failed multi-agent run: the earliest step whose "
            "correction would most likely have led to success. Reply with JSON only."
        ),
    },
    {
        "role": "user",
        "content": (
            "Task: What is 2 + 2?\n"
            "Agents: Planner, Solver, Checker\n"
            "n_steps: 3\n"
            "[step 1] (Planner) Add the two numbers.\n"
            "[step 2] (Solver) 2 + 2 = 5.\n"
            "[step 3] (Checker) Looks right, final answer 5.\n"
        ),
    },
]


@pytest.fixture
def conn() -> sqlite3.Connection:
    """The **real** ledger database, not a temporary one.

    These tests spend real money, so the spend has to land in the ledger the $20 cap is checked
    against (DEC-004). A throwaway database would make `agentdoctor budget` understate what was
    actually spent. The calls are tagged `purpose='smoke'`, so experiment reporting can still
    exclude them.
    """
    connection = db.connect()
    yield connection
    connection.close()


def _smoke(conn: sqlite3.Connection, role: str, key_name: str) -> None:
    from agentdoctor.cli import load_env

    load_env()  # the keys live in .env, not in the shell
    if not os.environ.get(key_name):
        pytest.skip(f"{key_name} is not set in .env")

    model, provider, params = model_for_role(role)
    client = LlmClient(conn=conn)

    def smoke_calls(status: str = "ok") -> int:
        return conn.execute(
            "SELECT COUNT(*) AS n FROM llm_calls WHERE purpose = 'smoke' "
            "AND model = ? AND status = ?",
            (model, status),
        ).fetchone()["n"]

    before = smoke_calls()
    paid_before = read_spend(conn).paid_usd

    parsed, record = client.complete(
        role=role,
        messages=SMOKE_MESSAGES,
        schema=DIAGNOSER_JSON_SCHEMA,
        seed=0,
        purpose="smoke",
        run_id="smoke-1",
    )

    assert record.status == "ok", f"{provider} call failed: {record.error}"
    assert record.model == model
    assert record.input_tokens > 0

    diagnosis = Diagnosis.model_validate(parsed)
    assert diagnosis.is_valid_for(3), f"step {diagnosis.step} outside 1..3"

    # cost sanity: a prompt this small must be far below a cent
    assert record.list_price_usd < 0.01, f"unexpectedly expensive: ${record.list_price_usd}"

    # Exactly one new *successful* smoke call for this model. Failed attempts may also be logged:
    # 06 §7.3 requires every attempt to be recorded and a transient 503 or 429 is retried, so
    # counting all rows would make this fail on a flaky network rather than on a real defect.
    # Counts are relative, because this is the real ledger and may already hold earlier calls.
    assert smoke_calls() == before + 1, "expected exactly one new successful smoke call"

    paid_after = read_spend(conn).paid_usd
    assert paid_after - paid_before == pytest.approx(record.billed_usd, abs=1e-9), (
        "only the successful call may add cost; failed attempts are logged at zero"
    )

    # a repeat is served from the cache, free
    _, again = client.complete(
        role=role,
        messages=SMOKE_MESSAGES,
        schema=DIAGNOSER_JSON_SCHEMA,
        seed=0,
        purpose="smoke",
        run_id="smoke-1",
    )
    assert again.cached is True
    assert again.billed_usd == 0.0

    retries = conn.execute(
        "SELECT status, COUNT(*) AS n FROM llm_calls WHERE purpose = 'smoke' AND model = ? "
        "AND status != 'ok' GROUP BY status",
        (model,),
    ).fetchall()
    print(
        f"\n{provider} / {model}: step={diagnosis.step} agent={diagnosis.agent!r} "
        f"type={diagnosis.failure_type} confidence={diagnosis.confidence} "
        f"| in={record.input_tokens} out={record.output_tokens} "
        f"thinking={record.thinking_tokens} | list ${record.list_price_usd:.6f} "
        f"billed ${record.billed_usd:.6f} | {record.latency_ms} ms "
        f"| attempts={record.attempts}"
        + (f" | retried past: {{{', '.join(f'{r['status']}: {r['n']}' for r in retries)}}}"
           if retries else "")
    )


def test_groq_cheap_model_smoke(conn: sqlite3.Connection) -> None:
    """One strict-JSON-schema call to Groq `openai/gpt-oss-20b`."""
    _smoke(conn, "cheap", "GROQ_API_KEY")


def test_gemini_strong_model_smoke(conn: sqlite3.Connection) -> None:
    """One `response_schema` call to `gemini-4-hydrogen` at thinking level `low` (DEC-013).

    This is also the empirical answer to the free-tier question: the pricing page and the
    rate-limits page disagree about whether Hydrogen is on the free tier, so whether this call
    succeeds on a fresh key, and what it reports, settles it (M1 task 8 item 3).
    """
    _smoke(conn, "strong", "GEMINI_API_KEY")
