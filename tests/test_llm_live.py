"""Live provider smoke tests. **Skipped by default.**

Run them by hand once the keys are in `.env`:

    uv run pytest -m live -v

Each test makes **one** tiny call with a short prompt and a small output cap, so the pair costs
well under $0.01 (docs/09 rule 6). Both go through the real client, so they also prove the ledger,
the cache and the budget guard work end to end against the live APIs.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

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
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "live.db")
    yield connection
    connection.close()


def _smoke(conn: sqlite3.Connection, role: str, key_name: str) -> None:
    from agentdoctor.cli import load_env

    load_env()  # the keys live in .env, not in the shell
    if not os.environ.get(key_name):
        pytest.skip(f"{key_name} is not set in .env")

    model, provider, params = model_for_role(role)
    client = LlmClient(conn=conn)

    parsed, record = client.complete(
        role=role,
        messages=SMOKE_MESSAGES,
        schema=DIAGNOSER_JSON_SCHEMA,
        seed=0,
        purpose="smoke",
        run_id="smoke-1",
        params={"max_output_tokens": 300},
    )

    assert record.status == "ok", f"{provider} call failed: {record.error}"
    assert record.model == model
    assert record.input_tokens > 0

    diagnosis = Diagnosis.model_validate(parsed)
    assert diagnosis.is_valid_for(3), f"step {diagnosis.step} outside 1..3"

    # cost sanity: a prompt this small must be far below a cent
    assert record.list_price_usd < 0.01, f"unexpectedly expensive: ${record.list_price_usd}"

    # the ledger has it, and a repeat is served from the cache for free
    spend = read_spend(conn)
    assert spend.n_calls == 1
    _, again = client.complete(
        role=role,
        messages=SMOKE_MESSAGES,
        schema=DIAGNOSER_JSON_SCHEMA,
        seed=0,
        purpose="smoke",
        run_id="smoke-1",
        params={"max_output_tokens": 300},
    )
    assert again.cached is True
    assert again.billed_usd == 0.0

    print(
        f"\n{provider} / {model}: step={diagnosis.step} agent={diagnosis.agent!r} "
        f"type={diagnosis.failure_type} confidence={diagnosis.confidence} "
        f"| in={record.input_tokens} out={record.output_tokens} "
        f"thinking={record.thinking_tokens} | list ${record.list_price_usd:.6f} "
        f"billed ${record.billed_usd:.6f} | {record.latency_ms} ms"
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
