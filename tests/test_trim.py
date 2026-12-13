"""DEC-065 tests: the prompt token cap and the trim rule. No API calls.

The cap's *value* rests on two measurements from the ledger, which `test_cap_matches_the_evidence`
pins so a later edit cannot quietly move it:

* Groq's metered prompt = our local estimate + 276 (28 successful calls, zero variance)
* Groq's "Requested" = our local estimate + 761, i.e. metered + 485

so "Requested" is *not* input + `max_output_tokens`, and the cap is `8000 - 500 = 7500` metered.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentdoctor.data import db
from agentdoctor.diagnose.diagnoser import build_messages, build_messages_capped, load_prompt
from agentdoctor.diagnose.trim import (
    CAP_ESTIMATED_TOKENS,
    CAP_METERED_TOKENS,
    GROQ_TPM,
    TEMPLATE_OVERHEAD_TOKENS,
    TPM_SAFETY_MARGIN,
    marker_text,
    plan_trim,
    top_k_steps,
)
from agentdoctor.diagnose.view import render_full_log
from agentdoctor.llm.client import LlmClient
from agentdoctor.schema import Run, Step, Task
from agentdoctor.scorer.width import relative_k

MEASURED_SUCCESS_OVERHEAD = 276  # metered prompt - local estimate, on 28 successful calls
MEASURED_REQUEST_OVERHEAD = 761  # "Requested" - local estimate, on both stored 413s


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def make_run(n_steps: int, *, chars: int = 400, run_id: str = "r1") -> Run:
    return Run(
        run_id=run_id,
        source="who_when_pro",
        task=Task(question="solve the thing"),
        agents=["alpha", "beta"],
        steps=[
            Step(
                idx=i,
                agent="alpha" if i % 2 else "beta",
                kind="message",
                content=f"step {i} " + ("lorem ipsum dolor sit amet " * (chars // 27)),
            )
            for i in range(1, n_steps + 1)
        ],
    )


# --------------------------------------------------------------------------- the cap value


def test_cap_matches_the_evidence_in_the_ledger() -> None:
    """The 'otherwise' branch of the rule: Requested is not input + max_output_tokens."""
    assert GROQ_TPM == 8000
    assert TPM_SAFETY_MARGIN == 500
    assert CAP_METERED_TOKENS == 7500
    assert TEMPLATE_OVERHEAD_TOKENS == MEASURED_SUCCESS_OVERHEAD
    assert CAP_ESTIMATED_TOKENS == 7224

    # The two 413s: local estimate 8,048 / 8,310 against Requested 8,809 / 9,071.
    for estimate, requested in ((8048, 8809), (8310, 9071)):
        assert requested - estimate == MEASURED_REQUEST_OVERHEAD
        # If Requested had included the 2,000-token output budget of the time, the implied input
        # would have been *below* the metered figure, which is impossible.
        assert requested - 2000 < estimate + MEASURED_SUCCESS_OVERHEAD


def test_a_prompt_at_the_cap_fits_the_limit_on_its_own() -> None:
    """What the cap can and cannot promise.

    It can promise that one request's **own** metered size fits the limit, which is what makes an
    oversized prompt servable at all. It cannot promise no 413: corrected on 13 December, the
    provider's `Requested` also counts tokens still inside the rolling minute, so two prompts
    that were under the cap were still refused at 8,301 and 8,111. Staying inside the *rate* is
    the pacer's job, and a TPM 413 that slips through is retried.
    """
    assert CAP_METERED_TOKENS < GROQ_TPM
    assert CAP_ESTIMATED_TOKENS + TEMPLATE_OVERHEAD_TOKENS == CAP_METERED_TOKENS

    # The refuted claim, kept as a guard so it cannot creep back in: a prompt at the cap does
    # *not* reliably request only 7,985.
    refuted = CAP_ESTIMATED_TOKENS + MEASURED_REQUEST_OVERHEAD
    assert refuted == 7985
    observed_excess = (8301 - 7458, 8111 - 7085)  # router-fit, both under the cap
    assert len(set(observed_excess)) == 2, "the excess is variable, not a fixed allowance"
    assert max(observed_excess) > MEASURED_REQUEST_OVERHEAD - TEMPLATE_OVERHEAD_TOKENS


# --------------------------------------------------------------------------- the trim rule


def test_a_prompt_under_the_cap_is_untouched() -> None:
    run = make_run(6)
    plain = build_messages(run, prompt=load_prompt())
    capped, info = build_messages_capped(run, prompt=load_prompt())

    assert capped == plain
    assert info.trimmed is False
    assert info.n_trimmed == 0
    assert "[trimmed" not in capped[1]["content"]


def test_an_oversized_prompt_is_trimmed_under_the_cap() -> None:
    run = make_run(200)
    before = LlmClient.estimate_input_tokens(build_messages(run, prompt=load_prompt()))
    assert before > CAP_ESTIMATED_TOKENS, "the fixture must actually be oversized"

    capped, info = build_messages_capped(run, prompt=load_prompt(), protected=[100, 101])

    assert info.trimmed is True
    assert info.n_trimmed > 0
    assert info.tokens_after <= CAP_ESTIMATED_TOKENS
    # Verified against the real measurement, not the planner's estimate.
    assert LlmClient.estimate_input_tokens(capped) <= CAP_ESTIMATED_TOKENS


def test_the_protected_steps_are_never_dropped() -> None:
    run = make_run(200)
    protected = [50, 51, 52]
    capped, info = build_messages_capped(run, prompt=load_prompt(), protected=protected)

    assert not set(protected) & set(info.dropped)
    body = capped[1]["content"]
    for idx in protected:
        assert f"[step {idx}]" in body


def test_the_task_and_system_prompt_survive_the_trim() -> None:
    run = make_run(200)
    capped, _ = build_messages_capped(run, prompt=load_prompt(), protected=[100])

    assert "solve the thing" in capped[1]["content"]  # the task
    assert capped[0]["role"] == "system" and capped[0]["content"]


def test_the_farthest_steps_go_first() -> None:
    """Distance from the top-k is the drop order, so the neighbours of the top-k survive."""
    step_tokens = dict.fromkeys(range(1, 21), 100)
    dropped = plan_trim(
        step_indices=list(range(1, 21)),
        step_tokens=step_tokens,
        protected={10},
        overhead_tokens=0,
        cap_tokens=500,  # room for the protected step plus ~4 others
    )
    survivors = sorted(set(range(1, 21)) - set(dropped))
    assert 10 in survivors
    # Whatever survives beside the top-k must be adjacent to it, not at the far ends.
    assert 1 not in survivors and 20 not in survivors
    assert max(abs(idx - 10) for idx in survivors) < 10


def test_ties_drop_the_later_step_keeping_earlier_context() -> None:
    step_tokens = dict.fromkeys(range(1, 6), 100)
    dropped = plan_trim(
        step_indices=[1, 2, 3, 4, 5],
        step_tokens=step_tokens,
        protected={3},
        overhead_tokens=0,
        # Room for four steps plus one marker (408), so exactly one step has to go.
        cap_tokens=410,
    )
    # Steps 1 and 5 are both distance 2 from step 3; the later one (5) goes first.
    assert dropped == [5]


def test_without_scores_the_end_of_the_trace_is_the_anchor() -> None:
    """No `step_scores` row means no top-k, so the trace's end anchors the distance instead."""
    dropped = plan_trim(
        step_indices=list(range(1, 11)),
        step_tokens=dict.fromkeys(range(1, 11), 100),
        protected=set(),
        overhead_tokens=0,
        cap_tokens=400,
    )
    survivors = sorted(set(range(1, 11)) - set(dropped))
    assert 10 in survivors
    assert 1 in dropped


# --------------------------------------------------------------------------- the marker


def test_each_gap_is_marked_with_its_count_in_place() -> None:
    run = make_run(10, chars=40)
    text = render_full_log(run, drop={2, 3, 4, 8})

    assert marker_text(3) in text  # steps 2-4, one contiguous gap
    assert marker_text(1) in text  # step 8 alone
    # The marker sits where the steps were, so the model can see *where* context is missing.
    assert text.index("[step 1]") < text.index(marker_text(3)) < text.index("[step 5]")


def test_step_numbers_stay_original_after_a_trim() -> None:
    """A trimmed answer must stay comparable with an untrimmed one, so 1..n never shifts."""
    run = make_run(10, chars=40)
    text = render_full_log(run, drop={2, 3})
    assert "[step 10]" in text and "[step 1]" in text
    assert "[step 2]" not in text


def test_n_steps_in_the_prompt_is_the_original_count() -> None:
    run = make_run(200)
    capped, info = build_messages_capped(run, prompt=load_prompt(), protected=[100])
    assert info.trimmed
    # `Diagnosis.is_valid_for` checks 1..n against the same original n.
    assert "200" in capped[1]["content"] or "200" in capped[0]["content"]


# --------------------------------------------------------------------------- the top-k source


def test_top_k_steps_reads_the_scorer_in_rank_order(conn: sqlite3.Connection) -> None:
    db.write_runs(conn, [make_run(10, chars=20)])
    for idx, rank in ((7, 1), (3, 2), (9, 3), (1, 4)):
        conn.execute(
            "INSERT INTO step_scores (run_id, idx, scorer_version, score, rank) "
            "VALUES ('r1', ?, 'v1', ?, ?)",
            (idx, 1.0 / rank, rank),
        )
    conn.commit()

    assert top_k_steps(conn, "r1", 3) == [7, 3, 9]
    assert top_k_steps(conn, "r1", 99) == [7, 3, 9, 1]
    assert top_k_steps(conn, "missing", 3) == []


def test_the_protected_width_is_the_relative_k(conn: sqlite3.Connection) -> None:
    """DEC-067: a 129-step trace protects 13 steps, a 6-step trace still protects 2."""
    assert relative_k(129) == 13
    assert relative_k(6) == 2
    assert relative_k(32) == 4


def test_ledger_stores_the_trim_flags(conn: sqlite3.Connection) -> None:
    from agentdoctor.llm import cache as cache_mod
    from agentdoctor.llm.client import CallRecord

    record = CallRecord(
        call_id="c1",
        cache_key="k1",
        provider="groq",
        model="openai/gpt-oss-20b",
        purpose="test",
        run_id="r1",
        seed=0,
        input_tokens=100,
        output_tokens=10,
        thinking_tokens=0,
        list_price_usd=0.001,
        billed_usd=0.001,
        free_tier=False,
        latency_ms=5,
        status="ok",
        created_at="2026-12-12T00:00:00Z",
        response_json="{}",
        trimmed=True,
        n_trimmed=7,
    )
    cache_mod.store(conn, record)

    row = conn.execute("SELECT trimmed, n_trimmed FROM llm_calls WHERE call_id='c1'").fetchone()
    assert (row["trimmed"], row["n_trimmed"]) == (1, 7)


def test_the_migration_adds_the_columns_to_an_existing_ledger(tmp_path: Path) -> None:
    """An existing database must gain the columns in place: the ledger is never recreated."""
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE llm_calls (call_id TEXT PRIMARY KEY, cache_key TEXT UNIQUE, "
        "provider TEXT, model TEXT, purpose TEXT, run_id TEXT, seed INTEGER, "
        "input_tokens INTEGER, output_tokens INTEGER, thinking_tokens INTEGER, "
        "list_price_usd REAL, billed_usd REAL, free_tier INTEGER, latency_ms INTEGER, "
        "status TEXT, created_at TEXT, response_json TEXT)"
    )
    old.execute("INSERT INTO llm_calls (call_id, status) VALUES ('kept', 'ok')")
    old.commit()
    old.close()

    migrated = db.connect(path)
    columns = {row["name"] for row in migrated.execute("PRAGMA table_info(llm_calls)")}
    assert {"trimmed", "n_trimmed"} <= columns
    # The old row is still there: nothing was rebuilt.
    assert migrated.execute("SELECT COUNT(*) AS n FROM llm_calls").fetchone()["n"] == 1
    migrated.close()


def test_both_arms_get_the_same_capped_prompt(conn: sqlite3.Connection) -> None:
    """RQ2 depends on this: the cheap and strong arms must send byte-identical prompts."""
    from agentdoctor.diagnose.diagnoser import capped_messages
    from agentdoctor.diagnose.strong_batch import build_items

    run = make_run(200)
    cheap, cheap_trim = capped_messages(conn, run, prompt=load_prompt())
    items, trims = build_items([run], conn=conn, prompt=load_prompt())

    assert items[0].messages == cheap
    assert trims[run.run_id].n_trimmed == cheap_trim.n_trimmed
    assert items[0].trimmed == cheap_trim.trimmed
