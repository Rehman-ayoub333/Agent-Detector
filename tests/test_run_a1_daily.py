"""DEC-070: the daily free-tier runner for the cheap arm.

Nothing here calls a provider and nothing here sleeps. The LLM is a `FakeProvider` behind a real
`LlmClient` (so the cache, the ledger and the budget arithmetic are the real ones), the clock is
injected, and `sleep` is a no-op that records what it was asked to wait for — a test that passes
only because it waited 30 minutes would be no test at all.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from agentdoctor.data import db
from agentdoctor.data.parse_wwp import parse_wwp
from agentdoctor.llm.client import LlmClient
from agentdoctor.llm.pricing import daily_limits, model_for_role
from agentdoctor.llm.providers import ProviderResponse, RateLimited
from agentdoctor.run_a1_daily import (
    ARM,
    DEFAULT_SEEDS,
    RESERVE_TOKENS,
    DailyBudget,
    DailyQuotaExhausted,
    Item,
    ItemStatus,
    QuotaAwareClient,
    is_daily_quota_error,
    item_status,
    mean_output_tokens,
    plan_item,
    run_daily,
    tokens_used_today,
    work_items,
)
from conftest import needs_scorer_artefacts

GOOD = {
    "agent": "node_0",
    "step": 1,
    "failure_type": "reasoning",
    "confidence": 0.7,
    "evidence_steps": [1],
    "explanation": "wrong inference",
    "abstain": False,
}

TPD_429 = (
    "Rate limit reached for model `openai/gpt-oss-20b` on tokens per day (TPD): "
    "Limit 200000, Used 196613, Requested 7595. Please try again in 30m17s."
)
TPM_413 = "Request too large for model on tokens per minute (TPM): Limit 8000, Requested 8809"


@dataclass
class FakeProvider:
    """Answers every call with the same valid diagnosis, unless a failure is queued."""

    name: str = "groq"
    replies: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls.append(kwargs)
        if self.replies:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return ProviderResponse(
            text=json.dumps(GOOD), input_tokens=1200, output_tokens=90, thinking_tokens=40
        )


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


@pytest.fixture
def three_runs(conn: sqlite3.Connection, wwp_jsonl: Path) -> int:
    """Three traces in the `val` split, so no split file is needed."""
    runs = list(parse_wwp(wwp_jsonl))
    db.write_runs(conn, runs)
    db.set_splits(conn, [(run.run_id, "val") for run in runs])
    return len(runs)


SETS = (("val", "pilot"),)


def clock_at(day: str) -> Any:
    moment = datetime.fromisoformat(f"{day}T09:00:00+00:00")
    return lambda: moment


def make_client(conn: sqlite3.Connection, provider: FakeProvider, slept: list[float]) -> LlmClient:
    return LlmClient(conn=conn, providers={"groq": provider}, sleep=slept.append, clock=lambda: 0.0)


def cost_of_each(conn: sqlite3.Connection, seed: int = 0) -> list[int]:
    """What the runner thinks each of the three calls will meter."""
    from agentdoctor.diagnose.diagnoser import load_fewshot, load_prompt

    status = item_status(
        conn,
        Item(seed=seed, dataset="val", purpose="pilot"),
        prompt=load_prompt(),
        fewshot=load_fewshot(),
    )
    return status.costs


# --------------------------------------------------------------------------- the order of work


def test_work_items_run_seed_by_seed_then_set_by_set() -> None:
    """Rehman's order, 14 Dec: a whole seed before the next one starts."""
    order = [(item.seed, item.dataset) for item in work_items(priority=())]

    assert order[:3] == [(0, "routerfit"), (0, "testB"), (0, "testA")]
    assert order[3:6] == [(1, "routerfit"), (1, "testB"), (1, "testA")]
    assert len(order) == 9, "DEC-033's three seeds over three sets"
    assert DEFAULT_SEEDS == (0, 1, 2)


def test_a3_on_the_calibration_set_runs_before_the_a1_plan() -> None:
    """DEC-079 (Order B of Q-T): A3 seed 0 first, because it is the last input for a real fit."""
    items = work_items()

    assert (items[0].arm, items[0].seed, items[0].dataset) == ("A3", 0, "routerfit")
    assert items[0].purpose == "routerfit_arms", "A3 is charged to the calibration-set cap"
    assert [i.arm for i in items[1:]] == ["A1"] * 9, "the A1 plan follows, unchanged"
    assert len(items) == 10


def test_a3_sends_the_filtered_view_and_a1_the_full_log() -> None:
    """The view comes from `ARMS`, so an arm cannot be run through the wrong renderer."""
    items = work_items()

    assert items[0].view == "filtered"
    assert {i.view for i in items[1:]} == {"full"}


def test_an_item_is_identified_by_its_arm_as_well_as_its_set_and_seed() -> None:
    """A1 and A3 over the same set and seed are different work, and must not share an id."""
    a1 = Item(seed=0, dataset="routerfit", purpose="routerfit_arms")
    a3 = Item(seed=0, dataset="routerfit", purpose="routerfit_arms", arm="A3")

    assert a1.exp_id == "A1:routerfit:seed0"
    assert a3.exp_id == "A3:routerfit:seed0"
    assert a1 != a3


def test_routerfit_is_charged_to_its_own_cap() -> None:
    """A set's spend has to land under the purpose `configs/models.yaml` caps it with."""
    purposes = {item.dataset: item.purpose for item in work_items()}

    assert purposes == {
        "routerfit": "routerfit_arms",
        "testB": "test_arms",
        "testA": "test_arms",
    }


# --------------------------------------------------------------------------- the quota arithmetic


def test_plan_item_stops_at_the_first_call_it_cannot_pay_for() -> None:
    status = ItemStatus(
        item=Item(0, "val", "pilot"),
        n_runs=4,
        n_stored=0,
        cached=[True, False, False, False],
        costs=[100, 100, 100, 100],
    )

    limit, n_new, tokens = plan_item(status, DailyBudget(limit=250, used=0, reserve=0))

    assert (limit, n_new, tokens) == (3, 2, 200), "the cached call is free; two more fit in 250"


def test_plan_item_covers_a_set_whose_calls_are_all_cached_but_unstored() -> None:
    """An interrupted session leaves answers with no predictions; replaying them costs nothing."""
    status = ItemStatus(
        item=Item(0, "val", "pilot"),
        n_runs=3,
        n_stored=0,
        cached=[True, True, True],
        costs=[100, 100, 100],
    )

    limit, n_new, tokens = plan_item(status, DailyBudget(limit=0, used=0, reserve=0))

    assert (limit, n_new, tokens) == (3, 0, 0)
    assert status.done is False, "stored predictions are part of done, not just answered calls"


def test_the_reserve_is_held_back_from_every_day() -> None:
    budget = DailyBudget(limit=200_000, used=0, reserve=16_000)

    assert budget.usable == 184_000
    assert budget.remaining == 184_000
    budget.spend(2_000)
    assert budget.remaining == 182_000


def test_the_reserve_is_read_from_the_config_not_hardcoded(
    conn: sqlite3.Connection,
) -> None:
    """DEC-074 made the reserve a `daily_limits` parameter, so the config must win."""
    report = run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=(),
        priority=(),
        limits={"groq_tpd": 200_000, "groq_reserve_tokens": 12_345},
        status_only=True,
    )

    assert report.budget.reserve == 12_345
    assert report.budget.usable == 187_655


def test_the_shipped_config_holds_dec_074s_sixteen_thousand() -> None:
    """The 16 Dec 429 showed Groq counting 14,692 tokens more than the ledger (DEC-074)."""
    limits = daily_limits()

    assert limits["groq_reserve_tokens"] == 16_000
    assert limits["groq_reserve_tokens"] == RESERVE_TOKENS, (
        "the code fallback must stay equal to the configured value"
    )


def test_tokens_used_today_counts_only_today_and_only_groq(conn: sqlite3.Connection) -> None:
    rows = [
        ("c1", "groq", "2026-12-14T01:00:00Z", 1000, 100),
        ("c2", "groq", "2026-12-14T23:59:59Z", 2000, 200),
        ("c3", "groq", "2026-12-13T23:00:00Z", 9000, 900),  # yesterday
        ("c4", "anthropic", "2026-12-14T10:00:00Z", 5000, 500),  # another provider's quota
    ]
    conn.executemany(
        "INSERT INTO llm_calls (call_id, cache_key, provider, created_at, input_tokens, "
        "output_tokens) VALUES (?,?,?,?,?,?)",
        [(call_id, call_id, provider, at, i, o) for call_id, provider, at, i, o in rows],
    )
    conn.commit()

    used = tokens_used_today(conn, day=datetime(2026, 12, 14, tzinfo=UTC).date())

    assert used == 1000 + 100 + 2000 + 200


def test_mean_output_tokens_falls_back_until_there_are_enough_calls(
    conn: sqlite3.Connection,
) -> None:
    model, _, _ = model_for_role("cheap")
    conn.executemany(
        "INSERT INTO llm_calls (call_id, cache_key, model, status, input_tokens, output_tokens) "
        "VALUES (?,?,?,?,?,?)",
        [(f"c{i}", f"c{i}", model, "ok", 1000, 900) for i in range(5)],
    )
    conn.commit()

    assert mean_output_tokens(conn, model) == 535, "5 calls is not a sample"

    conn.executemany(
        "INSERT INTO llm_calls (call_id, cache_key, model, status, input_tokens, output_tokens) "
        "VALUES (?,?,?,?,?,?)",
        [(f"d{i}", f"d{i}", model, "ok", 1000, 900) for i in range(20)],
    )
    conn.commit()

    assert mean_output_tokens(conn, model) == 900, "with a sample, the ledger wins"


# --------------------------------------------------------------------------- stopping and resuming


@needs_scorer_artefacts
def test_a_day_stops_when_the_quota_runs_out_and_the_next_day_resumes(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """The whole point of DEC-070: part of the work per day, no work repeated, nothing lost."""
    costs = cost_of_each(conn)
    two_calls = costs[0] + costs[1]
    provider = FakeProvider()
    slept: list[float] = []
    log_path = tmp_path / "arm_runs.md"

    day1 = run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        client=make_client(conn, provider, slept),
        limits={"groq_tpd": two_calls},
        reserve=0,
        run_log=log_path,
    )

    assert len(provider.calls) == 2, "the third call does not fit the day"
    assert day1.statuses[0].n_cached == 2
    assert "quota covered" in day1.stop_reason
    assert day1.finish_date == datetime(2026, 12, 2, tzinfo=UTC).date()

    day2 = run_daily(
        conn,
        now=clock_at("2026-12-02"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        client=make_client(conn, provider, slept),
        limits={"groq_tpd": two_calls},
        reserve=0,
        run_log=log_path,
    )

    assert len(provider.calls) == 3, "only the one call that was missing is re-sent"
    assert day2.statuses[0].done is True
    assert day2.stop_reason == ""
    assert day2.finish_date == datetime(2026, 12, 2, tzinfo=UTC).date()
    assert slept == [], "no test may wait on a real clock"

    stored = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE system = ? AND COALESCE(seed,0) = 0", (ARM,)
    ).fetchone()[0]
    assert stored == three_runs


@needs_scorer_artefacts
def test_a_finished_day_calls_nothing_at_all(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    provider = FakeProvider()
    slept: list[float] = []
    kwargs = dict(
        seeds=(0,),
        sets=SETS,
        priority=(),
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        run_log=tmp_path / "arm_runs.md",
    )

    run_daily(conn, now=clock_at("2026-12-01"), client=make_client(conn, provider, slept), **kwargs)
    first = len(provider.calls)
    report = run_daily(
        conn, now=clock_at("2026-12-02"), client=make_client(conn, provider, slept), **kwargs
    )

    assert first == three_runs
    assert len(provider.calls) == three_runs, "a finished item is skipped, not re-run from cache"
    assert report.ran == []
    assert report.remaining_tokens == 0
    assert "complete" in report.describe()


def test_status_only_reports_without_calling(conn: sqlite3.Connection, three_runs: int) -> None:
    report = run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0, 1),
        sets=SETS,
        priority=(),
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        status_only=True,
    )

    assert report.ran == []
    assert [status.n_runs for status in report.statuses] == [three_runs, three_runs]
    assert report.remaining_tokens > 0
    # `--status` spends nothing, so the work still needs a day of quota: tomorrow, not today.
    assert report.finish_date == datetime(2026, 12, 2, tzinfo=UTC).date()


# --------------------------------------------------------------------------- the 429 backstop


def test_is_daily_quota_error_tells_the_day_apart_from_the_minute() -> None:
    assert is_daily_quota_error(TPD_429) is True
    assert is_daily_quota_error(TPM_413) is False, "a per-minute limit clears inside a minute"
    assert is_daily_quota_error(None) is False


@needs_scorer_artefacts
def test_a_daily_429_stops_the_session_instead_of_sleeping_through_the_retries(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """The retry loop would sleep up to 8 times on a 429. A per-day limit will not clear."""
    provider = FakeProvider(replies=[RateLimited(TPD_429, retry_after=1817.0)])
    slept: list[float] = []
    budget = DailyBudget(limit=10_000_000, used=0, reserve=0)
    client = QuotaAwareClient(
        conn=conn,
        providers={"groq": provider},
        sleep=slept.append,
        clock=lambda: 0.0,
        budget=budget,
    )

    report = run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        client=client,
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        run_log=tmp_path / "arm_runs.md",
    )

    assert len(provider.calls) == 1, "one 429 is enough; the day is over"
    assert slept == [], "the runner must not sit out a 30-minute retry-after"
    assert "day's tokens are gone" in report.stop_reason
    assert report.statuses[0].done is False


def test_the_client_refuses_a_call_the_budget_cannot_pay_for(conn: sqlite3.Connection) -> None:
    provider = FakeProvider()
    client = QuotaAwareClient(
        conn=conn,
        providers={"groq": provider},
        sleep=lambda _s: None,
        clock=lambda: 0.0,
        budget=DailyBudget(limit=0, used=0, reserve=0),
    )

    with pytest.raises(DailyQuotaExhausted):
        client.complete(role="cheap", messages=[{"role": "user", "content": "hi"}])

    assert provider.calls == [], "nothing may be sent once the day is spent"


def test_a_spent_day_can_still_replay_what_it_already_paid_for(
    conn: sqlite3.Connection,
) -> None:
    """A cache hit costs no quota, so refusing it would strand work already paid for."""
    provider = FakeProvider()
    budget = DailyBudget(limit=1_000_000, used=0, reserve=0)
    client = QuotaAwareClient(
        conn=conn,
        providers={"groq": provider},
        sleep=lambda _s: None,
        clock=lambda: 0.0,
        budget=budget,
    )
    messages = [{"role": "user", "content": "hi"}]
    client.complete(role="cheap", messages=messages)

    budget.used = budget.limit  # the day runs out
    _parsed, record = client.complete(role="cheap", messages=messages)

    assert record.cached is True
    assert len(provider.calls) == 1, "the second call came from the cache, not the provider"


@needs_scorer_artefacts
def test_a_day_that_runs_out_mid_set_still_stores_what_it_answered(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """`run_arm` stores nothing until it finishes, so the runner salvages the answered prefix."""
    provider = FakeProvider()
    slept: list[float] = []
    budget = DailyBudget(limit=10_000_000, used=0, reserve=0)
    client = QuotaAwareClient(
        conn=conn,
        providers={"groq": provider},
        sleep=slept.append,
        clock=lambda: 0.0,
        budget=budget,
    )
    # Let exactly two calls through, then let the budget bite in the middle of the set.
    real_spend = budget.spend
    calls: list[int] = []

    def spend(tokens: int) -> None:
        calls.append(tokens)
        real_spend(tokens)
        if len(calls) == 2:
            budget.used = budget.limit

    budget.spend = spend  # type: ignore[method-assign]

    report = run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        client=client,
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        run_log=tmp_path / "arm_runs.md",
    )

    assert len(provider.calls) == 2
    assert "tokens are gone" in report.stop_reason
    stored = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE system = ? AND COALESCE(seed,0) = 0", (ARM,)
    ).fetchone()[0]
    assert stored == 2, "the two answered traces are recorded, not abandoned"
    assert report.statuses[0].n_stored == 2
    assert report.statuses[0].done is False
    assert conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 0


# --------------------------------------------------------------------------- the experiments row


@needs_scorer_artefacts
def test_a_finished_item_writes_its_own_experiments_row_and_an_unfinished_one_does_not(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """DEC-070: one row per item that finished, written when it finished. No backfill."""
    costs = cost_of_each(conn)
    provider = FakeProvider()
    slept: list[float] = []

    run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        client=make_client(conn, provider, slept),
        limits={"groq_tpd": costs[0]},
        reserve=0,
        run_log=tmp_path / "arm_runs.md",
    )
    assert conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 0

    run_daily(
        conn,
        now=clock_at("2026-12-02"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        client=make_client(conn, provider, slept),
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        run_log=tmp_path / "arm_runs.md",
    )

    rows = conn.execute("SELECT exp_id, finished_at, notes FROM experiments").fetchall()
    assert [row[0] for row in rows] == ["A1:val:seed0"]
    assert rows[0][1].startswith("2026-12-02"), "the injected clock dates the row"
    notes = json.loads(rows[0][2])
    assert notes["decision"] == "DEC-070"
    assert notes["n_runs"] == three_runs
    assert notes["seed"] == 0


@needs_scorer_artefacts
def test_a_second_seed_does_not_disturb_the_first(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """DEC-033's seeds are added one at a time over days, so storing one must not delete another."""
    provider = FakeProvider()
    slept: list[float] = []

    run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0, 1),
        sets=SETS,
        priority=(),
        client=make_client(conn, provider, slept),
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        run_log=tmp_path / "arm_runs.md",
    )

    by_seed = dict(
        conn.execute(
            "SELECT COALESCE(seed,0), COUNT(*) FROM predictions WHERE system = ? GROUP BY 1",
            (ARM,),
        ).fetchall()
    )
    assert by_seed == {0: three_runs, 1: three_runs}
    assert len(provider.calls) == 2 * three_runs, "a seed is a separate cache key"


# --------------------------------------------------------------------------- the config it reads


def test_the_measured_free_tier_limits_are_in_the_config() -> None:
    """The limits in `configs/models.yaml`, pinned to whatever was last measured.

    History, because the point of pinning them is that a provider change is visible: DEC-070 read
    1,000 RPD / 8,000 TPM on 14 Dec 2026; DEC-077 found the free tier cut to 100 RPD on 18 Dec;
    DEC-083 confirmed it unchanged on 22 Dec; **DEC-086 measured the Developer tier live on 23 Dec
    at 500,000 RPD / 250,000 TPM**. This test failing is the designed outcome of such a change, not
    a nuisance — a test that accepted any number would have hidden every one of those moves.
    """
    limits = daily_limits()

    # NOT a measured provider limit: no tier reports tokens-per-day in any header, and nothing has
    # produced a 429 on the paid tier. This is the self-imposed ceiling DEC-086 labelled as such,
    # with the per-purpose USD caps as the real guard.
    assert limits["groq_tpd"] == 8_000_000
    assert limits["groq_rpd"] == 500_000, "DEC-086: the Developer tier, measured 23 Dec 2026"
    assert limits["groq_tpm"] == 250_000, "the same limit the DEC-066 pacer enforces per minute"
    assert "assumed" in str(limits["day_boundary"]), "the reset time is an assumption, not a fact"


def test_run_daily_refuses_to_guess_a_quota_it_has_not_measured(
    conn: sqlite3.Connection,
) -> None:
    with pytest.raises(RuntimeError, match="no quota"):
        run_daily(conn, now=clock_at("2026-12-01"), limits={}, status_only=True)


def test_the_finish_date_counts_whole_days_of_quota(
    conn: sqlite3.Connection, three_runs: int
) -> None:
    costs = cost_of_each(conn)
    one_call_a_day = costs[0]

    report = run_daily(
        conn,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        limits={"groq_tpd": one_call_a_day},
        reserve=0,
        status_only=True,
    )

    assert report.days_left() == three_runs, "one call a day, three calls to make"
    assert report.finish_date == datetime(2026, 12, 1, tzinfo=UTC).date() + timedelta(
        days=three_runs
    )


# --------------------------------------------------------------------------- the runner lock


def test_run_daily_refuses_while_another_runner_holds_the_lock(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """Two runners share one Groq quota, so the second must not start (18 Dec 2026)."""
    import json
    import os

    from agentdoctor.daily_lock import DailyRunInProgress

    lock = tmp_path / "a1_daily.lock"
    lock.write_text(
        json.dumps({"pid": os.getpid(), "started_at": "2026-12-01T08:50:00+00:00"}),
        encoding="utf-8",
    )

    with pytest.raises(DailyRunInProgress):
        run_daily(
            conn,
            lock_path=lock,
            now=clock_at("2026-12-01"),
            seeds=(0,),
            sets=SETS,
            priority=(),
            limits={"groq_tpd": 10_000_000},
            reserve=0,
        )


def test_status_only_is_not_blocked_by_the_lock(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """Checking on a run is the most likely reason to ask, so it must work while one is going."""
    import json
    import os

    lock = tmp_path / "a1_daily.lock"
    lock.write_text(
        json.dumps({"pid": os.getpid(), "started_at": "2026-12-01T08:50:00+00:00"}),
        encoding="utf-8",
    )

    report = run_daily(
        conn,
        lock_path=lock,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        status_only=True,
    )

    assert report.ran == []
    assert lock.is_file(), "a status check must leave the holder's lock alone"


@needs_scorer_artefacts
def test_a_normal_run_releases_the_lock(
    conn: sqlite3.Connection, three_runs: int, tmp_path: Path
) -> None:
    """Spends through `run_arm`, which verifies the freeze, so it needs the scorer artefacts."""
    provider = FakeProvider()
    slept: list[float] = []
    lock = tmp_path / "a1_daily.lock"

    run_daily(
        conn,
        lock_path=lock,
        now=clock_at("2026-12-01"),
        seeds=(0,),
        sets=SETS,
        priority=(),
        client=make_client(conn, provider, slept),
        limits={"groq_tpd": 10_000_000},
        reserve=0,
        run_log=tmp_path / "arm_runs.md",
    )

    assert not lock.exists(), "the next day's scheduled run must not be blocked"
