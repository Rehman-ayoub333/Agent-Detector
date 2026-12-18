"""Run the cheap arm (A1) one day's free Groq quota at a time — DEC-070.

    uv run python -m agentdoctor.run_a1_daily

Rehman's decision of 14 Dec 2026: stay on the Groq **free tier** and keep DEC-033's three seeds,
by running a little every day instead of paying for throughput. The free tier allows 200,000
tokens per day (`configs/models.yaml: daily_limits`), which is about 45 calls, so one seed over
`routerfit` + `testB` + `testA` takes ~9.5 days and three take ~28.

What this command does, in this order:

1. walks the work items **seed by seed, set by set** — seed 0 routerfit, seed 0 testB, seed 0
   testA, then seed 1 in the same order, then seed 2 (DEC-033's three seeds are 0, 1 and 2);
2. **skips what is already in the ledger** — a call already in the cache is never re-sent, and a
   set whose predictions are all stored for that seed is skipped outright;
3. **stops cleanly when the day's quota is used up**, by refusing to start a call it cannot pay
   for, rather than by discovering a 429 the hard way;
4. prints done/remaining per seed and set, and the date the whole thing is expected to finish.

Two details worth knowing before trusting the arithmetic:

* The budget is spent against the **ledger**, which only records tokens for calls that returned.
  A call that failed at the provider still consumed Groq's quota but is logged with zero tokens,
  so the ledger under-counts. `daily_limits.groq_reserve_tokens` is held back from every day to
  absorb that; it is a margin, not a measurement, and DEC-074 raised it from 8,000 to 16,000 after
  a day on which Groq counted 14,692 tokens more than the ledger did.
* The day boundary is UTC midnight. Nothing Groq returns says when its daily counters actually
  reset (see `configs/models.yaml`), so if the real boundary is later, the first calls of the new
  day get a 429 and `DailyQuotaExhausted` stops the session on it.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from agentdoctor.baselines.run_baselines import load_runs_for_set
from agentdoctor.daily_lock import daily_lock
from agentdoctor.data import db
from agentdoctor.diagnose.arms import ARMS, ArmResult, run_arm
from agentdoctor.diagnose.diagnoser import (
    PromptTemplate,
    capped_messages,
    load_fewshot,
    load_prompt,
)
from agentdoctor.llm import cache as cache_mod
from agentdoctor.llm.client import LlmClient
from agentdoctor.llm.pricing import daily_limits, model_for_role
from agentdoctor.logging_setup import get_logger
from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA, Run

log = get_logger("run_a1_daily")

ARM = "A1"
PROVIDER = "groq"

#: (set name, the budget purpose its spend is charged to). The order is Rehman's: the router-fit
#: set first, because M3 cannot start without it, then the two test sets.
DEFAULT_SETS: tuple[tuple[str, str], ...] = (
    ("routerfit", "routerfit_arms"),
    ("testB", "test_arms"),
    ("testA", "test_arms"),
)

#: Work that runs **before** the A1 plan (DEC-079, Rehman, 18 Dec 2026 — Order B of Q-T).
#:
#: A4 finished on the calibration set on 18 Dec, which left **A3 as the single remaining input**
#: for fitting the escalation policy the frozen design actually routes between. A3 is 100 calls,
#: about three free-tier days; behind the rest of A1 it would not start until mid-January, and in
#: front of it a real fit becomes possible around 21 December. Q-Q's one-seed decision stands, so
#: this is seed 0 only; seeds 1 and 2 of A3 remain M4's stability check.
#:
#: The cost is three days of A1's own schedule: its three seeds move from about 12 January to
#: about 15 January, still inside M2's 17 January deadline but with two days of slack rather than
#: five. Nothing about the research changes — same seeds, same frozen prompt, same arms, same
#: total number of calls — only which of them happen first.
PRIORITY_ITEMS: tuple[tuple[str, int, str, str], ...] = (
    ("A3", 0, "routerfit", "routerfit_arms"),
)

#: DEC-033's three seeds for the cheap arm. Seed 0 is the one already part-run.
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)

#: Groq's metered prompt size is our local `o200k` estimate plus exactly this, measured over 28
#: calls with zero variance (DEC-065).
TEMPLATE_OVERHEAD_TOKENS = 276

#: Output tokens to budget per call when the ledger has too few calls to average. Measured on the
#: router-fit run: 535 per call (docs/PROGRESS.md §3).
FALLBACK_OUTPUT_TOKENS = 535

#: Minimum number of past calls before their mean output length is trusted over the fallback.
MIN_CALLS_FOR_MEAN = 20

#: Held back from every day's quota. Covers the tokens a failed call burns at Groq but does not
#: report to the ledger, and keeps the last call of the day well clear of the limit. The
#: authoritative value lives in `configs/models.yaml: daily_limits.groq_reserve_tokens`
#: (DEC-074 raised it from 8,000 to 16,000); this constant is only the fallback for a config
#: that does not name it, and is kept equal to it on purpose.
RESERVE_TOKENS = 16_000


class DailyQuotaExhausted(RuntimeError):
    """Groq says the day's tokens are gone, or the budget says the next call cannot be paid for."""


@dataclass(frozen=True)
class Item:
    """One unit of work: one arm on one evaluation set at one seed."""

    seed: int
    dataset: str
    purpose: str
    arm: str = ARM

    @property
    def view(self) -> str:
        """`full` or `filtered`, from the arm's own definition rather than a second list.

        A3 and A4 send the DEC-011 filtered view, so an item's prompt — and therefore its cache
        key — depends on the arm. Deriving it from `ARMS` keeps one source of truth.
        """
        return ARMS[self.arm][1]

    @property
    def exp_id(self) -> str:
        return f"{self.arm}:{self.dataset}:seed{self.seed}"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.arm} seed {self.seed} {self.dataset}"


@dataclass
class ItemStatus:
    """How far one item has got, read from the cache and the predictions table."""

    item: Item
    n_runs: int
    n_stored: int
    cached: list[bool] = field(default_factory=list)
    costs: list[int] = field(default_factory=list)

    @property
    def n_cached(self) -> int:
        return sum(self.cached)

    @property
    def remaining(self) -> int:
        """Calls still to make."""
        return self.n_runs - self.n_cached

    @property
    def done(self) -> bool:
        """Every call answered *and* every prediction stored."""
        return self.n_runs > 0 and self.remaining == 0 and self.n_stored >= self.n_runs

    @property
    def remaining_tokens(self) -> int:
        return sum(cost for cost, done in zip(self.costs, self.cached, strict=True) if not done)


@dataclass
class DailyBudget:
    """What is left of today's tokens."""

    limit: int
    used: int = 0
    reserve: int = RESERVE_TOKENS

    @property
    def usable(self) -> int:
        return max(0, self.limit - self.reserve)

    @property
    def remaining(self) -> int:
        return max(0, self.usable - self.used)

    def spend(self, tokens: int) -> None:
        self.used += max(0, int(tokens))


@dataclass
class DailyReport:
    """What one day's session did. Printed by `describe()`, asserted on by the tests."""

    day: date
    budget: DailyBudget
    statuses: list[ItemStatus] = field(default_factory=list)
    ran: list[tuple[Item, int]] = field(default_factory=list)
    stop_reason: str = ""
    finish_date: date | None = None

    @property
    def calls_made(self) -> int:
        return sum(n for _, n in self.ran)

    @property
    def remaining_tokens(self) -> int:
        return sum(status.remaining_tokens for status in self.statuses)

    def describe(self) -> str:
        lines = [
            # Plain ASCII on purpose: the Windows console this is read on is cp1252, and an em
            # dash comes out as a replacement character.
            f"=== cheap-arm daily run (DEC-070, DEC-079) - {self.day.isoformat()} UTC ===",
            f"free-tier quota : {self.budget.limit:,} tokens/day "
            f"(reserve {self.budget.reserve:,}, usable {self.budget.usable:,})",
            f"used today      : {self.budget.used:,}  ->  {self.budget.remaining:,} left",
            f"calls this run  : {self.calls_made}",
            "",
            # The arm is a column because DEC-079 put A3 on the calibration set in front of A1's
            # own work: without it two `routerfit` rows at seed 0 are indistinguishable.
            "| arm | seed | set       | answered | stored | remaining | state |",
            "|---|---|---|---:|---:|---:|---|",
        ]
        for status in self.statuses:
            state = "done" if status.done else ("part" if status.n_cached else "todo")
            lines.append(
                f"| {status.item.arm} | {status.item.seed} | {status.item.dataset:<9} | "
                f"{status.n_cached}/{status.n_runs} | {status.n_stored} | "
                f"{status.remaining} | {state} |"
            )
        lines.append("")
        if self.stop_reason:
            lines.append(f"stopped: {self.stop_reason}")
        if self.remaining_tokens:
            days = self.days_left()
            lines.append(
                f"remaining: {self.remaining_tokens:,} tokens = about {days} more day(s) at "
                f"{self.budget.usable:,} usable tokens/day"
            )
            lines.append(f"estimated finish: {self.finish_date}")
        else:
            lines.append("estimated finish: complete - every seed and set is answered")
        return "\n".join(lines)

    def days_left(self) -> int:
        if self.remaining_tokens <= 0 or self.budget.usable <= 0:
            return 0
        return math.ceil(self.remaining_tokens / self.budget.usable)


# --------------------------------------------------------------------------- reading the ledger


def tokens_used_today(conn: sqlite3.Connection, *, day: date, provider: str = PROVIDER) -> int:
    """Tokens the ledger says `provider` has metered today (UTC).

    Input + output, because that is what Groq's tokens-per-day counter adds up. Cache hits are not
    written to `llm_calls`, so they correctly contribute nothing.
    """
    prefix = day.isoformat()
    row = conn.execute(
        "SELECT COALESCE(SUM(COALESCE(input_tokens,0) + COALESCE(output_tokens,0)), 0) "
        "FROM llm_calls WHERE provider = ? AND created_at LIKE ?",
        (provider, f"{prefix}%"),
    ).fetchone()
    return int(row[0] or 0)


def mean_output_tokens(conn: sqlite3.Connection, model: str) -> int:
    """The model's own mean output length from the ledger, or the measured fallback."""
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(AVG(output_tokens), 0) FROM llm_calls "
        "WHERE model = ? AND status = 'ok' AND output_tokens > 0",
        (model,),
    ).fetchone()
    count, mean = int(row[0] or 0), float(row[1] or 0.0)
    if count < MIN_CALLS_FOR_MEAN or mean <= 0:
        return FALLBACK_OUTPUT_TOKENS
    return int(math.ceil(mean))


def stored_predictions(
    conn: sqlite3.Connection,
    *,
    dataset: str,
    seed: int,
    prompt_hash: str,
    arm: str = ARM,
) -> int:
    """How many of this item's predictions are already in the ledger.

    `arm` is a parameter rather than the module constant because the runner now drives A3 as well
    as A1 (DEC-079), and A1's rows must never be read as A3's progress.
    """
    row = conn.execute(
        "SELECT COUNT(DISTINCT run_id) FROM predictions "
        "WHERE system = ? AND COALESCE(seed, 0) = ? AND config_hash = ?",
        (arm, seed, f"{dataset}:{prompt_hash}"),
    ).fetchone()
    return int(row[0] or 0)


# --------------------------------------------------------------------------- planning


def item_status(
    conn: sqlite3.Connection,
    item: Item,
    *,
    prompt: PromptTemplate,
    fewshot: list[dict[str, str]],
    splits_dir: Path | None = None,
    runs: list[Run] | None = None,
    messages_cache: dict[str, list[list[dict[str, str]]]] | None = None,
    output_tokens: int = FALLBACK_OUTPUT_TOKENS,
) -> ItemStatus:
    """Read one item's progress without calling anything.

    The prompt a run produces does not depend on the seed, so `messages_cache` lets the three
    seeds of one set share the rendering work. Only the cache key differs.

    It *does* depend on the view, so the cache is keyed by (dataset, view): A1 and A3 over the same
    set render different prompts, and sharing one entry would have reported A3's progress against
    A1's rendering.
    """
    model, _, params = model_for_role("cheap")
    if runs is None:
        runs = load_runs_for_set(conn, item.dataset, splits_dir=splits_dir)

    cache_key = f"{item.dataset}:{item.view}"
    rendered: list[list[dict[str, str]]] | None = (
        None if messages_cache is None else messages_cache.get(cache_key)
    )
    if rendered is None:
        rendered = [
            capped_messages(conn, run, prompt=prompt, fewshot=fewshot, view=item.view)[0]
            for run in runs
        ]
        if messages_cache is not None:
            messages_cache[cache_key] = rendered

    cached: list[bool] = []
    costs: list[int] = []
    for messages in rendered:
        key = cache_mod.cache_key(
            model=model,
            messages=messages,
            schema=DIAGNOSER_JSON_SCHEMA,
            params=params,
            seed=item.seed,
        )
        cached.append(cache_mod.lookup(conn, key) is not None)
        # What Groq will meter: our estimate of the prompt plus the measured template overhead
        # (DEC-065), plus what the answer costs.
        costs.append(
            LlmClient.estimate_input_tokens(messages) + TEMPLATE_OVERHEAD_TOKENS + output_tokens
        )

    return ItemStatus(
        item=item,
        n_runs=len(runs),
        n_stored=stored_predictions(
            conn,
            dataset=item.dataset,
            seed=item.seed,
            prompt_hash=prompt.short_hash,
            arm=item.arm,
        ),
        cached=cached,
        costs=costs,
    )


def plan_item(status: ItemStatus, budget: DailyBudget) -> tuple[int, int, int]:
    """How much of one item today's budget can pay for.

    Returns `(limit, n_new_calls, tokens)`, where `limit` is the `run_arm` prefix length: the
    runner always runs from the start of the set, because the calls already answered come back
    from the cache for nothing and `run_arm` then stores predictions for the whole prefix it
    covered. Stopping at the first call that does not fit is what keeps the day inside the quota.
    """
    limit = 0
    tokens = 0
    n_new = 0
    for index, (done, cost) in enumerate(zip(status.cached, status.costs, strict=True), start=1):
        if done:
            limit = index
            continue
        if tokens + cost > budget.remaining:
            break
        tokens += cost
        n_new += 1
        limit = index
    return limit, n_new, tokens


def work_items(
    seeds: Sequence[int] = DEFAULT_SEEDS,
    sets: Sequence[tuple[str, str]] = DEFAULT_SETS,
    priority: Sequence[tuple[str, int, str, str]] = PRIORITY_ITEMS,
) -> list[Item]:
    """`priority` first (DEC-079), then A1 seed by seed and set by set (DEC-070, 14 Dec).

    Completed items are skipped by the caller, so putting A3 in front costs nothing on a day when
    it is already done.
    """
    items = [
        Item(arm=arm, seed=seed, dataset=dataset, purpose=purpose)
        for arm, seed, dataset, purpose in priority
    ]
    items += [
        Item(seed=seed, dataset=dataset, purpose=purpose)
        for seed in seeds
        for dataset, purpose in sets
    ]
    return items


# --------------------------------------------------------------------------- the client


class QuotaAwareClient(LlmClient):
    """An `LlmClient` that refuses to start a call the day's quota cannot pay for.

    The budget check is the real mechanism; the 429 check below it is a backstop for the case the
    ledger under-counted (a failed call still spends Groq's quota but logs zero tokens).
    """

    def __init__(self, *args: Any, budget: DailyBudget, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.budget = budget

    def _before_call(self, **kwargs: Any) -> None:
        """Refuse a call the day cannot pay for — but only a *real* one.

        This runs after the cache lookup, so an exhausted day can still replay the answers it has
        already paid for and store their predictions. That matters: `run_arm` stores nothing until
        it finishes, so without this a day that ran out mid-set would leave its own calls answered
        and cached but unrecorded until some later session happened to replay them.
        """
        if self.budget.remaining <= 0:
            raise DailyQuotaExhausted("the day's token budget is spent")

    def complete(self, **kwargs: Any) -> tuple[Any, Any]:
        parsed, record = super().complete(**kwargs)
        if not record.cached:
            self.budget.spend(record.input_tokens + record.output_tokens)
        if is_daily_quota_error(getattr(record, "error", None)):
            raise DailyQuotaExhausted(str(record.error))
        return parsed, record

    def _log_failure(self, status: str, exc: Exception, *args: Any, **kwargs: Any) -> Any:
        """Log the failed attempt as usual, then stop the session if it was the daily limit.

        The retry loop treats every 429 as transient and sleeps on it: up to 8 attempts at up to
        120 s each. That is right for a per-minute limit and useless for a per-day one, which will
        not clear for hours. Raising here — the first thing the loop does with a 429, before the
        sleep — ends the day in seconds instead of a quarter of an hour of backoff.
        """
        record = super()._log_failure(status, exc, *args, **kwargs)
        if status == "error_429" and is_daily_quota_error(str(exc)):
            raise DailyQuotaExhausted(str(exc))
        return record


def is_daily_quota_error(text: str | None) -> bool:
    """Does this provider error say the **daily** token allowance is gone?

    Groq's wording, measured on 13 Dec 2026: "Rate limit reached ... on tokens per day (TPD):
    Limit 200000, Used 196613, Requested 7595." A per-minute limit says "tokens per minute" and is
    a different thing entirely — it clears inside a minute and the pacer already handles it.
    """
    if not text:
        return False
    lowered = text.lower()
    return "tokens per day" in lowered or "(tpd)" in lowered


# --------------------------------------------------------------------------- the run


def run_daily(
    conn: sqlite3.Connection,
    *,
    lock_path: Path | None = None,
    **kwargs: Any,
) -> DailyReport:
    """Run a day's slice, holding the single-runner lock for as long as it spends.

    A thin wrapper so the locking is visible in one place rather than threaded through the body.
    `status_only` is deliberately **not** locked: it makes no call and spends nothing, so it has to
    stay usable while a real run is going — checking on a run is the most likely reason to ask.

    Two runners sharing one Groq quota is not hypothetical. It happened on 18 Dec 2026 and cost an
    hour of establishing that the runner's token accounting was fine and the measurement was not.
    """
    if kwargs.get("status_only"):
        return _run_daily(conn, **kwargs)

    # The lock reads the same injected clock as the rest of the runner. Using the wall clock here
    # instead would make a test's lock look hours old and be taken over as stale, which is exactly
    # the behaviour the lock exists to prevent.
    clock = kwargs.get("now")
    moment = clock().astimezone(UTC) if callable(clock) else datetime.now(UTC)
    with daily_lock(lock_path, now=moment):
        return _run_daily(conn, **kwargs)


def _run_daily(
    conn: sqlite3.Connection,
    *,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    splits_dir: Path | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    sets: Sequence[tuple[str, str]] = DEFAULT_SETS,
    priority: Sequence[tuple[str, int, str, str]] = PRIORITY_ITEMS,
    client: LlmClient | None = None,
    limits: dict[str, Any] | None = None,
    reserve: int | None = None,
    status_only: bool = False,
    run_log: Path | None = None,
) -> DailyReport:
    """Run as much of A1 as today's free quota allows, then stop and report.

    `now` is injected so the tests can place a session on a chosen day without touching the clock,
    and `client` so they can drive it with a fake provider.
    """
    limits = daily_limits() if limits is None else limits
    tpd = int(limits.get("groq_tpd") or 0)
    if tpd <= 0:
        raise RuntimeError(
            "configs/models.yaml defines no daily_limits.groq_tpd, so there is no quota to run "
            "inside. Measure it before running (DEC-070)."
        )

    # DEC-074: the reserve is a configured parameter, not a code constant. An explicit argument
    # still wins, which is how the tests pin a reserve of 0.
    if reserve is None:
        reserve = int(limits.get("groq_reserve_tokens") or RESERVE_TOKENS)

    today = now().astimezone(UTC).date()
    budget = DailyBudget(limit=tpd, used=tokens_used_today(conn, day=today), reserve=reserve)
    report = DailyReport(day=today, budget=budget)

    prompt = load_prompt()
    fewshot = load_fewshot()
    model, _, _ = model_for_role("cheap")
    output_tokens = mean_output_tokens(conn, model)
    messages_cache: dict[str, list[list[dict[str, str]]]] = {}

    if client is None and not status_only:
        client = QuotaAwareClient(conn=conn, budget=budget)

    for item in work_items(seeds, sets, priority):
        status = item_status(
            conn,
            item,
            prompt=prompt,
            fewshot=fewshot,
            splits_dir=splits_dir,
            messages_cache=messages_cache,
            output_tokens=output_tokens,
        )
        report.statuses.append(status)

        if status.done or status_only or report.stop_reason:
            continue

        # Two reasons to run with nothing new to call: an earlier session was interrupted after
        # its calls but before it stored anything, or today's quota went while this set was
        # part-done. Either way, replaying the answered prefix is free and stores its predictions.
        limit, n_new, _ = plan_item(status, budget)
        if n_new == 0 and limit <= status.n_stored:
            if status.remaining > 0:
                report.stop_reason = (
                    f"today's {budget.limit:,}-token quota is used up "
                    f"({budget.used:,} spent); {item} still has {status.remaining} calls to make"
                )
            continue

        try:
            result = run_arm(
                conn,
                arm=item.arm,
                dataset=item.dataset,
                seeds=(item.seed,),
                splits_dir=splits_dir,
                limit=limit,
                purpose=item.purpose,
                client=client,
                # DEC-070: Rehman approved running the cheap arm to completion on the free tier.
                # The $20 guard and the per-purpose caps still apply inside `run_arm`.
                approve_over_limit=True,
                run_log=run_log,
            )
        except DailyQuotaExhausted as exc:
            report.stop_reason = f"the day's tokens are gone: {exc}"
            # `run_arm` stores nothing until it finishes, so the calls this session did pay for
            # would otherwise sit answered-but-unrecorded until some later day replayed them.
            # Re-running the answered prefix is pure cache: it calls nothing and costs nothing.
            salvaged = _store_answered_prefix(
                conn,
                item,
                prompt=prompt,
                fewshot=fewshot,
                splits_dir=splits_dir,
                messages_cache=messages_cache,
                output_tokens=output_tokens,
                client=client,
                run_log=run_log,
            )
            if salvaged is not None:
                report.statuses[-1] = salvaged
            continue

        report.ran.append((item, result.n_calls - result.n_cached))
        if n_new < status.remaining:
            report.stop_reason = (
                f"today's quota covered {n_new} of {item}'s {status.remaining} remaining calls "
                f"({budget.used:,} of {budget.usable:,} usable tokens spent)"
            )
        if client is not None and not isinstance(client, QuotaAwareClient):
            # A plain client does not update the budget as it goes, so settle up afterwards.
            budget.spend(sum(result.input_tokens) + sum(result.output_tokens))

        # Refresh this item's status from the ledger so the printed table is what actually
        # happened, not what was planned.
        refreshed = item_status(
            conn,
            item,
            prompt=prompt,
            fewshot=fewshot,
            splits_dir=splits_dir,
            messages_cache=messages_cache,
            output_tokens=output_tokens,
        )
        report.statuses[-1] = refreshed
        if refreshed.done:
            record_experiment(conn, item, result, prompt_hash=prompt.short_hash, now=now)

    report.finish_date = today + timedelta(days=report.days_left())
    log.info(
        "daily run: %d calls, %d tokens used of %d, finish %s",
        report.calls_made,
        budget.used,
        budget.limit,
        report.finish_date,
        extra={"event": "a1_daily_done"},
    )
    return report


def _store_answered_prefix(
    conn: sqlite3.Connection,
    item: Item,
    *,
    prompt: PromptTemplate,
    fewshot: list[dict[str, str]],
    splits_dir: Path | None,
    messages_cache: dict[str, list[list[dict[str, str]]]],
    output_tokens: int,
    client: LlmClient | None,
    run_log: Path | None,
) -> ItemStatus | None:
    """Replay the longest answered prefix of an item from cache, so its predictions are stored.

    Returns the item's refreshed status, or `None` if there was nothing to salvage. Every call in
    the prefix is a cache hit by construction, so this spends no quota — `_before_call` is never
    reached. A failure here is swallowed: the day is already over, the answers are safe in the
    cache, and a crash in the salvage path would be a worse outcome than a late row.
    """
    status = item_status(
        conn,
        item,
        prompt=prompt,
        fewshot=fewshot,
        splits_dir=splits_dir,
        messages_cache=messages_cache,
        output_tokens=output_tokens,
    )
    prefix = 0
    for answered in status.cached:
        if not answered:
            break
        prefix += 1
    if prefix <= status.n_stored:
        return status

    try:
        run_arm(
            conn,
            arm=item.arm,
            dataset=item.dataset,
            seeds=(item.seed,),
            splits_dir=splits_dir,
            limit=prefix,
            purpose=item.purpose,
            client=client,
            approve_over_limit=True,
            run_log=run_log,
        )
    except Exception as exc:  # pragma: no cover - defensive; the day is over either way
        log.warning(
            "could not store the answered prefix of %s: %s",
            item,
            exc,
            extra={"event": "salvage_failed"},
        )
        return status

    log.info(
        "stored %d answered predictions for %s from cache",
        prefix,
        item,
        extra={"event": "salvaged"},
    )
    return item_status(
        conn,
        item,
        prompt=prompt,
        fewshot=fewshot,
        splits_dir=splits_dir,
        messages_cache=messages_cache,
        output_tokens=output_tokens,
    )


def record_experiment(
    conn: sqlite3.Connection,
    item: Item,
    result: ArmResult,
    *,
    prompt_hash: str,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> None:
    """One `experiments` row per **finished** item, written the moment it finishes.

    DEC-070 is explicit that nothing is backfilled: a row here means this runner saw that seed and
    set complete. Runs that finished before the runner existed have no row, and inventing one
    would be a claim about a session nobody recorded.
    """
    stamp = now().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn.execute(
        "INSERT OR REPLACE INTO experiments (exp_id, config_yaml, started_at, finished_at, "
        "paid_usd, notes) VALUES (?,?,?,?,?,?)",
        (
            item.exp_id,
            f"role=cheap view=full prompt={prompt_hash}",
            stamp,
            stamp,
            result.paid_usd,
            json.dumps(
                {
                    "decision": "DEC-070",
                    "runner": "run_a1_daily",
                    "set": item.dataset,
                    "seed": item.seed,
                    "n_runs": result.n_runs,
                    "n_calls": result.n_calls,
                    "n_cached": result.n_cached,
                    "n_invalid_json": result.n_invalid_json,
                    "n_abstain": result.n_abstain,
                    "n_trimmed_prompts": result.n_trimmed_prompts,
                }
            ),
        ),
    )
    conn.commit()


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agentdoctor.run_a1_daily",
        description=(
            "Run the cheap arm (A1) for as long as today's free Groq quota lasts, then stop "
            "(DEC-070). Safe to run every day; finished work is skipped."
        ),
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="print progress and the estimated finish date; call nothing",
    )
    parser.add_argument("--db", type=Path, default=None, help="database path (default: configured)")
    parser.add_argument("--splits-dir", type=Path, default=None, help="override the splits dir")
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="comma-separated seeds, in order (default: DEC-033's three)",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    from agentdoctor.cli import load_env
    from agentdoctor.logging_setup import setup_logging

    setup_logging(args.log_level)
    load_env()

    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    with db.open_db(args.db) as conn:
        report = run_daily(conn, splits_dir=args.splits_dir, seeds=seeds, status_only=args.status)
    print(report.describe())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
