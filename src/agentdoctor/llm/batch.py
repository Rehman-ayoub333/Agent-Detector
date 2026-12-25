"""The Anthropic Message Batches transport for the strong arm (DEC-064).

Why a batch at all: the strong arm needs 808 calls over routerfit + Test A + Test B, and the batch
endpoint is a flat 50% off both token sides. It is also asynchronous, which removes the per-minute
throttling that killed the Gemini arms — the queue is server-side, so there is nothing to pace.

The shape mirrors `LlmClient.complete` so the ledger cannot tell the two apart except by price:

1. look every item up in the cache first, and never pay for a repeat (06 §7.1)
2. project the **whole** batch at the batch price and check the budget **before** submitting
3. submit, then poll with the injected clock until the batch ends or the deadline passes
4. collect the results, keyed by `custom_id` — they come back in any order
5. write one `llm_calls` row per item, success or failure, with its tokens, list price and
   error text (06 §7.3)

A batch cannot do DEC-034's one repair retry in flight, and it cannot retry an item the API
errored on. Both go to `run_with_fallback`, which re-runs just those items on the standard API
through the normal `LlmClient` path (same model, same body) and so inherits the repair retry.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from agentdoctor.llm import cache as cache_mod
from agentdoctor.llm.budget import BudgetGuard
from agentdoctor.llm.client import CallRecord, LlmClient, extract_json
from agentdoctor.llm.pricing import cost_of
from agentdoctor.llm.providers import (
    ProviderError,
    anthropic_client,
    anthropic_text,
    anthropic_usage,
    build_anthropic_request,
    classify_error,
    # Reads both SDK model objects and the plain dicts a fake client returns.
    field_of,
)
from agentdoctor.logging_setup import get_logger

log = get_logger("llm.batch")

PROVIDER = "anthropic"
POLL_SECONDS = 30.0
# The API's own ceiling for a batch is 24 hours, after which unfinished items come back `expired`.
MAX_WAIT_SECONDS = 24 * 60 * 60


@dataclass
class BatchItem:
    """One request in a batch. `custom_id` is the caller's own id and may be any string."""

    custom_id: str
    messages: list[dict[str, Any]]
    run_id: str | None = None
    seed: int | None = None
    # DEC-065: set when this item's prompt was trimmed to the token cap.
    trimmed: bool = False
    n_trimmed: int = 0


@dataclass
class BatchOutcome:
    """What came back for one item."""

    custom_id: str
    status: str  # ok | invalid_json | expired | canceled | error_* | missing
    parsed: Any | None = None
    record: CallRecord | None = None
    error: str | None = None
    cached: bool = False
    transport: str = "batch"

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class BatchRun:
    """One submitted batch (or a fully cached no-op)."""

    model: str
    batch_id: str | None = None
    outcomes: list[BatchOutcome] = field(default_factory=list)
    submitted: int = 0
    served_from_cache: int = 0
    turnaround_seconds: float = 0.0
    polls: int = 0

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for outcome in self.outcomes:
            out[outcome.status] = out.get(outcome.status, 0) + 1
        return out

    @property
    def list_usd(self) -> float:
        return sum(o.record.list_price_usd for o in self.outcomes if o.record and not o.cached)

    @property
    def billed_usd(self) -> float:
        return sum(o.record.billed_usd for o in self.outcomes if o.record and not o.cached)

    def by_id(self) -> dict[str, BatchOutcome]:
        return {outcome.custom_id: outcome for outcome in self.outcomes}

    def failed(self) -> list[str]:
        """The custom ids that need the standard-API fallback (DEC-064)."""
        return [outcome.custom_id for outcome in self.outcomes if not outcome.ok]


def safe_custom_id(index: int) -> str:
    """Anthropic's `custom_id` allows `[a-zA-Z0-9_-]{1,64}`; our run ids contain dots and slashes.

    So the wire id is positional and the caller's id is recovered from a local map. Results are
    still matched by id and never by position (they come back in any order).
    """
    return f"item-{index:05d}"


@dataclass
class AnthropicBatchRunner:
    """Submit, poll and ledger one batch of `claude-sonnet-5-5` calls."""

    conn: sqlite3.Connection
    guard: BudgetGuard | None = None
    client: Any = None
    sleep: Any = time.sleep
    clock: Any = time.monotonic
    poll_seconds: float = POLL_SECONDS
    max_wait_seconds: float = MAX_WAIT_SECONDS
    use_cache: bool = True
    #: DEC-078. The arm of the batch in flight, set by `run()` and read by the two record
    #: builders. A2 and A4 are the same model on the same purpose, so the arm is the only thing
    #: that tells their rows apart.
    _current_arm: str | None = None

    def __post_init__(self) -> None:
        if self.guard is None:
            self.guard = BudgetGuard(self.conn)

    def api(self) -> Any:
        if self.client is None:
            self.client = anthropic_client()
        return self.client

    # ------------------------------------------------------------------ the batch

    def run(
        self,
        *,
        model: str,
        items: Sequence[BatchItem],
        schema: dict[str, Any] | None,
        params: dict[str, Any],
        purpose: str = "unspecified",
        free_tier: bool = False,
        arm: str | None = None,
        resume_batch_id: str | None = None,
    ) -> BatchRun:
        """Run one batch. Raises `BudgetExceeded` before submitting if it would break a cap.

        `arm` is stamped onto every row this batch writes (DEC-078). The strong arms A2 and A4 are
        the same model on the same purpose, so without it the ledger cannot say which of them a
        call belongs to — which is what mispriced the headroom table on 18 Dec 2026.

        `resume_batch_id` **polls and collects an already-submitted batch instead of submitting a
        new one**. The batch id has always been persisted to `experiments` on submission, for the
        stated reason that a process killed mid-poll would otherwise have to pay twice - but
        nothing could use it until now. It requires the same `items` in the same order, because the
        wire ids are positional.
        """
        self._current_arm = arm
        run = BatchRun(model=model)
        pending: list[tuple[str, BatchItem, str]] = []  # (wire id, item, cache key)
        by_wire: dict[str, tuple[BatchItem, str]] = {}

        for index, item in enumerate(items):
            key = cache_mod.cache_key(
                model=model,
                messages=item.messages,
                schema=schema,
                params=params,
                seed=item.seed,
            )
            if self.use_cache:
                hit = cache_mod.lookup(self.conn, key)
                if hit is not None:
                    run.outcomes.append(
                        BatchOutcome(
                            custom_id=item.custom_id,
                            status="ok",
                            parsed=hit.parsed,
                            record=self._cached_record(hit, key, model, purpose, item),
                            cached=True,
                            transport="cache",
                        )
                    )
                    run.served_from_cache += 1
                    continue
            wire = safe_custom_id(index)
            pending.append((wire, item, key))
            by_wire[wire] = (item, key)

        if not pending:
            log.info(
                "batch fully served from cache: %d items, $0.00",
                run.served_from_cache,
                extra={"event": "batch_all_cached", "purpose": purpose},
            )
            return run

        max_output = int(params.get("max_output_tokens", 1600))
        projection = self.guard.project_batch(
            model,
            n_calls=len(pending),
            input_tokens_per_call=max(
                LlmClient.estimate_input_tokens(item.messages) for _, item, _ in pending
            ),
            max_output_tokens=max_output,
            free_tier=free_tier,
            batch=True,
        )
        self.guard.check(projection, purpose=purpose)
        log.info(
            "submitting %d requests, worst case $%.4f at batch price",
            len(pending),
            projection.billed_usd,
            extra={"event": "batch_submit", "purpose": purpose, "model": model},
        )

        started = self.clock()

        if resume_batch_id:
            # RESUME an already-submitted batch instead of submitting a second one.
            #
            # `_record_submission` has always persisted the batch id "so that if this process dies
            # while polling, the id is the only way to collect those results instead of paying for
            # them twice" - but until now nothing could actually use it, so a killed poller meant
            # an orphaned batch and a second submission. That happened twice on 25 Dec 2026 when
            # the environment killed every background task at once.
            #
            # Everything after this point - poll, collect, record, store - is the normal path
            # unchanged, so a resumed batch writes exactly the rows a first-time run would. The
            # wire ids come from `safe_custom_id(index)`, so resuming REQUIRES the same items in
            # the same order; a mismatch surfaces as the existing `batch_unknown_id` warning and
            # those items simply get no result, rather than being silently mispaired.
            run.batch_id = resume_batch_id
            run.submitted = len(pending)
            log.info(
                "resuming batch %s with %d pending item(s); nothing was resubmitted",
                resume_batch_id,
                len(pending),
                extra={"event": "batch_resume", "batch_id": resume_batch_id},
            )
            status = self._poll(run)
            return self._finish(
                run,
                status=status,
                items=items,
                pending=pending,
                by_wire=by_wire,
                # `schema` is NOT optional here, whatever its default says. `_collect` validates
                # the returned JSON against it, and without it every valid answer parses as an
                # abstention - which is exactly what the first version of this branch did: five
                # Sonnet answers with real steps, evidence and `abstain: false` were stored as
                # five abstentions. The smoke test caught it before 400 runs did.
                schema=schema,
                model=model,
                purpose=purpose,
                free_tier=free_tier,
                started=started,
            )

        requests = [
            {
                "custom_id": wire,
                "params": build_anthropic_request(
                    model=model, messages=item.messages, schema=schema, params=params
                ),
            }
            for wire, item, _ in pending
        ]

        try:
            batch = self.api().messages.batches.create(requests=requests)
        except Exception as exc:
            error = classify_error(exc)
            # No tokens were billed, but 06 §7.3 wants every attempted call in the ledger.
            for _, item, key in pending:
                run.outcomes.append(
                    self._failure(
                        "error_batch_submit",
                        str(error),
                        model,
                        purpose,
                        item,
                        key,
                        free_tier=free_tier,
                    )
                )
            raise error from exc

        run.batch_id = str(field_of(batch, "id") or "")
        run.submitted = len(pending)
        if not run.batch_id:
            raise ProviderError("the batch was created but carried no id; cannot poll it")
        self._record_submission(run, purpose=purpose, model=model)

        status = self._poll(run)
        return self._finish(
            run,
            status=status,
            items=items,
            pending=pending,
            by_wire=by_wire,
            schema=schema,
            model=model,
            purpose=purpose,
            free_tier=free_tier,
            started=started,
        )

    def _finish(
        self,
        run: BatchRun,
        *,
        status: str,
        items: Sequence[BatchItem],
        pending: list[tuple[str, BatchItem, str]],
        by_wire: dict[str, tuple[BatchItem, str]],
        model: str,
        purpose: str,
        free_tier: bool,
        started: float,
        schema: dict[str, Any] | None,
    ) -> BatchRun:
        """Collect a polled batch's results. Shared by the submit path and the resume path.

        Extracted so that resuming an orphaned batch writes **exactly** the rows a first-time run
        would - the alternative was a second copy of the collection logic, which is how two code
        paths that are meant to be identical stop being identical.
        """
        if status != "ended":
            for _, item, key in pending:
                run.outcomes.append(
                    self._failure(
                        "error_batch_timeout",
                        f"batch {run.batch_id} still {status!r} after "
                        f"{self.max_wait_seconds:.0f}s",
                        model,
                        purpose,
                        item,
                        key,
                        free_tier=free_tier,
                    )
                )
            run.turnaround_seconds = self.clock() - started
            self._reorder(run, items)
            return run

        seen: set[str] = set()
        for result in self.api().messages.batches.results(run.batch_id):
            wire = str(field_of(result, "custom_id") or "")
            found = by_wire.get(wire)
            if found is None:
                log.warning(
                    "batch returned an unknown custom_id %r",
                    wire,
                    extra={"event": "batch_unknown_id", "batch_id": run.batch_id},
                )
                continue
            seen.add(wire)
            item, key = found
            run.outcomes.append(
                self._collect(result, model, purpose, item, key, schema, free_tier=free_tier)
            )

        for wire, (item, key) in by_wire.items():
            if wire not in seen:
                run.outcomes.append(
                    self._failure(
                        "missing",
                        f"batch {run.batch_id} returned no result for {wire}",
                        model,
                        purpose,
                        item,
                        key,
                        free_tier=free_tier,
                    )
                )

        run.turnaround_seconds = self.clock() - started
        self._reorder(run, items)
        self._complete_submission(run, purpose=purpose, model=model)
        log.info(
            "batch %s ended in %.1fs: %s",
            run.batch_id,
            run.turnaround_seconds,
            run.counts,
            extra={"event": "batch_done", "batch_id": run.batch_id, "purpose": purpose},
        )
        return run

    @staticmethod
    def _reorder(run: BatchRun, items: Sequence[BatchItem]) -> None:
        """Put the outcomes back in the caller's item order.

        Cache hits are collected first and batch results arrive in any order, so without this a
        report row could be lined up against the wrong trace.
        """
        order = {item.custom_id: index for index, item in enumerate(items)}
        run.outcomes.sort(key=lambda outcome: order.get(outcome.custom_id, len(order)))

    def _record_submission(self, run: BatchRun, *, purpose: str, model: str) -> None:
        """Persist the batch id the moment it exists, before any polling.

        A submitted batch is already being paid for. If this process dies while polling, the id is
        the only way to collect those results instead of paying for them twice, so it goes into
        `experiments` immediately rather than at the end of a successful run.
        """
        self._write_experiment(
            run,
            purpose=purpose,
            model=model,
            status="submitted",
            finished_at=None,
            paid_usd=0.0,
        )

    def _complete_submission(self, run: BatchRun, *, purpose: str, model: str) -> None:
        """Mark the recorded batch collected, with its turnaround."""
        self._write_experiment(
            run,
            purpose=purpose,
            model=model,
            status="collected",
            finished_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            paid_usd=run.billed_usd,
        )

    def _write_experiment(
        self,
        run: BatchRun,
        *,
        purpose: str,
        model: str,
        status: str,
        finished_at: str | None,
        paid_usd: float,
    ) -> None:
        notes = {
            "batch_ids": [run.batch_id],
            "status": status,
            "n_submitted": run.submitted,
            "purpose": purpose,
            "model": model,
        }
        if status == "collected":
            notes["turnaround_seconds"] = run.turnaround_seconds
            notes["counts"] = run.counts
        try:
            self.conn.execute(
                "INSERT OR REPLACE INTO experiments (exp_id, config_yaml, started_at, "
                "finished_at, paid_usd, notes) VALUES (?,?,?,?,?,?)",
                (
                    f"batch:{run.batch_id}",
                    f"model={model} purpose={purpose}",
                    datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    finished_at,
                    paid_usd,
                    json.dumps(notes),
                ),
            )
            self.conn.commit()
        except Exception as exc:  # never let bookkeeping stop a paid run
            log.warning(
                "could not record batch %s (%s): %s",
                run.batch_id,
                status,
                exc,
                extra={"event": "batch_record_failed", "batch_id": run.batch_id},
            )

    def _poll(self, run: BatchRun) -> str:
        """Poll until the batch ends or the deadline passes. Returns the last status seen."""
        deadline = self.clock() + self.max_wait_seconds
        status = "unknown"
        while True:
            try:
                current = self.api().messages.batches.retrieve(run.batch_id)
            except Exception as exc:  # a poll failure is not a batch failure; retry it
                log.warning(
                    "poll failed (%s); retrying in %.0fs",
                    exc,
                    self.poll_seconds,
                    extra={"event": "batch_poll_error", "batch_id": run.batch_id},
                )
            else:
                status = str(field_of(current, "processing_status") or "unknown")
                run.polls += 1
                if status == "ended":
                    return status
            if self.clock() >= deadline:
                return status
            self.sleep(self.poll_seconds)

    # ------------------------------------------------------------------ records

    def _collect(
        self,
        result: Any,
        model: str,
        purpose: str,
        item: BatchItem,
        key: str,
        schema: dict[str, Any] | None,
        *,
        free_tier: bool,
    ) -> BatchOutcome:
        """Turn one batch result into a ledger row (and a parsed Diagnosis when it is valid)."""
        inner = field_of(result, "result")
        kind = str(field_of(inner, "type") or "")

        if kind != "succeeded":
            # `errored`, `canceled` and `expired` are not billed, so they cost $0 — but they are
            # logged with the provider's own error text, which is what diagnosed both of the M1
            # failures after the fact.
            reported = field_of(inner, "error")
            error = field_of(reported, "message") or field_of(reported, "type")
            status = {"expired": "expired", "canceled": "canceled"}.get(kind, "error_batch_item")
            return self._failure(
                status,
                str(error or kind or "unknown batch result"),
                model,
                purpose,
                item,
                key,
                free_tier=free_tier,
            )

        message = field_of(inner, "message")
        input_tokens, output_tokens = anthropic_usage(field_of(message, "usage"))
        cost = cost_of(
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            free_tier=free_tier,
            batch=True,  # DEC-014 + DEC-064: a batch item is reported at the batch list price
        )
        text = anthropic_text(field_of(message, "content"))
        stop_reason = field_of(message, "stop_reason")

        if stop_reason == "refusal":
            record = self._record(
                "refusal",
                model,
                purpose,
                item,
                key,
                input_tokens,
                output_tokens,
                cost,
                error="stop_reason=refusal (safety classifier declined)",
            )
            self._store(record)
            return BatchOutcome(
                custom_id=item.custom_id,
                status="refusal",
                record=record,
                error="stop_reason=refusal",
            )

        try:
            parsed = extract_json(text) if schema is not None else text
        except ValueError as exc:
            record = self._record(
                "invalid_json",
                model,
                purpose,
                item,
                key,
                input_tokens,
                output_tokens,
                cost,
                error=str(exc),
                response_json=text[:4000],
            )
            self._store(record)
            return BatchOutcome(
                custom_id=item.custom_id,
                status="invalid_json",
                record=record,
                error=str(exc),
            )

        record = self._record(
            "ok",
            model,
            purpose,
            item,
            key,
            input_tokens,
            output_tokens,
            cost,
            response_json=json.dumps(parsed, ensure_ascii=False)
            if schema is not None
            else str(parsed),
        )
        self._store(record)
        return BatchOutcome(
            custom_id=item.custom_id, status="ok", parsed=parsed, record=record
        )

    def _failure(
        self,
        status: str,
        error: str,
        model: str,
        purpose: str,
        item: BatchItem,
        key: str,
        *,
        free_tier: bool,
    ) -> BatchOutcome:
        record = self._record(
            status,
            model,
            purpose,
            item,
            key,
            0,
            0,
            cost_of(model, input_tokens=0, output_tokens=0, free_tier=True, batch=True),
            error=error,
        )
        self._store(record)
        return BatchOutcome(custom_id=item.custom_id, status=status, record=record, error=error)

    def _record(
        self,
        status: str,
        model: str,
        purpose: str,
        item: BatchItem,
        key: str,
        input_tokens: int,
        output_tokens: int,
        cost: Any,
        *,
        error: str | None = None,
        response_json: str = "",
    ) -> CallRecord:
        return CallRecord(
            arm=self._current_arm,  # DEC-078
            call_id=uuid.uuid4().hex,
            cache_key=key,
            provider=PROVIDER,
            model=model,
            purpose=purpose,
            run_id=item.run_id,
            seed=item.seed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=0,  # inside output_tokens on this provider
            list_price_usd=cost.list_usd,
            billed_usd=cost.billed_usd,
            free_tier=cost.free_tier,
            latency_ms=0,  # a batch has no per-item latency; turnaround is on the BatchRun
            status=status,
            created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            response_json=response_json,
            error=error,
            trimmed=item.trimmed,  # DEC-065
            n_trimmed=item.n_trimmed,
        )

    def _cached_record(
        self, hit: Any, key: str, model: str, purpose: str, item: BatchItem
    ) -> CallRecord:
        return CallRecord(
            arm=self._current_arm,  # DEC-078
            call_id=hit.call_id,
            cache_key=key,
            provider=PROVIDER,
            model=model,
            purpose=purpose,
            run_id=item.run_id,
            seed=item.seed,
            input_tokens=hit.input_tokens,
            output_tokens=hit.output_tokens,
            thinking_tokens=hit.thinking_tokens,
            list_price_usd=hit.list_price_usd,
            billed_usd=0.0,  # a cache hit costs nothing
            free_tier=hit.free_tier,
            latency_ms=0,
            status="ok",
            created_at=hit.created_at,
            response_json=hit.response_json,
            cached=True,
            trimmed=item.trimmed,
            n_trimmed=item.n_trimmed,
        )

    def _store(self, record: CallRecord) -> None:
        cache_mod.store(self.conn, record)


# --------------------------------------------------------------------------- fallback


def run_with_fallback(
    runner: AnthropicBatchRunner,
    *,
    model: str,
    items: Sequence[BatchItem],
    schema: dict[str, Any] | None,
    params: dict[str, Any],
    purpose: str = "unspecified",
    free_tier: bool = False,
    arm: str | None = None,
    fallback_client: LlmClient | None = None,
    fallback_model: str | None = None,
) -> BatchRun:
    """Run the batch, then re-run only the items it did not answer on the standard API (DEC-064).

    The fallback is the same `claude-sonnet-5-5` with the same request body, so it is the same
    measurement — only the transport and therefore the price differ. It goes through
    `LlmClient.complete`, which is what gives the item DEC-034's one repair retry; a batch cannot
    repair in flight.
    """
    run = runner.run(
        model=model,
        items=items,
        schema=schema,
        params=params,
        purpose=purpose,
        free_tier=free_tier,
        arm=arm,
    )

    needs_retry = set(run.failed())
    if not needs_retry:
        return run

    client = fallback_client or LlmClient(runner.conn, guard=runner.guard)
    by_id = {item.custom_id: item for item in items}
    outcomes = run.by_id()

    log.info(
        "falling back to the standard API for %d item(s)",
        len(needs_retry),
        extra={"event": "batch_fallback", "purpose": purpose, "batch_id": run.batch_id},
    )

    for custom_id in sorted(needs_retry):
        item = by_id[custom_id]
        try:
            parsed, record = client.complete(
                model=fallback_model or model,
                provider=PROVIDER,
                messages=item.messages,
                schema=schema,
                params=params,
                seed=item.seed,
                purpose=purpose,
                run_id=item.run_id,
                free_tier=free_tier,
                arm=arm,  # DEC-078: the fallback is the same arm as the batch it rescues
            )
        except ProviderError as exc:
            outcomes[custom_id].error = f"{outcomes[custom_id].error} | fallback: {exc}"
            continue
        if record.ok:
            outcomes[custom_id] = BatchOutcome(
                custom_id=custom_id,
                status="ok",
                parsed=parsed,
                record=record,
                transport="standard",
            )
        else:
            outcomes[custom_id] = BatchOutcome(
                custom_id=custom_id,
                status=record.status,
                record=record,
                error=record.error,
                transport="standard",
            )

    run.outcomes = [outcomes[item.custom_id] for item in items]
    return run
