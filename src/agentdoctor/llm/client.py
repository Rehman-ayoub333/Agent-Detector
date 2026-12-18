"""The single LLM entry point. Every call in the project goes through `LlmClient.complete`.

That is what makes the cost ledger trustworthy: there is one place that can spend money, and it
checks the budget first, caches the result, and writes a row to `llm_calls` whatever happens.

Failure handling follows 04 §4.1 and DEC-034:

1. invalid JSON or a schema error -> **one** repair retry with a "return only valid JSON" reminder
2. still invalid -> return `None`, status `invalid_json`; the caller counts it as an abstain
3. a `step` outside 1..n is treated as invalid (the caller passes `n_steps`)
4. HTTP 429 or 5xx -> back off honouring `retry-after`, at most 5 attempts
5. budget guard -> `BudgetExceeded` is raised **before** the call
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from agentdoctor.llm import cache as cache_mod
from agentdoctor.llm.budget import BudgetGuard
from agentdoctor.llm.pricing import cost_of, is_free_tier, model_for_role, pacing_seconds
from agentdoctor.llm.providers import (
    GROQ_REQUEST_ALLOWANCE_TOKENS,
    GROQ_TEMPLATE_OVERHEAD_TOKENS,
    Provider,
    ProviderError,
    ProviderResponse,
    RateLimited,
    provider_for,
)
from agentdoctor.logging_setup import get_logger

log = get_logger("llm.client")

MAX_ATTEMPTS = 8  # 429 / 5xx attempts (DEC-061, raised from the 5 in 04 §4.1 point 4)
MAX_JSON_REPAIRS = 1  # DEC-034
BACKOFF_BASE_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 120.0  # DEC-061, raised from 60
TPM_WINDOW_SECONDS = 60.0  # DEC-066: the window a tokens-per-minute budget is measured over
# What the provider adds to our local estimate when it meters a request (DEC-065, measured).
GROQ_METERED_OVERHEAD = GROQ_TEMPLATE_OVERHEAD_TOKENS + GROQ_REQUEST_ALLOWANCE_TOKENS

REPAIR_REMINDER = (
    "Your previous reply was not valid JSON matching the required schema. "
    "Return only valid JSON matching the schema, with no prose and no code fences."
)

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


@dataclass
class CallRecord:
    """One row of `llm_calls`, plus a little extra the caller finds useful."""

    call_id: str
    cache_key: str
    provider: str
    model: str
    purpose: str
    run_id: str | None
    seed: int | None
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    list_price_usd: float
    billed_usd: float
    free_tier: bool
    latency_ms: int
    status: str
    created_at: str
    response_json: str
    cached: bool = False
    attempts: int = 1
    error: str | None = None
    repairs: int = 0
    # DEC-065: was this call's prompt trimmed to the token cap, and by how many steps?
    trimmed: bool = False
    n_trimmed: int = 0
    # DEC-078: which diagnosis arm asked for this call. `None` when the caller did not say — a
    # baseline, a smoke test, the tier probe. The ledger never infers it: inferring an arm from
    # the model is what mispriced the headroom table once A2 and A4 shared `claude-sonnet-5-5`.
    arm: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def extract_json(text: str) -> Any:
    """Parse a model reply, tolerating a ```json fence. Raises `ValueError` if it is not JSON."""
    candidate = text.strip()
    fenced = _FENCE.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    if not candidate:
        raise ValueError("empty response")
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not valid JSON: {exc}") from exc


def backoff_seconds(attempt: int, retry_after: float | None = None) -> float:
    """Honour `retry-after` when the provider sends one, else exponential backoff."""
    if retry_after is not None and retry_after >= 0:
        return min(float(retry_after), MAX_BACKOFF_SECONDS)
    return min(BACKOFF_BASE_SECONDS * (2 ** max(0, attempt - 1)), MAX_BACKOFF_SECONDS)


@dataclass
class LlmClient:
    """One interface for both providers, with cache, ledger and budget guard attached."""

    conn: sqlite3.Connection
    guard: BudgetGuard | None = None
    providers: dict[str, Provider] = field(default_factory=dict)
    sleep: Any = time.sleep
    clock: Any = time.monotonic
    use_cache: bool = True
    pacing: dict[str, float] | None = None
    _last_call_at: dict[str, float] = field(default_factory=dict, repr=False)
    # provider -> (timestamp, tokens requested) for the last TPM_WINDOW_SECONDS (DEC-066)
    _token_window: dict[str, deque[tuple[float, int]]] = field(
        default_factory=dict, repr=False
    )
    #: DEC-078. The arm of the call currently in flight, set by `_call_with_retries` and read by
    #: `_record`, which has six call sites across the retry and repair paths. Scoped state rather
    #: than a seventh parameter on each of them; set and restored around one synchronous call, and
    #: safe because a client is never shared across concurrent calls (the daily runner holds a
    #: single-runner lock, and the batch path writes its rows separately).
    _current_arm: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.guard is None:
            self.guard = BudgetGuard(self.conn)
        if self.pacing is None:
            self.pacing = pacing_seconds()

    def provider(self, name: str) -> Provider:
        if name not in self.providers:
            self.providers[name] = provider_for(name)
        return self.providers[name]

    def pace(
        self, provider: str, requested_tokens: int = 0, metered_tokens: int | None = None
    ) -> float:
        """Wait, if needed, before calling `provider`. Returns the seconds actually slept.

        Two mechanisms, chosen by what `configs/models.yaml` defines for the provider:

        * **`<provider>_tpm`** — a **tokens-per-minute budget** (DEC-066, replacing DEC-061's
          fixed `groq: 2.0`). The call waits until `tokens requested in the last 60 s +
          this request <= tpm`, where *requested* = input tokens + `max_output_tokens`. That is
          the quantity Groq actually meters: its own 413 says "tokens per minute (TPM): Limit
          8000, Requested 8809". A fixed gap is the wrong unit — at ~3,000 tokens a prompt, 2.0 s
          permits roughly ten times the allowed rate, and the M1 run only stayed under the limit
          because the model's own ~25 s latency paced it by accident.
        * **`<provider>`** — a plain minimum gap in seconds, kept for any provider that
          rate-limits by request count rather than tokens.

        `metered_tokens` is what the provider will actually count for *this* request. The window
        is still budgeted with the conservative `requested_tokens` (a rate limiter should
        over-estimate), but "this request can never fit" is judged on the metered figure — DEC-065
        measured that Groq's own "Requested" is the prompt plus a fixed allowance and **not** the
        prompt plus `max_output_tokens`, so judging it on the conservative number cried wolf on
        prompts that then succeeded.

        `clock` and `sleep` are injected, so the tests exercise the arithmetic without waiting.
        """
        pacing = self.pacing or {}
        tpm = pacing.get(f"{provider}_tpm", 0.0)
        if tpm > 0:
            return self._pace_by_tokens(provider, requested_tokens, tpm, metered_tokens)

        interval = pacing.get(provider, 0.0)
        if interval <= 0:
            return 0.0

        now = self.clock()
        last = self._last_call_at.get(provider)
        waited = 0.0
        if last is not None:
            remaining = interval - (now - last)
            if remaining > 0:
                self.sleep(remaining)
                waited = remaining
                now = now + remaining
        self._last_call_at[provider] = now
        return waited

    def _pace_by_tokens(
        self, provider: str, requested: int, tpm: float, metered: int | None = None
    ) -> float:
        """Hold the last 60 s of requested tokens at or under `tpm` (DEC-066)."""
        requested = max(0, int(requested))
        unservable_at = requested if metered is None else max(0, int(metered))
        window = self._token_window.setdefault(provider, deque())
        now = self.clock()

        def prune(at: float) -> None:
            while window and window[0][0] <= at - TPM_WINDOW_SECONDS:
                window.popleft()

        prune(now)
        used = sum(tokens for _, tokens in window)

        waited = 0.0
        if unservable_at > tpm:
            # One request alone cannot fit the budget, so no amount of waiting makes it legal.
            # Draining the window is the most it is possible to do; the call then fails at the
            # provider and is logged. DEC-065's prompt cap is what actually prevents this.
            if window:
                delay = window[0][0] + TPM_WINDOW_SECONDS - now
                if delay > 0:
                    self.sleep(delay)
                    waited = delay
                    now += delay
                window.clear()
            log.warning(
                "one request meters %d tokens, over the %.0f TPM budget: it cannot be paced "
                "into the limit and will fail at the provider",
                unservable_at,
                tpm,
                extra={"event": "tpm_unservable", "provider": provider},
            )
        else:
            # Wait only as long as the oldest entries need to age out of the window.
            while window and used + requested > tpm:
                oldest_at, oldest_tokens = window[0]
                delay = oldest_at + TPM_WINDOW_SECONDS - now
                if delay > 0:
                    self.sleep(delay)
                    waited += delay
                    now += delay
                window.popleft()
                used -= oldest_tokens
                prune(now)
                used = sum(tokens for _, tokens in window)

        window.append((now, requested))
        self._last_call_at[provider] = now
        if waited:
            log.info(
                "paced %.1fs to stay inside %.0f tokens/min (requested %d)",
                waited,
                tpm,
                requested,
                extra={"event": "tpm_paced", "provider": provider},
            )
        return waited

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def estimate_input_tokens(messages: list[dict[str, Any]]) -> int:
        """Local estimate for the pre-call budget projection, via tiktoken when available."""
        text = "\n".join(str(message.get("content", "")) for message in messages)
        try:
            import tiktoken

            return len(tiktoken.get_encoding("o200k_base").encode_ordinary(text))
        except Exception:  # pragma: no cover - only without the BPE file
            return max(1, len(text) // 4)

    def resolve_role(self, role: str) -> tuple[str, str, dict[str, Any]]:
        """Model id, provider and params for a role. Model IDs only ever come from config."""
        return model_for_role(role)

    # ------------------------------------------------------------------ the call

    def complete(
        self,
        *,
        model: str | None = None,
        role: str | None = None,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None = None,
        seed: int | None = None,
        purpose: str = "unspecified",
        run_id: str | None = None,
        params: dict[str, Any] | None = None,
        provider: str | None = None,
        free_tier: bool | None = None,
        trim: Any = None,
        arm: str | None = None,
    ) -> tuple[Any, CallRecord]:
        """Run one completion. Returns `(parsed_json_or_None, CallRecord)`.

        Give either `role` (preferred: the model comes from `configs/models.yaml`) or an explicit
        `model` plus `provider`.
        """
        if role is not None:
            model, provider, role_params = self.resolve_role(role)
            merged = {**role_params, **(params or {})}
        else:
            if model is None or provider is None:
                raise ValueError("pass either role=..., or both model=... and provider=...")
            merged = dict(params or {})

        if free_tier is None:
            free_tier = is_free_tier(provider)

        key = cache_mod.cache_key(
            model=model, messages=messages, schema=schema, params=merged, seed=seed
        )

        if self.use_cache:
            hit = cache_mod.lookup(self.conn, key)
            if hit is not None:
                record = CallRecord(
                    call_id=hit.call_id,
                    cache_key=key,
                    provider=provider,
                    model=model,
                    purpose=purpose,
                    run_id=run_id,
                    seed=seed,
                    input_tokens=hit.input_tokens,
                    output_tokens=hit.output_tokens,
                    thinking_tokens=hit.thinking_tokens,
                    list_price_usd=hit.list_price_usd,
                    arm=arm,
                    billed_usd=0.0,  # a cache hit costs nothing (06 §7.1 "cache first")
                    free_tier=hit.free_tier,
                    latency_ms=0,
                    status="ok",
                    created_at=hit.created_at,
                    response_json=hit.response_json,
                    cached=True,
                )
                log.info(
                    "cache hit",
                    extra={"event": "cache_hit", "purpose": purpose, "run_id": run_id},
                )
                return hit.parsed, record

        # Everything below this line costs money or quota. A subclass that has to refuse a call
        # belongs here and not in `complete`, so that a **cache hit above still gets served**: a
        # run that is out of budget must still be able to replay what it already paid for.
        self._before_call(model=model, provider=provider, messages=messages, params=merged)

        max_output = int(merged.get("max_output_tokens", 800))
        self.guard.guard(
            model,
            input_tokens=self.estimate_input_tokens(messages),
            max_output_tokens=max_output,
            free_tier=free_tier,
            purpose=purpose,
        )

        return self._call_with_retries(
            model=model,
            provider=provider,
            messages=messages,
            schema=schema,
            params=merged,
            seed=seed,
            purpose=purpose,
            run_id=run_id,
            arm=arm,
            free_tier=free_tier,
            key=key,
            trim=trim,
        )

    def _before_call(
        self,
        *,
        model: str,
        provider: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> None:
        """Hook: raise here to refuse a call that is about to cost something.

        Nothing in the base client needs it; `run_a1_daily.QuotaAwareClient` uses it to stop a day
        the free-tier quota can no longer pay for, without blocking cache hits.
        """

    def _call_with_retries(
        self,
        *,
        model: str,
        provider: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None,
        params: dict[str, Any],
        seed: int | None,
        purpose: str,
        run_id: str | None,
        free_tier: bool,
        key: str,
        trim: Any = None,
        arm: str | None = None,
    ) -> tuple[Any, CallRecord]:
        self._current_arm = arm
        try:
            return self._call_with_retries_inner(
                model=model,
                provider=provider,
                messages=messages,
                schema=schema,
                params=params,
                seed=seed,
                purpose=purpose,
                run_id=run_id,
                free_tier=free_tier,
                key=key,
                trim=trim,
            )
        finally:
            self._current_arm = None

    def _call_with_retries_inner(
        self,
        *,
        model: str,
        provider: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None,
        params: dict[str, Any],
        seed: int | None,
        purpose: str,
        run_id: str | None,
        free_tier: bool,
        key: str,
        trim: Any = None,
    ) -> tuple[Any, CallRecord]:
        impl = self.provider(provider)
        # DEC-065: carried onto every row this call writes, so the ledger says which answers were
        # produced from a trimmed prompt.
        trimmed = bool(getattr(trim, "trimmed", False))
        n_trimmed = int(getattr(trim, "n_trimmed", 0))
        attempt = 0
        repairs = 0
        current = list(messages)
        last_error: Exception | None = None

        max_output = int(params.get("max_output_tokens", 800))

        while attempt < MAX_ATTEMPTS:
            attempt += 1
            # DEC-066: *requested* is what the provider meters — input plus the output budget it
            # has to reserve — and it is recomputed per attempt, because a repair retry appends a
            # reminder message and so asks for more than the first attempt did.
            estimated_input = self.estimate_input_tokens(current)
            self.pace(
                provider,
                estimated_input + max_output,
                metered_tokens=estimated_input + GROQ_METERED_OVERHEAD,
            )
            started = time.perf_counter()
            try:
                response = impl.complete(
                    model=model,
                    messages=current,
                    schema=schema,
                    params=params,
                    seed=seed,
                )
            except RateLimited as exc:
                last_error = exc
                delay = backoff_seconds(attempt, exc.retry_after)
                log.warning(
                    "429 on attempt %d/%d, sleeping %.1fs",
                    attempt,
                    MAX_ATTEMPTS,
                    delay,
                    extra={"event": "rate_limited", "purpose": purpose, "run_id": run_id},
                )
                self._log_failure(
                    "error_429", exc, model, provider, purpose, run_id, seed, key, attempt, repairs
                )
                if attempt >= MAX_ATTEMPTS:
                    break
                self.sleep(delay)
                continue
            except ProviderError as exc:
                last_error = exc
                status = f"error_{exc.status}" if exc.status else "error"
                record = self._log_failure(
                    status, exc, model, provider, purpose, run_id, seed, key, attempt, repairs
                )
                if exc.is_retryable and attempt < MAX_ATTEMPTS:
                    delay = backoff_seconds(attempt)
                    log.warning(
                        "%s on attempt %d/%d, sleeping %.1fs",
                        status,
                        attempt,
                        MAX_ATTEMPTS,
                        delay,
                        extra={"event": "provider_error", "run_id": run_id},
                    )
                    self.sleep(delay)
                    continue

                # A strict-schema 400 is DEC-034's invalid-reply case wearing a different hat: the
                # model did generate something, the provider validated it against the schema and
                # rejected it. It therefore gets the same **one** repair retry as a reply that
                # arrives as unparsable text, instead of being abandoned on the first attempt.
                if exc.is_schema_failure and repairs < MAX_JSON_REPAIRS:
                    repairs += 1
                    log.warning(
                        "schema-validation 400, repair retry %d",
                        repairs,
                        extra={"event": "schema_repair", "run_id": run_id},
                    )
                    current = [*messages, {"role": "user", "content": REPAIR_REMINDER}]
                    continue
                return None, record

            latency_ms = int((time.perf_counter() - started) * 1000)

            # The call happened, so it is charged whatever the content turns out to be.
            cost = cost_of(
                model,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                thinking_tokens=response.thinking_tokens,
                free_tier=free_tier,
            )

            try:
                parsed = extract_json(response.text) if schema is not None else response.text
            except ValueError as exc:
                self._store(
                    self._record(
                        "invalid_json",
                        model,
                        provider,
                        purpose,
                        run_id,
                        seed,
                        key,
                        response,
                        cost,
                        latency_ms,
                        attempt,
                        repairs,
                        error=str(exc),
                        response_json=response.text[:4000],
                        trimmed=trimmed,
                        n_trimmed=n_trimmed,
                    )
                )
                if repairs < MAX_JSON_REPAIRS:
                    repairs += 1
                    log.warning(
                        "invalid JSON, repair retry %d",
                        repairs,
                        extra={"event": "json_repair", "run_id": run_id},
                    )
                    current = [*messages, {"role": "user", "content": REPAIR_REMINDER}]
                    continue
                # DEC-034: one repair, then give up and let the caller abstain.
                record = self._record(
                    "invalid_json",
                    model,
                    provider,
                    purpose,
                    run_id,
                    seed,
                    key,
                    response,
                    cost,
                    latency_ms,
                    attempt,
                    repairs,
                    error=str(exc),
                    response_json=response.text[:4000],
                    trimmed=trimmed,
                    n_trimmed=n_trimmed,
                )
                return None, record

            record = self._record(
                "ok",
                model,
                provider,
                purpose,
                run_id,
                seed,
                key,
                response,
                cost,
                latency_ms,
                attempt,
                repairs,
                response_json=json.dumps(parsed, ensure_ascii=False)
                if schema is not None
                else str(parsed),
                trimmed=trimmed,
                n_trimmed=n_trimmed,
            )
            self._store(record)
            log.info(
                "call ok: %d in / %d out / %d thinking tokens, list $%.6f",
                response.input_tokens,
                response.output_tokens,
                response.thinking_tokens,
                cost.list_usd,
                extra={
                    "event": "call_ok",
                    "purpose": purpose,
                    "run_id": run_id,
                    "model": model,
                    "call_id": record.call_id,
                },
            )
            return parsed, record

        status = "error_429" if isinstance(last_error, RateLimited) else "error"
        record = self._record(
            status,
            model,
            provider,
            purpose,
            run_id,
            seed,
            key,
            ProviderResponse(text=""),
            cost_of(model, input_tokens=0, output_tokens=0, free_tier=free_tier),
            0,
            attempt,
            repairs,
            error=str(last_error) if last_error else "exhausted retries",
            trimmed=trimmed,
            n_trimmed=n_trimmed,
        )
        return None, record

    # ------------------------------------------------------------------ records

    def _record(
        self,
        status: str,
        model: str,
        provider: str,
        purpose: str,
        run_id: str | None,
        seed: int | None,
        key: str,
        response: ProviderResponse,
        cost: Any,
        latency_ms: int,
        attempt: int,
        repairs: int,
        *,
        error: str | None = None,
        response_json: str = "",
        trimmed: bool = False,
        n_trimmed: int = 0,
        arm: str | None = None,
    ) -> CallRecord:
        return CallRecord(
            arm=arm if arm is not None else self._current_arm,
            call_id=uuid.uuid4().hex,
            cache_key=key,
            provider=provider,
            model=model,
            purpose=purpose,
            run_id=run_id,
            seed=seed,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            thinking_tokens=response.thinking_tokens,
            list_price_usd=cost.list_usd,
            billed_usd=cost.billed_usd,
            free_tier=cost.free_tier,
            latency_ms=latency_ms,
            status=status,
            created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            response_json=response_json,
            attempts=attempt,
            repairs=repairs,
            error=error,
            trimmed=trimmed,
            n_trimmed=n_trimmed,
        )

    def _log_failure(
        self,
        status: str,
        exc: Exception,
        model: str,
        provider: str,
        purpose: str,
        run_id: str | None,
        seed: int | None,
        key: str,
        attempt: int,
        repairs: int,
    ) -> CallRecord:
        """A failed attempt is logged with zero cost: no tokens were billed."""
        record = self._record(
            status,
            model,
            provider,
            purpose,
            run_id,
            seed,
            key,
            ProviderResponse(text=""),
            cost_of(model, input_tokens=0, output_tokens=0, free_tier=True),
            0,
            attempt,
            repairs,
            error=str(exc),
        )
        self._store(record)
        return record

    def _store(self, record: CallRecord) -> None:
        cache_mod.store(self.conn, record)
