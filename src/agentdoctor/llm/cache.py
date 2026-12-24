"""SQLite response cache, so an identical request is never paid for twice (06 §7.1).

The key is `sha256(model | messages | schema | params | seed)`. It deliberately does **not**
include the purpose or the run id, so the same prompt reused in two experiments hits the cache.
Cached rows live in `llm_calls`, keyed by `cache_key UNIQUE`, so the cache and the cost ledger are
the same table and cannot disagree.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from agentdoctor.logging_setup import get_logger

log = get_logger("llm.cache")

# Params that change the response and so belong in the key. Anything else (timeouts, retry counts)
# must not change it, or a retry would miss its own cached result.
# `effort` is Anthropic's thinking-depth control (DEC-064) and changes the reply, so it is keyed.
# `batch` deliberately is **not**: the batch and the standard-API fallback send a byte-identical
# body to the same model, so an item answered by one must be servable to the other.
KEYED_PARAMS = (
    "temperature",
    "top_p",
    "max_output_tokens",
    "thinking_level",
    "reasoning_effort",
    "effort",
    "strict_json_schema",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def cache_key(
    *,
    model: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any] | None,
    params: dict[str, Any] | None,
    seed: int | None,
) -> str:
    """Stable key for one request."""
    keyed = {k: (params or {}).get(k) for k in KEYED_PARAMS if (params or {}).get(k) is not None}
    payload = "|".join(
        [
            model,
            _canonical(messages),
            _canonical(schema),
            _canonical(keyed),
            "" if seed is None else str(seed),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CachedCall:
    """A previously stored successful call."""

    call_id: str
    model: str
    response_json: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    list_price_usd: float
    billed_usd: float
    free_tier: bool
    latency_ms: int
    status: str
    created_at: str

    @property
    def parsed(self) -> Any:
        """The cached reply as JSON, or **None** if it is not JSON.

        `LlmClient.complete` documents its first return value as "parsed JSON or None", and every
        caller already handles None — for the diagnoser it is DEC-034's invalid-reply path, which
        logs and retries. This used to `json.loads` unconditionally, which was safe only while
        every caller asked for a JSON schema. ResearchDesk's agents reply in plain text, so the
        first cache **hit** on a free-text reply raised `JSONDecodeError` and killed the whole run
        (found by DEC-094's smoke test). Returning None keeps the documented contract and keeps a
        non-JSON cache entry visible to the caller instead of fatal to it.
        """
        if not self.response_json:
            return None
        try:
            return json.loads(self.response_json)
        except (json.JSONDecodeError, TypeError):
            return None


def lookup(conn: sqlite3.Connection, key: str) -> CachedCall | None:
    """Return a cached **successful** call, or None.

    Failures are stored too (06 §7.3 wants every call logged, including errors), but they must not
    be served from the cache: a 429 should be retried, not replayed forever.
    """
    row = conn.execute(
        "SELECT * FROM llm_calls WHERE cache_key = ? AND status = 'ok'", (key,)
    ).fetchone()
    if row is None:
        return None
    log.debug("cache hit", extra={"event": "cache_hit", "call_id": row["call_id"]})
    return CachedCall(
        call_id=row["call_id"],
        model=row["model"],
        response_json=row["response_json"] or "",
        input_tokens=row["input_tokens"] or 0,
        output_tokens=row["output_tokens"] or 0,
        thinking_tokens=row["thinking_tokens"] or 0,
        list_price_usd=float(row["list_price_usd"] or 0.0),
        billed_usd=float(row["billed_usd"] or 0.0),
        free_tier=bool(row["free_tier"]),
        latency_ms=row["latency_ms"] or 0,
        status=row["status"],
        created_at=row["created_at"] or "",
    )


def store(conn: sqlite3.Connection, record: Any) -> None:
    """Insert a `CallRecord` into `llm_calls`.

    Two details matter:

    * `INSERT OR IGNORE` on the unique cache key, so two processes racing on the same request
      cannot both be charged.
    * **Only successful calls carry the cache key.** A failed attempt is still logged (06 §7.3
      wants every call recorded, errors included) but with `cache_key = NULL`, because SQLite
      allows many NULLs in a UNIQUE column. Were a failure to take the key, the `OR IGNORE` would
      silently drop the successful retry's row and its cost would never reach the ledger.
    """
    key = record.cache_key if record.status == "ok" else None

    # For a failed call, keep the provider's error text in `response_json`, which is otherwise
    # empty for failures. Without it the ledger says only "error_400" and the cause cannot be
    # diagnosed afterwards without paying to reproduce it — which is exactly what happened to the
    # 6 failed A1 calls in the M1 pilot. 06 §4 keeps its columns; the field just carries the
    # diagnostic payload that fits it.
    payload = record.response_json
    if record.status != "ok" and record.error:
        payload = json.dumps({"error": record.error[:2000], "attempts": record.attempts})

    conn.execute(
        """
        INSERT OR IGNORE INTO llm_calls (
            call_id, cache_key, provider, model, purpose, run_id, seed,
            input_tokens, output_tokens, thinking_tokens,
            list_price_usd, billed_usd, free_tier, latency_ms, status, created_at, response_json,
            trimmed, n_trimmed, arm
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            record.call_id,
            key,
            record.provider,
            record.model,
            record.purpose,
            record.run_id,
            record.seed,
            record.input_tokens,
            record.output_tokens,
            record.thinking_tokens,
            record.list_price_usd,
            record.billed_usd,
            int(record.free_tier),
            record.latency_ms,
            record.status,
            record.created_at,
            payload,
            int(getattr(record, "trimmed", False)),  # DEC-065
            int(getattr(record, "n_trimmed", 0)),
            # DEC-078: which arm this call belongs to. NULL when the caller did not say, which is
            # honest — the ledger must not infer an arm it was not told, because inferring it from
            # the model is the exact bug this column exists to fix.
            getattr(record, "arm", None) or None,
        ),
    )
    conn.commit()
