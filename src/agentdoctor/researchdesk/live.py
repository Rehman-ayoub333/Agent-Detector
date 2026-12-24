"""The one place ResearchDesk may touch a real provider (DEC-094). Ledgered and budget-guarded.

**Everything else in this package is still mocked and must stay that way.** The test suite greps
the other modules for provider imports and fails if one appears; this module is the single
documented exception, and it reaches a provider only through `LlmClient`, which means:

* every call is written to the ledger with tokens, list price and purpose (DEC-014);
* the **budget guard refuses a call that would breach the $20 cap or its per-purpose allowance**
  before it is sent (DEC-004);
* answers are cached, so a repeated run costs nothing and prefix replay stays exact.

**Output ceiling, and the measurement that set it.** `gpt-oss-20b` is a reasoning model: it emits
an analysis channel before its content. At a 400-token ceiling the first live smoke test (DEC-094,
3 questions, $0.0008) returned **`ok` with 400 output tokens and an EMPTY reply** on several turns —
the whole budget went to reasoning and nothing was left for the answer. The ceiling is therefore
**800**, which the smoke test confirmed is enough. It is an app parameter rather than a
comparability constraint, because ResearchDesk has no frozen baseline to stay comparable with.
**Truncations are counted, not ignored**: that counter is what found this, and the pilot reports it
rather than presenting empty agent turns as normal ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentdoctor.llm.client import LlmClient

#: See the module docstring. Raising this changes the pilot's cost and must be re-dry-run.
MAX_OUTPUT_TOKENS = 800

#: Ledger purpose for every ResearchDesk call, so its spend is separable from the arms'.
PURPOSE = "researchdesk"


@dataclass
class LedgeredClient:
    """Adapts `LlmClient` to the `AgentClient` protocol `app.run_app` expects.

    Deliberately thin: it owns no retry logic, no pacing and no budget arithmetic, because all
    three already live in `LlmClient` and a second copy would drift from the first.
    """

    client: LlmClient
    run_id: str
    role: str = "cheap"
    seed: int = 0
    #: One entry per call: (agent, tokens_out, truncated). Read by the pilot report.
    calls: list[tuple[str, int, bool]] = field(default_factory=list)
    usd: float = 0.0
    #: Provider 400s. Free, but each triggers a repair retry, so the count is worth reporting.
    errors: int = 0

    def complete(self, agent: str, prompt: str) -> str:
        """One agent turn. Raises if the budget guard refuses — never degrades silently."""
        messages = [{"role": "user", "content": prompt}]
        _parsed, record = self.client.complete(
            role=self.role,
            messages=messages,
            schema=None,
            seed=self.seed,
            purpose=PURPOSE,
            run_id=self.run_id,
            params={"max_output_tokens": MAX_OUTPUT_TOKENS, "temperature": 0},
        )
        text = _text_of(record)
        out_tokens = int(getattr(record, "output_tokens", 0) or 0)
        #: A reply that used the whole ceiling was probably cut off. Counted so the pilot can
        #: report it rather than present truncated agent turns as normal ones.
        truncated = out_tokens >= MAX_OUTPUT_TOKENS
        self.calls.append((agent, out_tokens, truncated))
        self.usd += float(getattr(record, "list_price_usd", 0.0) or 0.0)
        if str(getattr(record, "status", "ok")) != "ok":
            self.errors += 1
        return text

    @property
    def truncations(self) -> int:
        return sum(1 for _, _, cut in self.calls if cut)


def _text_of(record: Any) -> str:
    """The reply text out of `CallRecord.response_json`.

    The record stores the provider's raw response rather than a plain string, because the ledger
    has to keep what was actually returned. This pulls the assistant's text back out, and returns
    `""` rather than raising on an unexpected shape — an empty agent turn is a visible, countable
    outcome in the trace, whereas an exception here would lose a call that has already been paid
    for and logged.
    """
    import json

    blob = getattr(record, "response_json", None)
    if not blob:
        return ""
    try:
        payload = json.loads(blob)
    except (json.JSONDecodeError, TypeError):
        return blob if isinstance(blob, str) else ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in ("text", "content", "output_text"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            message = (choices[0] or {}).get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content
    return ""
