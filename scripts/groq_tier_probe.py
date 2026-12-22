"""Which Groq tier is active? One live call, read the `x-ratelimit-*` headers, print the verdict.

The same method DEC-070 (14 Dec 2026) and DEC-077 (18 Dec 2026) used, written down as a script so
the third reading is comparable with the first two instead of being re-improvised each time.

Why headers and not the dashboard: the account page states what was *purchased*, and DEC-077 found
that what was purchased and what the API enforces are different questions. The headers are what the
runner actually hits.

**The reset windows, not the limit names, identify the window a limit belongs to.** The header
`x-ratelimit-limit-requests: 100` does not say "per day" anywhere; `x-ratelimit-reset-requests`
does, because a bucket of N refilling one unit at a time resets in `window / N` seconds:

* 100 requests resetting in 864 s -> 864 x 100 = 86,400 s = a **per-day** bucket
* 1,000 requests resetting in 86.4 s -> also a per-day bucket, ten times larger
* 8,000 tokens resetting in 7.5 ms per token -> 7.5 ms x 8,000 = 60 s = a **per-minute** bucket

Cost: one call of a few dozen tokens on the cheap model, so a fraction of a cent at list price.
It is a diagnostic, not an arm: it stores no prediction and belongs to no experiment.

    uv run python scripts/groq_tier_probe.py
"""

from __future__ import annotations

import os
import re
import sys

PROBE_MODEL = "openai/gpt-oss-20b"  # the cheap arm's model (DEC-077 probed the same one)

#: Only these are printed. Nothing else from the response is read, and the key is never printed.
HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
)

#: What the free tier enforced on 18 Dec 2026 (DEC-077). A reading matching it is not an upgrade.
FREE_TIER = {"requests_per_day": 100, "tokens_per_minute": 8000}


def seconds(value: str | None) -> float | None:
    """Groq writes reset windows as `14m24s`, `622ms`, `1.5s`. Return them in seconds."""
    if not value:
        return None
    total, found = 0.0, False
    for amount, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", value):
        total += float(amount) * {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
        found = True
    return total if found else None


def probe() -> dict[str, str]:
    """One live call. Returns the rate-limit headers; raises if the key is missing."""
    from dotenv import load_dotenv

    from agentdoctor.paths import REPO_ROOT

    load_dotenv(REPO_ROOT / ".env", override=False)
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set; put it in .env (never in git)")

    from groq import Groq

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    raw = client.chat.completions.with_raw_response.create(
        model=PROBE_MODEL,
        messages=[{"role": "user", "content": "ok"}],
        max_completion_tokens=1,
        temperature=0,
    )
    completion = raw.parse()
    usage = getattr(completion, "usage", None)
    print(
        f"one live call on {PROBE_MODEL}: "
        f"{int(getattr(usage, 'prompt_tokens', 0) or 0)} input + "
        f"{int(getattr(usage, 'completion_tokens', 0) or 0)} output tokens"
    )
    return {name: raw.headers.get(name) for name in HEADERS}


def report(headers: dict[str, str]) -> int:
    for name in HEADERS:
        value = headers.get(name)
        extra = ""
        if name.startswith("x-ratelimit-reset"):
            total = seconds(value)
            extra = f"   = {total:g} s" if total is not None else ""
        print(f"  {name}: {value}{extra}")

    rpd = headers.get("x-ratelimit-limit-requests")
    tpm = headers.get("x-ratelimit-limit-tokens")
    reset_requests = seconds(headers.get("x-ratelimit-reset-requests"))
    print()
    if rpd and reset_requests:
        window = float(rpd) * reset_requests
        print(
            f"  requests bucket: {rpd} refilling one per {reset_requests:g} s "
            f"-> a {window / 3600:.1f}-hour window "
            f"({'per DAY' if abs(window - 86_400) < 3_600 else 'NOT per day'})"
        )

    upgraded = (
        rpd is not None
        and tpm is not None
        and (int(float(rpd)) > FREE_TIER["requests_per_day"]
             or int(float(tpm)) > FREE_TIER["tokens_per_minute"])
    )
    print()
    if upgraded:
        print(
            "VERDICT: a PAID/Developer tier appears ACTIVE - the enforced limits are above the "
            f"free tier's {FREE_TIER['requests_per_day']} RPD / "
            f"{FREE_TIER['tokens_per_minute']} TPM (DEC-077).\n"
            "         Set the new limits in configs/models.yaml `daily_limits` and record the "
            "reading as a DEC.\n"
            "         Tokens-per-day is still not in any header; it is only in the body of the 429."
        )
    else:
        print(
            "VERDICT: the FREE tier is still active - the enforced limits match DEC-077's "
            f"{FREE_TIER['requests_per_day']} RPD / {FREE_TIER['tokens_per_minute']} TPM.\n"
            "         An upgrade raises TPM; it never lowers the requests limit."
        )
    return 0


if __name__ == "__main__":
    sys.exit(report(probe()))
