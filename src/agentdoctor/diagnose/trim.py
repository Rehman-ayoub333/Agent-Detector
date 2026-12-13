"""The prompt input-token cap and the trim rule (DEC-065).

**Why a cap at all.** Groq's free tier allows 8,000 tokens per minute, and its 413 is about a
*single request*: "tokens per minute (TPM): Limit 8000, Requested 8809". A prompt over that is
permanently unservable however long we wait, and 33 of 184 Test A prompts (18%) are over it. The
traces cannot be dropped — DEC-002/005 forbid filtering Who&When — so the prompt is trimmed.

**What "Requested" counts, measured from the ledger rather than assumed.** Two things were
established before choosing the cap:

* On all 28 successful Groq calls, `prompt_tokens` = our local `o200k` estimate **+ 276 exactly**
  (zero variance). That constant is the chat template plus the strict JSON schema, which the
  request carries but our estimate of the messages does not.
* On both stored 413s, `Requested` = the same local estimate **+ 761**. With
  `max_output_tokens` at 2,000 at the time, `Requested` is therefore **not** input + output
  budget.

So the cap follows the "otherwise" branch: **`cap = groq_tpm - 500 = 7,500` metered prompt
tokens**, which is `7,500 - 276 = 7,224` in the local estimate we can compute before sending.

**Correction (13 Dec).** The first reading of that evidence was that `Requested` is the metered
prompt plus a *fixed* 485-token allowance, so a prompt at the cap would always request 7,985 and
fit. The router-fit run refuted it: two prompts that were trimmed and under the cap (own metered
size ~7,458 and ~7,085) were still refused, with `Requested` 8,301 and 8,110 — an excess of 843
and 1,026, not constant. `Requested` also counts tokens still inside the rolling minute, so the
cap cannot by itself prevent a 413: the limit is a **rate**. The cap's real job is narrower and
still essential — it makes a single oversized prompt servable at all. Staying inside the rate is
the pacer's job (DEC-066), and a TPM 413 that slips through is retried as the rate limiting it is.
The `+276` metered relation is unaffected: 28 successes, zero variance, a property of one request.

**The same prompt goes to both arms.** Trimming is a property of the prompt, not of the provider,
so the cheap and strong arms are capped identically — otherwise A1 and A2 would be answering
different questions and RQ2's comparison would be meaningless. The strong model's own limits are
nowhere near this cap; it is Groq's limit that sets the shared prompt size.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from agentdoctor.llm.providers import (
    GROQ_REQUEST_ALLOWANCE_TOKENS,
    GROQ_TEMPLATE_OVERHEAD_TOKENS,
)
from agentdoctor.logging_setup import get_logger
from agentdoctor.schema import Run

log = get_logger("diagnose.trim")

GROQ_TPM = 8000  # the free tier's limit, from its own error text
TPM_SAFETY_MARGIN = 500  # DEC-065; also covers the measured 485-token request allowance
CAP_METERED_TOKENS = GROQ_TPM - TPM_SAFETY_MARGIN  # 7500, on provider-metered prompt tokens

# Measured on 28 successful calls, zero variance: metered prompt = local estimate + 276. Defined
# with the provider, because it is a fact about Groq's metering rather than about the cap.
TEMPLATE_OVERHEAD_TOKENS = GROQ_TEMPLATE_OVERHEAD_TOKENS
CAP_ESTIMATED_TOKENS = CAP_METERED_TOKENS - TEMPLATE_OVERHEAD_TOKENS  # 7224

# What the provider's own 413 counts for a prompt at the cap: metered + the fixed allowance.
REQUEST_ALLOWANCE_TOKENS = GROQ_REQUEST_ALLOWANCE_TOKENS

# "[trimmed 12 steps]" is about 7 tokens; 8 is used so the planner never under-counts a marker.
MARKER_TOKENS = 8


def marker_text(n: int) -> str:
    """The gap marker. The count is stated so the model knows context is missing, and where."""
    return f"[trimmed {n} step{'s' if n != 1 else ''}]"


@dataclass
class TrimInfo:
    """What the trim did to one prompt. Stored in the ledger (`trimmed`, `n_trimmed`)."""

    trimmed: bool = False
    n_trimmed: int = 0
    dropped: list[int] = field(default_factory=list)
    kept_protected: list[int] = field(default_factory=list)
    tokens_before: int = 0
    tokens_after: int = 0
    cap: int = CAP_ESTIMATED_TOKENS

    @property
    def metered_after(self) -> int:
        """What the provider will count for the trimmed prompt."""
        return self.tokens_after + TEMPLATE_OVERHEAD_TOKENS


def top_k_steps(
    conn: sqlite3.Connection,
    run_id: str,
    k: int,
    *,
    scorer_version: str = "v1",
) -> list[int]:
    """The scorer's top-k step indices for one run, best first.

    Returns `[]` when the run has no scores, which the caller must treat as "protect nothing but
    the task" rather than silently protecting the wrong steps.
    """
    rows = conn.execute(
        "SELECT idx FROM step_scores WHERE run_id = ? AND scorer_version = ? "
        "ORDER BY rank ASC LIMIT ?",
        (run_id, scorer_version, k),
    ).fetchall()
    return [int(row["idx"]) for row in rows]


def plan_trim(
    *,
    step_indices: list[int],
    step_tokens: dict[int, int],
    protected: set[int],
    overhead_tokens: int,
    cap_tokens: int = CAP_ESTIMATED_TOKENS,
) -> list[int]:
    """Choose which step indices to drop. Returns them in trace order.

    The rule (DEC-065): the system prompt, the task and the scorer's top-k steps are always kept
    in full; of the remaining context steps, the one **farthest from the top-k** goes first, on the
    grounds that distance from the suspected fault is the best available proxy for irrelevance.
    Ties go to the later step, keeping the earlier context that usually sets the task up.
    """
    if not protected:
        # With no scores there is nothing to measure distance from, so the trace's own end is
        # used as the anchor: the failure is far more often late than early (B0's prior).
        protected = {step_indices[-1]} if step_indices else set()

    def distance(idx: int) -> int:
        return min((abs(idx - anchor) for anchor in protected), default=0)

    droppable = sorted(
        (idx for idx in step_indices if idx not in protected),
        key=lambda idx: (-distance(idx), -idx),  # farthest first, then latest first
    )

    kept = set(step_indices)
    dropped: list[int] = []

    def total() -> int:
        body = sum(step_tokens.get(idx, 0) for idx in sorted(kept))
        markers = _marker_count(sorted(kept), step_indices)
        return overhead_tokens + body + markers * MARKER_TOKENS

    for idx in droppable:
        if total() <= cap_tokens:
            break
        kept.discard(idx)
        dropped.append(idx)

    return sorted(dropped)


def _marker_count(kept: list[int], all_indices: list[int]) -> int:
    """How many contiguous gaps the kept set leaves, i.e. how many markers get rendered."""
    if not all_indices:
        return 0
    kept_set = set(kept)
    gaps = 0
    previous_dropped = False
    for idx in all_indices:
        missing = idx not in kept_set
        if missing and not previous_dropped:
            gaps += 1
        previous_dropped = missing
    return gaps


def relative_k_for(run: Run) -> int:
    """`k` for this run under DEC-067."""
    from agentdoctor.scorer.width import relative_k

    return relative_k(run.n_steps)
