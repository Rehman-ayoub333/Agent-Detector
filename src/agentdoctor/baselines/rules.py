"""B1, the rule baseline — no LLM, $0 (04 §1 M4; task 9).

The rule, in order (docs/09 task 9):

1. the **first** step matching a tool-error pattern;
2. else the **first exact-duplicate** step (a step whose text repeats an earlier step's);
3. else fall back to B0.

The agent is whoever owns the chosen step. These same signals become scorer features in M2
(04 §2.2, "Rules (B1 signals as features)"), so they live in one place.

03 §3.3 matters here: the ResearchDesk faults F1-F6 are designed so that **none** of them produces
an error message, a crash or a repeated output, precisely so B1 has nothing to latch onto. B1 is
meant to be a weak, honest baseline, not a tuned detector.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentdoctor.baselines.position import PositionPrior, b0_predict
from agentdoctor.schema import Run, Step

# Tool-error markers. Deliberately conservative: a false positive moves B1's prediction onto a
# harmless step, and tuning this list against a test set would be tuning on test (DEC-002).
TOOL_ERROR_PATTERNS = (
    r"\btraceback\b",
    r"\bexception\b",
    r"\berror\b",
    r"\bfailed\b",
    r"\bfailure\b",
    r"\btimed? ?out\b",
    r"\bexitcode\s*:?\s*[1-9]",
    r"\bnon-?zero exit\b",
    r"\bpermission denied\b",
    r"\bnot found\b",
    r"\bcommand not found\b",
    r"\binvalid (?:syntax|argument|input)\b",
    r"\bunable to\b",
    r"\bcould not\b",
    r"\bno such file\b",
    r"\bHTTP (?:4\d\d|5\d\d)\b",
)

TOOL_ERROR_RE = re.compile("|".join(TOOL_ERROR_PATTERNS), re.IGNORECASE)

_WS = re.compile(r"\s+")
MIN_DUPLICATE_CHARS = 40  # below this, a repeat is noise ("ok", "done") rather than a loop


def step_text(step: Step) -> str:
    """The text B1 inspects: content plus reasoning, which is where errors surface."""
    parts = [step.content or ""]
    if step.reasoning:
        parts.append(step.reasoning)
    return "\n".join(parts)


def has_tool_error(step: Step) -> bool:
    """Rule 1 signal, also a scorer feature in M2."""
    return bool(TOOL_ERROR_RE.search(step_text(step)))


def normalise_for_duplicate(text: str) -> str:
    return _WS.sub(" ", text).strip().casefold()


def first_tool_error_step(run: Run) -> int | None:
    for step in run.steps:
        if has_tool_error(step):
            return step.idx
    return None


def first_duplicate_step(run: Run) -> int | None:
    """Rule 2 signal: the first step whose text exactly repeats an earlier step's."""
    seen: dict[str, int] = {}
    for step in run.steps:
        key = normalise_for_duplicate(step_text(step))
        if len(key) < MIN_DUPLICATE_CHARS:
            continue
        if key in seen:
            return step.idx
        seen[key] = step.idx
    return None


@dataclass(frozen=True)
class RuleHit:
    """Which rule fired, for the report's rule-coverage table."""

    step: int | None
    agent: str | None
    rule: str  # "tool_error" | "duplicate" | "b0_fallback"


def b1_predict(run: Run, prior: PositionPrior) -> RuleHit:
    """B1: first tool error, else first duplicate, else B0."""
    step = first_tool_error_step(run)
    rule = "tool_error"
    if step is None:
        step = first_duplicate_step(run)
        rule = "duplicate"
    if step is None:
        step, agent = b0_predict(run, prior)
        return RuleHit(step=step, agent=agent, rule="b0_fallback")

    found = run.step_at(step)
    return RuleHit(step=step, agent=(found.agent if found else None), rule=rule)
