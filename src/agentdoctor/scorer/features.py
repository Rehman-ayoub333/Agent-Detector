"""Per-step features for the scorer (04 §2.2).

Five groups of cheap, non-semantic features, plus the semantic ones from `embed.py`:

| group      | count | what |
|------------|-------|------|
| position   | 6     | `i`, `i/n`, `n`, `is_first`, `is_last`, `n - i` |
| agent      | 5     | changed, share of run, first appearance, is-final-answer-agent, n_agents |
| kind       | 3     | is_tool_call, is_tool_result, is_message |
| text stats | 7     | chars, chars / run median, numbers, question mark, hedging, negation, lines |
| rule flags | 3     | tool-error regex, empty output, exact duplicate of an earlier step |

The rule flags reuse `baselines/rules.py`, so B1's signals and the scorer's version of them cannot
drift apart (04 §2.2 calls for exactly that).

**No raw text reaches the model.** Everything here is a number, which is what lets LightGBM run in
minutes on a laptop CPU (ADR-6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentdoctor.baselines.rules import first_duplicate_step, has_tool_error, step_text
from agentdoctor.schema import Run, Step

# 04 §2.2 "hedging-word count" — words that mark uncertainty or an admission of failure.
HEDGING_WORDS = (
    "maybe",
    "might",
    "perhaps",
    "possibly",
    "assume",
    "assuming",
    "unsure",
    "unclear",
    "unable",
    "cannot",
    "can't",
    "not sure",
    "i think",
    "probably",
    "seems",
    "appears",
    "guess",
    "approximately",
)

NEGATION_WORDS = (
    "not",
    "no",
    "never",
    "none",
    "neither",
    "nor",
    "without",
    "fail",
    "failed",
    "wrong",
    "incorrect",
    "invalid",
)

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z']+")

# The feature names, in a fixed order. The order is part of the contract: a stored model's
# feature_importances_ line up with this list, so appending is safe but reordering is not.
# `step_idx`, not `idx`: the table already carries `idx` as an identifier column, and having the
# same name twice produced a DataFrame where `frame["idx"]` returned two columns and Parquet
# refused to write at all.
POSITION_FEATURES = ("step_idx", "rel_pos", "n_steps", "is_first", "is_last", "steps_remaining")
AGENT_FEATURES = (
    "agent_changed",
    "agent_step_share",
    "agent_first_appearance",
    "is_final_answer_agent",
    "n_agents",
)
KIND_FEATURES = ("is_tool_call", "is_tool_result", "is_message")
TEXT_FEATURES = (
    "n_chars",
    "chars_over_run_median",
    "n_numbers",
    "has_question_mark",
    "n_hedging",
    "n_negation",
    "n_lines",
)
RULE_FEATURES = ("tool_error_regex", "empty_output", "exact_duplicate_of_earlier_step")

BASE_FEATURE_NAMES: tuple[str, ...] = (
    *POSITION_FEATURES,
    *AGENT_FEATURES,
    *KIND_FEATURES,
    *TEXT_FEATURES,
    *RULE_FEATURES,
)


@dataclass(frozen=True)
class RunContext:
    """Per-run values a step's features depend on. Computed once per run, not per step."""

    n_steps: int
    n_agents: int
    median_chars: float
    agent_counts: dict[str, int]
    first_seen: dict[str, int]
    final_agent: str | None
    duplicate_step: int | None

    @classmethod
    def of(cls, run: Run) -> RunContext:
        lengths = sorted(len(step_text(step)) for step in run.steps)
        median = float(lengths[len(lengths) // 2]) if lengths else 0.0

        counts: dict[str, int] = {}
        first_seen: dict[str, int] = {}
        for step in run.steps:
            agent = step.agent or "<none>"
            counts[agent] = counts.get(agent, 0) + 1
            first_seen.setdefault(agent, step.idx)

        final_agent = run.steps[-1].agent if run.steps else None
        return cls(
            n_steps=run.n_steps,
            n_agents=max(run.n_agents, len(counts)),
            median_chars=median,
            agent_counts=counts,
            first_seen=first_seen,
            final_agent=final_agent,
            duplicate_step=first_duplicate_step(run),
        )


def _count_words(text: str, words: tuple[str, ...]) -> int:
    """Count occurrences of `words`, matching whole words for single tokens."""
    lowered = text.lower()
    tokens = set(_WORD.findall(lowered))
    total = 0
    for word in words:
        if " " in word:
            total += lowered.count(word)
        elif word in tokens:
            total += 1
    return total


def step_features(run: Run, step: Step, context: RunContext | None = None) -> dict[str, float]:
    """The base (non-semantic) features for one step."""
    context = RunContext.of(run) if context is None else context
    n = max(context.n_steps, 1)
    text = step_text(step)
    agent = step.agent or "<none>"
    previous = run.step_at(step.idx - 1)

    features: dict[str, float] = {
        # position
        "step_idx": float(step.idx),
        "rel_pos": step.idx / n,
        "n_steps": float(context.n_steps),
        "is_first": float(step.idx == 1),
        "is_last": float(step.idx == context.n_steps),
        "steps_remaining": float(context.n_steps - step.idx),
        # agent
        "agent_changed": float(previous is not None and previous.agent != step.agent),
        "agent_step_share": context.agent_counts.get(agent, 0) / n,
        "agent_first_appearance": float(context.first_seen.get(agent, step.idx) == step.idx),
        "is_final_answer_agent": float(
            context.final_agent is not None and step.agent == context.final_agent
        ),
        "n_agents": float(context.n_agents),
        # kind
        "is_tool_call": float(step.kind == "tool_call"),
        "is_tool_result": float(step.kind == "tool_result"),
        "is_message": float(step.kind == "message"),
        # text stats
        "n_chars": float(len(text)),
        "chars_over_run_median": (
            len(text) / context.median_chars if context.median_chars > 0 else 0.0
        ),
        "n_numbers": float(len(_NUMBER.findall(text))),
        "has_question_mark": float("?" in text),
        "n_hedging": float(_count_words(text, HEDGING_WORDS)),
        "n_negation": float(_count_words(text, NEGATION_WORDS)),
        "n_lines": float(text.count("\n") + 1 if text else 0),
        # rule flags (B1's signals, 04 §2.2)
        "tool_error_regex": float(has_tool_error(step)),
        "empty_output": float(not text.strip()),
        "exact_duplicate_of_earlier_step": float(context.duplicate_step == step.idx),
    }
    return features


def run_features(run: Run) -> list[dict[str, float]]:
    """Base features for every step in a run, in step order."""
    context = RunContext.of(run)
    return [step_features(run, step, context) for step in run.steps]
