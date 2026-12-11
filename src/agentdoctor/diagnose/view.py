"""Render a run for the Diagnoser (04 §4.1).

Milestone 1 needs only the **full** view. The filtered view (DEC-011) is M3 work, but the step
numbering convention is fixed here so the two cannot disagree later: a step is always labelled with
its **original** index, so a filtered view's answers stay comparable with a full view's.
"""

from __future__ import annotations

from typing import Any

from agentdoctor.schema import Run, Step

MAX_STEP_CHARS = 2000  # a single runaway step must not dominate the prompt
TRUNCATION_NOTE = " …[truncated]"


def _clip(text: str, limit: int = MAX_STEP_CHARS) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + TRUNCATION_NOTE


def render_step(step: Step) -> str:
    """One step as `[step i] (Agent) kind: content`, with reasoning and tool args kept.

    `reasoning` and `tool_args` are included on purpose (03 §3.7): TelemetrySuffBench found that
    stripping decision content drops origin-step accuracy to zero for every model they tested.
    """
    agent = step.agent or "unknown"
    head = f"[step {step.idx}] ({agent})"
    if step.kind != "message":
        head += f" {step.kind}"
    if step.tool_name:
        head += f" tool={step.tool_name}"

    parts = [head]
    if step.reasoning:
        parts.append(f"  reasoning: {_clip(step.reasoning, 600)}")
    if step.tool_args:
        rendered = ", ".join(f"{k}={_clip(str(v), 300)}" for k, v in step.tool_args.items())
        parts.append(f"  args: {_clip(rendered, 600)}")
    content = _clip(step.content or "")
    if content:
        parts.append(f"  {content}")
    return "\n".join(parts)


def render_full_log(run: Run) -> str:
    """Every step, in order."""
    return "\n".join(render_step(step) for step in run.steps)


def build_diagnoser_input(run: Run, *, view: str = "full") -> dict[str, Any]:
    """The input object of 04 §4.1.

    `reference_answer` is deliberately **absent**: the main setting shows the diagnoser no ground
    truth, because a real developer usually does not have it (DEC-005, 03 §1).
    """
    if view != "full":
        raise ValueError(f"view {view!r} is Milestone 3 work; M1 only builds the full view")
    return {
        "task": run.task.question,
        "agents": list(run.agents),
        "view": view,
        "steps_text": render_full_log(run),
        "n_steps": run.n_steps,
    }
