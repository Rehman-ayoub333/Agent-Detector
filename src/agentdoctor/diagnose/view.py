"""Render a run for the Diagnoser (04 §4.1).

Two views, and the step numbering convention is what keeps them comparable: a step is always
labelled with its **original** index, so a filtered view's answers mean the same thing as a full
view's and `Diagnosis.is_valid_for` can check both against the same `n_steps`.

* **full** — every step (M1/M2: arms A1 and A2).
* **filtered** — DEC-011's shape: *task + agents + step 1 + top-k ±1 + last step*, with `k` relative
  to the trace length (DEC-067). This is what arms A3 and A4 send (M3).
"""

from __future__ import annotations

from collections.abc import Collection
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


def render_full_log(run: Run, *, drop: Collection[int] = ()) -> str:
    """Every step, in order.

    `drop` holds step indices removed by the DEC-065 trim. Each contiguous run of dropped steps
    is replaced by one `[trimmed N steps]` marker **in its original position**, so the model can
    see that context is missing and where — step numbers stay the original ones either way, which
    is what keeps a trimmed answer comparable with an untrimmed one.
    """
    dropped = set(drop)
    if not dropped:
        return "\n".join(render_step(step) for step in run.steps)

    from agentdoctor.diagnose.trim import marker_text

    lines: list[str] = []
    gap = 0
    for step in run.steps:
        if step.idx in dropped:
            gap += 1
            continue
        if gap:
            lines.append(marker_text(gap))
            gap = 0
        lines.append(render_step(step))
    if gap:
        lines.append(marker_text(gap))
    return "\n".join(lines)


VIEWS = ("full", "filtered")


def filtered_indices(run: Run, top_k: Collection[int]) -> list[int]:
    """DEC-011's kept set: step 1 + each top-k step and its ±1 neighbours + the last step.

    `top_k` is the scorer's ranking for this run (`trim.top_k_steps`), already cut to `k`. The
    neighbours are what make the view robust to an off-by-one in the ranker: the decisive step is
    often the one *beside* the step that looks wrong.

    An empty `top_k` is a real case — a run the scorer has not scored — and yields the shape's
    fixed part (first and last step) rather than the whole trace. A4 must never quietly become A2
    because a score was missing, so `arms.run_arm` refuses that case before it gets here.
    """
    indices = [step.idx for step in run.steps]
    if not indices:
        return []
    present = set(indices)
    kept = {indices[0], indices[-1]}
    for anchor in top_k:
        for idx in (anchor - 1, anchor, anchor + 1):
            if idx in present:
                kept.add(idx)
    return sorted(kept)


def filtered_drop(run: Run, top_k: Collection[int]) -> list[int]:
    """The complement of `filtered_indices`: what the filtered view hides."""
    kept = set(filtered_indices(run, top_k))
    return [step.idx for step in run.steps if step.idx not in kept]


def build_diagnoser_input(
    run: Run, *, view: str = "full", drop: Collection[int] = ()
) -> dict[str, Any]:
    """The input object of 04 §4.1.

    `reference_answer` is deliberately **absent**: the main setting shows the diagnoser no ground
    truth, because a real developer usually does not have it (DEC-005, 03 §1).

    `n_steps` is always the run's **original** step count, even when steps have been trimmed: the
    answer space is still 1..n, and `Diagnosis.is_valid_for` checks against the same n.
    """
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; expected one of {VIEWS}")
    return {
        "task": run.task.question,
        "agents": list(run.agents),
        "view": view,
        "steps_text": render_full_log(run, drop=drop),
        "n_steps": run.n_steps,
    }
