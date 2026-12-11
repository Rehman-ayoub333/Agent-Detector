"""Who&When Pro (text split) -> the common step schema (03 §3.7).

**One trajectory entry = one step.** That matches 03 §3.5 ("one step = one agent message *or* one
tool call together with its result"), because Who&When Pro already bundles an action with its
observation, and it keeps our step indices aligned with the indices `resolve_label_step` returns.
Splitting an action into a call plus a result would shift every index and break the labels.

Entry shapes differ per framework (DEC-053): `action` entries carry `reasoning`/`code`/`action`/
`observation`; `agent` entries carry `output` and sometimes `tool_actions`; macnet, metagpt and
mathchat entries have **no `kind` key at all** and use `agent_id`/`role`/`output` instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from agentdoctor.data.raw_io import (
    WwpRow,
    as_str,
    family_of_mode,
    iter_wwp_rows,
    resolve_label_step,
)
from agentdoctor.schema import Label, Meta, Run, Step, StepKind, Task

# Keys whose values become the step's visible content, in the order they are rendered.
_CONTENT_KEYS = ("content", "plan", "output", "action", "code", "observation", "turns")
_LABELLED_CONTENT = {
    "plan": "Plan",
    "action": "Action",
    "code": "Code",
    "observation": "Observation",
    "turns": "Turns",
}


def entry_agent(entry: dict[str, Any]) -> str | None:
    """Agent that owns one trajectory entry, or None for framework-level entries."""
    for key in ("agent", "agent_id"):
        value = as_str(entry.get(key))
        if value:
            return value
    if entry.get("kind") in {None, "agent"}:
        role = as_str(entry.get("role"))
        if role:
            return role
    return None


def entry_kind(entry: dict[str, Any]) -> StepKind:
    """`tool_call` when the agent acted through a tool, otherwise `message`."""
    kind = entry.get("kind")
    if kind == "action":
        return "tool_call"
    if entry.get("tool_actions") or entry.get("code") or entry.get("action"):
        return "tool_call"
    return "message"


def entry_tool_name(entry: dict[str, Any]) -> str | None:
    """A coarse tool name: the executor for code steps, else the action's first word."""
    if entry.get("code"):
        return "code_interpreter"
    action = as_str(entry.get("action"))
    if action:
        return action.split()[0] if action.split() else None
    if entry.get("tool_actions"):
        return "tool_actions"
    return None


def entry_tool_args(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Keep the raw call payload. 03 §3.7 keeps `tool_args` on purpose (TelemetrySuffBench)."""
    args = {
        key: entry[key]
        for key in ("action", "code", "tool_actions")
        if entry.get(key) not in (None, "")
    }
    return args or None


def entry_content(entry: dict[str, Any]) -> str:
    """Render one entry as text, labelling the parts so nothing is silently dropped."""
    parts: list[str] = []
    for key in _CONTENT_KEYS:
        value = entry.get(key)
        if value in (None, "", [], {}):
            continue
        label = _LABELLED_CONTENT.get(key)
        text = str(value)
        parts.append(f"{label}: {text}" if label else text)
    error = entry.get("error")
    if error not in (None, "", "None", "nan"):
        parts.append(f"Error: {error}")
    return "\n".join(parts)


def parse_row(row: WwpRow) -> Run:
    """Parse one Who&When Pro text row into a `Run`."""
    agents: list[str] = []
    declared = row.extras.get("agents")
    if isinstance(declared, list):
        agents.extend(str(agent) for agent in declared)

    steps: list[Step] = []
    for position, entry in enumerate(row.trajectory):
        agent = entry_agent(entry)
        if agent and agent not in agents:
            agents.append(agent)
        steps.append(
            Step(
                idx=position + 1,
                agent=agent,
                kind=entry_kind(entry),
                content=entry_content(entry),
                tool_name=entry_tool_name(entry),
                tool_args=entry_tool_args(entry),
                reasoning=as_str(entry.get("reasoning")) or None,
            )
        )

    step_idx, route = resolve_label_step(row.ground_truth, row.trajectory)

    label_agent = row.label_agent
    if label_agent:
        by_fold = {agent.casefold(): agent for agent in agents}
        if label_agent.casefold() in by_fold:
            label_agent = by_fold[label_agent.casefold()]
        else:
            # The ground truth names an agent the trajectory never shows (magentic-one does this
            # for agents whose turns were replayed out). Declare it, so the run still validates and
            # agent accuracy stays scoreable.
            agents.append(label_agent)

    return Run(
        run_id=row.run_id,
        source="who_when_pro",
        task=Task(question=row.query, reference_answer=row.reference_answer),
        agents=agents,
        steps=steps,
        label=Label(
            agent=label_agent,
            step=step_idx,
            mode=row.mode,
            family=family_of_mode(row.mode),
            step_valid=step_idx is not None,
            raw_step=as_str(row.ground_truth.get("step")),
            reason=None,  # Who&When Pro has no free-text reason
        ),
        meta=Meta(
            framework=row.framework,
            benchmark=row.benchmark,
            group_id=row.group_id,
            subset="text",
            split=None,  # assigned in task 6
            label_route=route,
        ),
    )


def parse_wwp(path: Path | None = None, *, limit: int | None = None) -> Iterator[Run]:
    """Parse the whole Who&When Pro text split, streaming."""
    for row in iter_wwp_rows(path, limit=limit):
        yield parse_row(row)
