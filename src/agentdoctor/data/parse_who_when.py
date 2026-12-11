"""Who&When -> the common step schema (03 §3.7).

Two facts from the week-1 checks drive this parser (DEC-052):

* `mistake_step` is **0-based** in both subsets, so `label.step = mistake_step + 1`.
* Algorithm-Generated messages name the agent in `name`; Hand-Crafted has no `name`, so the agent
  is the leading word of `role` (`Orchestrator (thought)` -> `Orchestrator`).

Three Hand-Crafted rows point past the end of their own history. They are kept with
`label.step_valid = False` (DEC-053), because Who&When is the headline test set and is never
filtered (DEC-002).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from agentdoctor.data.raw_io import (
    WHO_WHEN_SUBSETS,
    WhoWhenRow,
    group_id_for,
    iter_who_when_rows,
    who_when_agent_of,
)
from agentdoctor.schema import Label, Meta, Run, Step, Task

# 03 §1: Algorithm-Generated runs come from CaptainAgent, Hand-Crafted from Magentic-One.
SUBSET_FRAMEWORK = {
    "Algorithm-Generated": "captainagent",
    "Hand-Crafted": "magentic-one",
}

# Agents that are code executors, so their messages are tool output rather than agent reasoning.
TOOL_EXECUTOR_AGENTS = {"computer_terminal", "computerterminal"}


def _step_kind(agent: str | None) -> str:
    if agent and agent.casefold() in TOOL_EXECUTOR_AGENTS:
        return "tool_result"
    return "message"


def parse_row(row: WhoWhenRow) -> Run:
    """Parse one Who&When row into a `Run`."""
    agents: list[str] = []
    steps: list[Step] = []

    for position, message in enumerate(row.history):
        agent = who_when_agent_of(message, row.subset)
        if agent and agent not in agents:
            agents.append(agent)
        steps.append(
            Step(
                idx=position + 1,
                agent=agent,
                kind=_step_kind(agent),
                content=str(message.get("content") or ""),
            )
        )

    # The label agent speaks in the history for all 184 real rows (week-1 checks §3.4), but the
    # spelling can differ in case ("Websurfer" vs "WebSurfer"), so match case-insensitively and
    # keep the spelling the history uses. If it does not speak at all, declare it on the run
    # anyway, so agent accuracy stays scoreable; `data build` counts such runs (§5.2).
    label_agent = row.mistake_agent
    if label_agent:
        by_fold = {agent.casefold(): agent for agent in agents}
        if label_agent.casefold() in by_fold:
            label_agent = by_fold[label_agent.casefold()]
        else:
            agents.append(label_agent)

    label = Label(
        agent=label_agent,
        step=row.label_step_1based,
        mode=row.mistake_type,
        family="unknown",  # Who&When has no failure-type label (03 §1)
        step_valid=row.label_step_in_range,
        raw_step=str(row.mistake_step_raw),
        reason=row.mistake_reason,
    )
    if not label.step_valid:
        # Keep the raw value visible but do not assert an out-of-range step index.
        label.step = None

    return Run(
        run_id=row.run_id,
        source="who_when",
        task=Task(question=row.question, reference_answer=row.reference_answer),
        agents=agents,
        steps=steps,
        label=label,
        meta=Meta(
            framework=SUBSET_FRAMEWORK.get(row.subset, ""),
            benchmark="",  # not stated by the dataset or 03; left blank rather than guessed
            group_id=group_id_for("who_when", row.question),
            subset=row.subset,
            split="testA",  # Who&When is test-only (DEC-002)
            label_route="mistake_step+1",
        ),
    )


def parse_who_when(
    *, directory: Path | None = None, limit: int | None = None
) -> Iterator[Run]:
    """Parse every Who&When row from both subsets."""
    for subset in WHO_WHEN_SUBSETS:
        for row in iter_who_when_rows(subset, directory=directory, limit=limit):
            yield parse_row(row)
