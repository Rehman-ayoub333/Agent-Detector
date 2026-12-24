"""The ResearchDesk trace: steps, labels and the common schema of 03 §3.7.

A **step** is one agent message *or* one tool call together with its result, numbered from 1 — the
same granularity as the two published benchmarks this project scores, so a ResearchDesk trace can
be fed to the same parser and the same metrics without a second code path (03 §3.1).

**Why `Trace` carries `injection` separately from `label`.** The label is what a diagnoser is
scored against: an agent and a step. The injection record is *how the fault was made* — the fault
type, the original text, the admissibility verdicts. The Fixer must never see the second
(DEC-027), so they are different objects rather than two fields of one dict that a careless
`json.dumps` would leak together. `Trace.for_diagnosis()` returns the schema of 03 §3.7 and
**cannot** emit the injection record; `Trace.for_fixer()` strips the label as well.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Literal

StepKind = Literal["message", "tool_call", "tool_result"]

#: The three agents of 03 §3.1, in the order they act.
PLANNER = "Planner"
RESEARCHER = "Researcher"
VERIFIER = "Verifier-Writer"
AGENTS: tuple[str, ...] = (PLANNER, RESEARCHER, VERIFIER)

#: 03 §3.1: a run is capped at 14 steps. The cap is part of the trace shape, not a safety valve.
MAX_STEPS = 14


class FaultType(StrEnum):
    """03 §3.3. F1–F6 are designed to be hard; **F7 is the easy control**.

    The members are the labels that reach `Trace.label.mode`, so renaming one changes stored data.
    """

    CORRUPTED_EVIDENCE = "F1"
    DROPPED_CONTEXT = "F2"
    PLAN_DRIFT = "F3"
    REASONING_ACTION_MISMATCH = "F4"
    IGNORED_INPUT = "F5"
    INCORRECT_VERIFICATION = "F6"
    LOOP = "F7"


#: 04 §5's taxonomy, as 03 §3.3 maps our faults onto it. Used for the family label only.
FAULT_FAMILY: dict[FaultType, str] = {
    FaultType.CORRUPTED_EVIDENCE: "perception",
    FaultType.DROPPED_CONTEXT: "coordination",
    FaultType.PLAN_DRIFT: "planning",
    FaultType.REASONING_ACTION_MISMATCH: "action",
    FaultType.IGNORED_INPUT: "reasoning",
    FaultType.INCORRECT_VERIFICATION: "verification",
    FaultType.LOOP: "action",
}

#: The hard faults. F7 is excluded from the hardness target of 03 §3.5 by design.
HARD_FAULTS: tuple[FaultType, ...] = tuple(f for f in FaultType if f is not FaultType.LOOP)


@dataclass(frozen=True)
class Step:
    """One numbered step. `idx` is 1-based into this trace's own step list."""

    idx: int
    agent: str | None
    kind: StepKind
    content: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    reasoning: str | None = None

    def as_schema(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "agent": self.agent,
            "kind": self.kind,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "reasoning": self.reasoning,
        }


@dataclass(frozen=True)
class Label:
    """What a diagnoser is scored against (03 §3.4: step = t, agent = owner of step t)."""

    agent: str | None
    step: int | None
    mode: str | None = None

    def as_schema(self) -> dict[str, Any]:
        return {"agent": self.agent, "step": self.step, "mode": self.mode}


@dataclass(frozen=True)
class Injection:
    """How the fault was made. **Never shown to the Fixer or to a diagnoser (DEC-027).**"""

    fault: FaultType
    step: int
    original_content: str
    injected_content: str
    attempts: int = 1
    admissibility: dict[str, bool] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return FAULT_FAMILY[self.fault]


@dataclass(frozen=True)
class Trace:
    """A complete ResearchDesk run, clean or injected."""

    run_id: str
    question: str
    reference_answer: str
    steps: tuple[Step, ...]
    final_answer: str | None = None
    label: Label | None = None
    injection: Injection | None = None
    #: `dev` seeds build the Fixer and the injector prompts and never reach a reported number
    #: (03 §3.2). `test` seeds are the reported set. The split is by *task*, never by run.
    split: Literal["dev", "test"] = "test"
    seed_task_id: str | None = None

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def is_injected(self) -> bool:
        return self.injection is not None

    def step(self, idx: int) -> Step:
        """1-based lookup, so callers never have to remember the off-by-one."""
        return self.steps[idx - 1]

    def with_steps(self, steps: tuple[Step, ...], **changes: Any) -> Trace:
        return replace(self, steps=steps, **changes)

    # -- the two export views, which differ in exactly what they are allowed to carry ------------

    def for_diagnosis(self) -> dict[str, Any]:
        """03 §3.7's common schema. Carries the label; **never** the injection record."""
        return {
            "run_id": self.run_id,
            "source": "researchdesk",
            "task": {"question": self.question, "reference_answer": self.reference_answer},
            "agents": list(AGENTS),
            "steps": [s.as_schema() for s in self.steps],
            "label": (self.label or Label(None, None)).as_schema(),
        }

    def for_fixer(self) -> dict[str, Any]:
        """What 04 §4.2 lets the Fixer read: the steps and the task, and nothing else.

        **No label and no injection record (DEC-027).** The Fixer is given a diagnosis by its
        caller; it must not be able to read the ground truth it is supposed to be repairing
        blind, and it must not learn the fault type at all.
        """
        return {
            "run_id": self.run_id,
            "task": {"question": self.question},
            "agents": list(AGENTS),
            "steps": [s.as_schema() for s in self.steps],
        }

    def to_jsonl(self) -> str:
        return json.dumps(self.for_diagnosis(), ensure_ascii=False, sort_keys=True)
