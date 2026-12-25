"""The common step schema (03 §3.7), as pydantic models.

Every dataset is parsed into this shape, so the scorer, the Diagnoser prompt and the evaluation
code never touch a dataset-specific field. `reasoning` and `tool_args` are kept on purpose:
TelemetrySuffBench found that removing decision content drops origin-step accuracy to zero.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: `aftraj` is **training-only** (DEC-097). Its natural labels were written by an LLM ensemble with
#: no human verification, so a run carrying this source may train a scorer and may **never** score
#: one. Adding the value changes nothing frozen - `configs/frozen.yaml` covers prompts and settings,
#: not this module - and no stored run changes, because no stored run has this source.
#: `trajerrbench` is the third dataset (DEC-099): one agent with tools and a simulated user, so a
#: run from this source always has `label.agent is None` and is never multi-agent by DEC-021's
#: definition. Adding the value changes nothing frozen - `configs/frozen.yaml` covers prompts and
#: settings, not this module - and no stored run changes, because no stored run has this source.
Source = Literal["who_when", "who_when_pro", "researchdesk", "aftraj", "trajerrbench"]
StepKind = Literal["message", "tool_call", "tool_result"]
#: `third_cal` / `third_test` are DEC-099's two splits of the third dataset. They are deliberately
#: NOT called `routerfit` / `testA`: those names carry frozen Who&When results, and a query written
#: against one of them must never silently pick up 400 rows from another dataset.
Split = Literal[
    "train",
    "val",
    "test",
    "routerfit",
    "promptdev",
    "testA",
    "excluded",
    "third_cal",
    "third_test",
]

Family = Literal[
    "perception",
    "reasoning",
    "planning",
    "action",
    "verification",
    "coordination",
    "unknown",
]


class Task(BaseModel):
    """The question the agent system was asked."""

    model_config = ConfigDict(extra="forbid")

    question: str
    reference_answer: str | None = None


class Step(BaseModel):
    """One step: an agent message, a tool call, or a tool result. `idx` starts at 1."""

    model_config = ConfigDict(extra="forbid")

    idx: Annotated[int, Field(ge=1)]
    agent: str | None = None
    kind: StepKind = "message"
    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    reasoning: str | None = None


class Label(BaseModel):
    """The ground-truth attribution.

    `step` is 1-based in our schema. `step_valid` is False when the source label could not be
    resolved to a step in this run (DEC-053): 4 Who&When Pro rows whose `ground_truth.step` has no
    matching entry, and 3 Who&When Hand-Crafted rows whose `mistake_step` points past the end of
    their own history. Those runs are kept, but no system can score a step hit on them.
    """

    model_config = ConfigDict(extra="forbid")

    agent: str | None = None
    step: int | None = None
    mode: str | None = None
    family: Family = "unknown"
    step_valid: bool = True
    raw_step: str | None = None
    reason: str | None = None


class Diagnosis(BaseModel):
    """The Diagnoser's output (04 §4.1). Validated after every LLM call."""

    model_config = ConfigDict(extra="forbid")

    agent: str | None = None
    step: int | None = None
    failure_type: Family = "unknown"
    confidence: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    evidence_steps: Annotated[list[int], Field(max_length=3)] = Field(default_factory=list)
    explanation: Annotated[str, Field(max_length=400)] = ""
    abstain: bool = False

    def is_valid_for(self, n_steps: int) -> bool:
        """A step outside 1..n counts as invalid (04 §4.1 failure handling, point 3)."""
        if self.abstain:
            return True
        if self.step is None:
            return False
        return 1 <= self.step <= n_steps


# The same contract as a JSON schema, for Groq strict mode and Gemini `response_schema`.
# Kept beside the pydantic model on purpose, so the two cannot drift apart unnoticed; the test
# suite asserts they agree.
DIAGNOSER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "agent",
        "step",
        "failure_type",
        "confidence",
        "evidence_steps",
        "explanation",
        "abstain",
    ],
    "properties": {
        "agent": {"type": ["string", "null"]},
        "step": {"type": ["integer", "null"]},
        "failure_type": {
            "type": "string",
            "enum": [
                "perception",
                "reasoning",
                "planning",
                "action",
                "verification",
                "coordination",
                "unknown",
            ],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence_steps": {"type": "array", "items": {"type": "integer"}, "maxItems": 3},
        "explanation": {"type": "string", "maxLength": 400},
        "abstain": {"type": "boolean"},
    },
}


class Meta(BaseModel):
    """Where the run came from and which split it belongs to."""

    model_config = ConfigDict(extra="forbid")

    framework: str = ""
    benchmark: str = ""
    group_id: str = ""
    subset: str | None = None
    split: Split | None = None
    excluded_reason: str | None = None
    label_route: str | None = None


class Run(BaseModel):
    """One failed run, parsed into the common schema."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    source: Source
    task: Task
    agents: list[str] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    label: Label = Field(default_factory=Label)
    meta: Meta = Field(default_factory=Meta)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def n_agents(self) -> int:
        return len(self.agents)

    @property
    def is_multi_agent(self) -> bool:
        """Follows DEC-021: a labelled agent is what makes a run multi-agent for our metrics."""
        return self.label.agent is not None

    def step_at(self, idx: int) -> Step | None:
        """The step with 1-based index `idx`, or None."""
        if 1 <= idx <= len(self.steps):
            return self.steps[idx - 1]
        return None

    @model_validator(mode="after")
    def _check_invariants(self) -> Run:
        expected = list(range(1, len(self.steps) + 1))
        if [step.idx for step in self.steps] != expected:
            raise ValueError(f"{self.run_id}: step idx must be 1..n with no gaps")

        if (
            self.label.step_valid
            and self.label.step is not None
            and not 1 <= self.label.step <= len(self.steps)
        ):
            raise ValueError(
                f"{self.run_id}: label step {self.label.step} outside 1..{len(self.steps)}; "
                "set step_valid=False instead (DEC-053)"
            )

        if self.label.agent is not None and self.agents:
            known = {agent.casefold() for agent in self.agents}
            if self.label.agent.casefold() not in known:
                raise ValueError(
                    f"{self.run_id}: label agent {self.label.agent!r} is not in {self.agents}"
                )
        return self
