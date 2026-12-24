"""The Fixer (04 §4.2) and the fixed guard menu it may choose from.

**DEC-027 is the contract this module exists to enforce: the Fixer never sees the fault type or
the injected-step metadata.** It is given a diagnosis — an agent and a step, the same output a
diagnoser produces — plus the steps and the tool specs, and nothing else. `build_input` constructs
that payload and `assert_blind` re-checks it, because "we were careful" is not a guarantee and the
leak would be invisible in the result: a Fixer told the fault type would score well for the wrong
reason.

**A patch is applied by code, not by the Fixer.** `target` is either an instruction appended to one
agent's system prompt, or one of a **fixed menu** of guards (04 §4.2). With a fixed menu a fix is
reproducible and cannot execute arbitrary behaviour; the Fixer picks from the menu, the code
switches the guard on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from agentdoctor.researchdesk.trace import AGENTS, Trace

#: 04 §4.2's fixed menu. A `tool_guard` patch must be exactly one of these strings.
GUARD_MENU: tuple[str, ...] = (
    "cross-check a fact with a second search",
    "re-read the source paragraph before answering",
    "the hand-off must quote the evidence sentence",
    "stop repeating identical searches",
)

#: 04 §4.2's output limits.
MAX_PATCH_CHARS = 800
MAX_RATIONALE_CHARS = 400

#: Keys that must never reach the Fixer. The first two are the fault itself; the rest are the
#: label, which would hand it the answer to the question it is being asked.
FORBIDDEN_KEYS: tuple[str, ...] = (
    "injection",
    "fault",
    "mode",
    "original_content",
    "injected_content",
    "admissibility",
    "label",
    "is_injected",
    "reference_answer",
)


class FixerLeak(AssertionError):
    """Fault metadata reached, or would have reached, the Fixer. Always a bug, never a warning."""


@dataclass(frozen=True)
class Diagnosis:
    """What a diagnoser produced. The Fixer works from this, not from the ground truth."""

    agent: str
    step: int
    failure_type: str | None = None
    rationale: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "step": self.step,
            "failure_type": self.failure_type,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class Patch:
    """04 §4.2's output schema, validated."""

    target: Literal["agent_prompt", "tool_guard"]
    agent: str
    patch_text: str
    rationale: str


class FixerClient(Protocol):
    def propose(self, payload: dict[str, Any]) -> dict[str, Any]: ...


def build_input(
    trace: Trace,
    diagnosis: Diagnosis,
    *,
    agent_system_prompt: str,
    tool_specs: str,
) -> dict[str, Any]:
    """04 §4.2's input, and nothing more.

    `trace.for_fixer()` already strips the label and the injection record; this re-checks the
    assembled payload, so a future field added to `for_fixer` cannot leak without failing here.
    """
    payload = {
        "diagnosis": diagnosis.as_payload(),
        "agent_system_prompt": agent_system_prompt,
        "tool_specs": tool_specs,
        "steps_text": "\n".join(f"{s.idx}. [{s.agent}] {s.content}" for s in trace.steps),
    }
    assert_blind(payload)
    return payload


def assert_blind(payload: dict[str, Any]) -> None:
    """Raise if any forbidden key appears anywhere in the payload, at any depth.

    Checked on the **serialised** form as well as the structure, because a fault type embedded in
    a string — "the F3 plan-drift step" — leaks just as effectively as a key called `fault`.
    """

    def walk(node: Any, path: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key.lower() in FORBIDDEN_KEYS:
                    raise FixerLeak(f"forbidden key {key!r} at {path or '<root>'}")
                walk(value, f"{path}.{key}")
        elif isinstance(node, (list, tuple)):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(payload)
    blob = json.dumps(payload, ensure_ascii=False)
    for marker in ("is_injected", "injected_content", '"fault"', "fault_type"):
        if marker in blob:
            raise FixerLeak(f"fault metadata {marker!r} found in the serialised payload")


def validate(patch: dict[str, Any]) -> Patch:
    """04 §4.2's schema, enforced. A `tool_guard` must come from the menu."""
    required = ("target", "agent", "patch_text", "rationale")
    missing = [key for key in required if key not in patch]
    if missing:
        raise ValueError(f"patch is missing {missing}")
    extra = set(patch) - set(required)
    if extra:
        raise ValueError(f"patch has additional properties {sorted(extra)}")
    target = patch["target"]
    if target not in ("agent_prompt", "tool_guard"):
        raise ValueError(f"target must be agent_prompt or tool_guard, got {target!r}")
    agent = patch["agent"]
    if agent not in AGENTS:
        raise ValueError(f"agent must be one of {AGENTS}, got {agent!r}")
    text, rationale = str(patch["patch_text"]), str(patch["rationale"])
    if len(text) > MAX_PATCH_CHARS:
        raise ValueError(f"patch_text is {len(text)} chars, over the {MAX_PATCH_CHARS} limit")
    if len(rationale) > MAX_RATIONALE_CHARS:
        raise ValueError(f"rationale is {len(rationale)} chars, over {MAX_RATIONALE_CHARS}")
    if target == "tool_guard" and text not in GUARD_MENU:
        raise ValueError(f"tool_guard must be one of the menu, got {text!r}")
    return Patch(target=target, agent=agent, patch_text=text, rationale=rationale)


def propose_fix(
    trace: Trace,
    diagnosis: Diagnosis,
    client: FixerClient,
    *,
    agent_system_prompt: str = "",
    tool_specs: str = "",
) -> Patch:
    """Ask for a patch and validate it. The blindness check runs before the client is called."""
    payload = build_input(
        trace, diagnosis, agent_system_prompt=agent_system_prompt, tool_specs=tool_specs
    )
    return validate(client.propose(payload))


def apply_patch(
    prompts: dict[str, str], guards: set[str], patch: Patch
) -> tuple[dict[str, str], set[str]]:
    """Apply a validated patch by code. Returns new prompt and guard state; inputs are unchanged."""
    new_prompts, new_guards = dict(prompts), set(guards)
    if patch.target == "agent_prompt":
        existing = new_prompts.get(patch.agent, "")
        new_prompts[patch.agent] = f"{existing}\n{patch.patch_text}".strip()
    else:
        new_guards.add(patch.patch_text)
    return new_prompts, new_guards
