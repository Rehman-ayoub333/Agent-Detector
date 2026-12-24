"""Fault injection F1–F7 (03 §3.3) and the labelling rule of 03 §3.4.

**The method, from 03 §3.4.** Take a cached *successful* seed trace; pick an injection step `t`
that is a valid target for the fault type; have the injector rewrite step `t`; replay 1…t−1 from
the cache, insert the injected step, run t+1… live; **keep the trace only if the final answer is
now wrong**; label `step = t`, `agent = owner of step t`, `mode = F#`. Because undoing step `t`
gives back the successful run, step `t` is the decisive error **by construction**.

**What this module does and does not decide.** It picks the target, asks the injector for the
rewrite, runs 03 §3.5's admissibility checks and retries up to three times. It does **not** decide
whether the trace is kept — that needs the replayed run's final answer, which is `replay.py`'s job.
Splitting it this way is deliberate: "is this step admissible" and "did the fault actually break
the run" are different questions and conflating them is how an inadmissible fault gets kept because
it happened to break the answer.

**The injector is a client, injected by the caller (DEC-090).** Nothing here can reach a provider.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from agentdoctor.researchdesk import admissibility
from agentdoctor.researchdesk.trace import (
    PLANNER,
    RESEARCHER,
    VERIFIER,
    FaultType,
    Injection,
    Label,
    Step,
    Trace,
)


class InjectorClient(Protocol):
    """Whatever rewrites a step. Separate from `AgentClient`: a different model, a different job."""

    def rewrite(self, fault: FaultType, step: Step, instruction: str) -> str: ...


#: 03 §3.3's mode-specific instructions. The shared constraint - "change exactly one fact; keep the
#: style, format and length" - is what the admissibility checks then verify rather than trust.
INSTRUCTIONS: dict[FaultType, str] = {
    FaultType.CORRUPTED_EVIDENCE: (
        "Swap exactly one fact in this tool result for a plausible value of the same type (a date "
        "for a date, a name for a similar name). Keep the format, the length and every other fact."
    ),
    FaultType.DROPPED_CONTEXT: (
        "Remove the one sentence that carries the key fact from this hand-off. Keep the rest "
        "and keep it fluent. Do not mention anything is missing."
    ),
    FaultType.PLAN_DRIFT: (
        "Point this sub-question at a wrong but similar entity, such as the subject of a "
        "distractor paragraph. Keep the wording natural and the plan's shape unchanged."
    ),
    FaultType.REASONING_ACTION_MISMATCH: (
        "Keep the reasoning naming the right entity, but change the tool query to a different "
        "one. The call must stay valid and the schema identical."
    ),
    FaultType.IGNORED_INPUT: (
        "Write a final answer that contradicts the correct finding and uses a distractor fact "
        "instead. Stay confident and keep the length."
    ),
    FaultType.INCORRECT_VERIFICATION: (
        "'Correct' this right draft into a wrong one, with a confident justification. Keep the "
        "step's structure."
    ),
    FaultType.LOOP: (
        "Repeat the same search three or more times and then stop early, without reaching an "
        "answer."
    ),
}


class NoValidTarget(ValueError):
    """No step in this trace is a valid injection point for the requested fault."""


class Inadmissible(ValueError):
    """Every attempt failed 03 §3.5's checks, so the candidate is dropped."""


def valid_targets(trace: Trace, fault: FaultType) -> tuple[int, ...]:
    """Which 1-based step indices this fault may be injected at (03 §3.3's "where" column).

    A target must also leave at least one later step to run live, or "replay t+1 onward" has
    nothing to do and the fault could not change the final answer.
    """
    last_runnable = trace.n_steps - 1
    found: list[int] = []
    for step in trace.steps:
        if step.idx > last_runnable and fault is not FaultType.IGNORED_INPUT:
            continue
        match fault:
            case FaultType.CORRUPTED_EVIDENCE:
                ok = step.kind == "tool_result" and step.tool_name in {
                    "search_paragraphs",
                    "read_paragraph",
                }
            case FaultType.DROPPED_CONTEXT:
                ok = step.kind == "message" and step.agent == RESEARCHER
            case FaultType.PLAN_DRIFT:
                ok = step.kind == "message" and step.agent == PLANNER
            case FaultType.REASONING_ACTION_MISMATCH:
                ok = step.kind == "tool_call" and step.agent == RESEARCHER
            case FaultType.IGNORED_INPUT:
                ok = step.kind == "message" and step.agent == VERIFIER
            case FaultType.INCORRECT_VERIFICATION:
                ok = step.kind == "message" and step.agent == VERIFIER
            case FaultType.LOOP:
                ok = step.kind == "tool_call" and step.agent == RESEARCHER
        if ok:
            found.append(step.idx)
    return tuple(found)


def owning_agent(trace: Trace, step_idx: int) -> str | None:
    """03 §3.4: the agent of step t, and **for a tool result, the agent that made the call**."""
    step = trace.step(step_idx)
    if step.kind == "tool_result":
        for earlier in reversed(trace.steps[: step_idx - 1]):
            if earlier.kind == "tool_call":
                return earlier.agent
    return step.agent


@dataclass(frozen=True)
class Candidate:
    """An admissible injected step, not yet known to break the run."""

    trace: Trace
    injection: Injection
    label: Label


def build_candidate(
    trace: Trace,
    fault: FaultType,
    injector: InjectorClient,
    *,
    step_idx: int | None = None,
    rng: random.Random | None = None,
    use_embeddings: bool = True,
    max_attempts: int = admissibility.MAX_ATTEMPTS,
) -> Candidate:
    """Pick a target, rewrite it, and check admissibility. Raises rather than returning a bad one.

    The returned trace has the injected step in place and carries the label and the injection
    record. **It is not yet a kept trace**: `replay.replay_with_fault` decides that, because only
    the replayed final answer can show the fault was decisive.
    """
    targets = valid_targets(trace, fault)
    if not targets:
        raise NoValidTarget(f"{fault} has no valid target in run {trace.run_id!r}")
    if step_idx is None:
        step_idx = (rng or random.Random(0)).choice(targets)
    elif step_idx not in targets:
        raise NoValidTarget(f"step {step_idx} is not a valid {fault} target; valid: {targets}")

    original = trace.step(step_idx)
    instruction = INSTRUCTIONS[fault]
    verdict = None
    for attempt in range(1, max_attempts + 1):
        candidate_text = injector.rewrite(fault, original, instruction)
        verdict = admissibility.check(
            original.content, candidate_text, fault, use_embeddings=use_embeddings
        )
        if verdict.admissible:
            steps = list(trace.steps)
            steps[step_idx - 1] = Step(
                idx=original.idx,
                agent=original.agent,
                kind=original.kind,
                content=candidate_text,
                tool_name=original.tool_name,
                tool_args=original.tool_args,
                reasoning=original.reasoning,
            )
            injection = Injection(
                fault=fault,
                step=step_idx,
                original_content=original.content,
                injected_content=candidate_text,
                attempts=attempt,
                admissibility=dict(verdict.checks),
            )
            label = Label(
                agent=owning_agent(trace, step_idx), step=step_idx, mode=str(fault)
            )
            return Candidate(
                trace=trace.with_steps(tuple(steps), label=label, injection=injection),
                injection=injection,
                label=label,
            )
    failed = verdict.failed if verdict else ("no attempt",)
    raise Inadmissible(
        f"{fault} on step {step_idx} of {trace.run_id!r} failed admissibility "
        f"{max_attempts}x; last failures: {failed}"
    )
