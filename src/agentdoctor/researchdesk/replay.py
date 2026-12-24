"""Prefix replay with the fault **kept active** (03 §3.4 step 4, 04 §4.3 step 2).

Two jobs, and the second is the one that is easy to get wrong.

**1. Replay a prefix exactly.** `replay_prefix` re-reads steps 1…t−1 from the stored trace. It
makes **no** model call over that prefix — `CachingClient.live_calls` stays at whatever it was —
so a replayed prefix is identical to the original by construction rather than by luck.

**2. Keep the fault active while re-running.** This is the trap 04 §4.3 names: if the injection
hook is switched off before the re-run, the "fix" arm and the "control" arm are both just clean
runs, every repair looks like a success, and the experiment measures nothing. `FaultHook` is
therefore **on by default** and stays on across a re-run; `replay_with_fault` asserts it fired when
the replayed range contains the injected step, and raises if it did not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentdoctor.researchdesk.app import AgentClient, is_correct
from agentdoctor.researchdesk.tools import Corpus, call_tool
from agentdoctor.researchdesk.trace import Step, Trace


class FaultInactive(RuntimeError):
    """The injected step was inside the replayed range and the hook did not fire."""


@dataclass
class FaultHook:
    """Re-applies the injected step every time the replay reaches it.

    **`active` defaults to True and nothing in this module turns it off.** A caller that wants a
    clean run asks for one explicitly (`active=False`), which makes "the fault was disabled" a
    visible argument at the call site instead of a default nobody notices.
    """

    step: int
    content: str
    active: bool = True
    fired: int = 0

    def apply(self, step: Step) -> Step:
        if not self.active or step.idx != self.step:
            return step
        self.fired += 1
        return Step(
            idx=step.idx,
            agent=step.agent,
            kind=step.kind,
            content=self.content,
            tool_name=step.tool_name,
            tool_args=step.tool_args,
            reasoning=step.reasoning,
        )


def hook_for(trace: Trace) -> FaultHook | None:
    """The hook that reproduces this trace's injection, or None for a clean trace."""
    if trace.injection is None:
        return None
    return FaultHook(step=trace.injection.step, content=trace.injection.injected_content)


def replay_prefix(trace: Trace, upto: int, hook: FaultHook | None = None) -> tuple[Step, ...]:
    """Steps 1…`upto` re-read from the trace, with the fault re-applied if it falls inside.

    `upto` is inclusive and 1-based. **No model call is made here** — that is what makes the
    replay exact, and `test_replay.py` pins it by asserting `live_calls` does not move.
    """
    if upto < 0 or upto > trace.n_steps:
        raise IndexError(f"cannot replay to step {upto} of a {trace.n_steps}-step trace")
    steps = trace.steps[:upto]
    return tuple(hook.apply(step) for step in steps) if hook else steps


@dataclass(frozen=True)
class ReplayResult:
    trace: Trace
    final_answer: str | None
    correct: bool
    live_calls: int
    fault_fired: int
    #: Steps that were re-read rather than re-generated. Reported so a reader can see how much of
    #: a "re-run" was actually a re-run.
    replayed: int = 0


@dataclass
class _Recorder:
    """Collects the steps a live continuation produces."""

    steps: list[Step] = field(default_factory=list)

    def add(self, step: Step) -> None:
        self.steps.append(step)


def replay_with_fault(
    trace: Trace,
    *,
    upto: int,
    corpus: Corpus,
    client: AgentClient,
    hook: FaultHook | None = None,
    continuation: tuple[Step, ...] | None = None,
) -> ReplayResult:
    """Replay 1…`upto`, then continue. The fault stays active for the whole thing.

    `continuation` lets a caller supply the steps a live run produced — which is how the tests
    drive this without a model and how a real run will hand back what the app generated. Tool
    results inside the continuation are **recomputed** against the corpus, so a continuation
    cannot smuggle in a result the tools would not have returned.
    """
    hook = hook if hook is not None else hook_for(trace)
    prefix = replay_prefix(trace, upto, hook)

    live_before = getattr(client, "live_calls", 0)
    steps: list[Step] = list(prefix)
    for step in continuation or ():
        placed = Step(
            idx=len(steps) + 1,
            agent=step.agent,
            kind=step.kind,
            content=step.content,
            tool_name=step.tool_name,
            tool_args=step.tool_args,
            reasoning=step.reasoning,
        )
        if placed.kind == "tool_result" and placed.tool_name:
            previous = next(
                (s for s in reversed(steps) if s.kind == "tool_call"), None
            )
            args = dict(previous.tool_args or {}) if previous else {}
            placed = Step(
                idx=placed.idx,
                agent=placed.agent,
                kind=placed.kind,
                content=call_tool(corpus, placed.tool_name, args),
                tool_name=placed.tool_name,
                tool_args=placed.tool_args,
                reasoning=placed.reasoning,
            )
        steps.append(hook.apply(placed) if hook else placed)

    if hook and hook.active and upto >= hook.step and hook.fired == 0:
        raise FaultInactive(
            f"step {hook.step} is inside the replayed prefix of {trace.run_id!r} but the fault "
            "hook never fired; the re-run would have been a clean run"
        )

    final = next(
        (
            s.content.split(":", 1)[1].strip()
            for s in reversed(steps)
            if s.kind == "message" and s.content.strip().upper().startswith("ANSWER:")
        ),
        None,
    )
    replayed_trace = trace.with_steps(tuple(steps), final_answer=final)
    return ReplayResult(
        trace=replayed_trace,
        final_answer=final,
        correct=is_correct(final, trace.reference_answer),
        live_calls=getattr(client, "live_calls", 0) - live_before,
        fault_fired=hook.fired if hook else 0,
        replayed=len(prefix),
    )
