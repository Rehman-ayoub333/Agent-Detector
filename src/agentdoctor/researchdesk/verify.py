"""The re-run verifier (04 §4.3) and the RQ3 outcome it produces. Code, not an LLM.

04 §4.3's protocol, in order: replay the cached prefix to the **diagnosed** step − 1; **keep the
fault active**; fix arm = apply the patch and run 3×; control arm = no patch, 3× from the same
point; regression check = apply the patch to 2 clean seed tasks, 1 run each, and the fix must not
break them. Output per trace: `{fix_pass, control_pass, regressions}`.

**Two things here are the experiment rather than plumbing.**

* **The control is a plain resample, from the same point, with the same live fault.** That is the
  only comparison that separates a real repair from LLM sampling luck — the question
  arXiv:2608.25920 showed most repair work does not answer. A before/after rate would not.
* **The prefix is replayed to the *diagnosed* step minus 1, not the *true* one.** A wrong
  diagnosis therefore produces a re-run from the wrong place, and RQ3 measures the pipeline rather
  than an oracle. Using the true step would quietly hand the experiment the answer.

The success rule itself is DEC-091 and lives in `rq3.py`, so this module cannot be read as deciding
whether RQ3 passed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agentdoctor.researchdesk.fixer import Patch
from agentdoctor.researchdesk.replay import FaultHook, ReplayResult, hook_for
from agentdoctor.researchdesk.trace import Trace

#: 04 §4.3: three runs per arm, two clean seeds for the regression check.
RUNS_PER_ARM = 3
REGRESSION_SEEDS = 2

#: A run of the app from a replayed prefix. Returns whether the final answer was correct.
#: `patch` is None for the control arm. Supplied by the caller so this module makes no model call.
RunFn = Callable[[Trace, int, Patch | None, int], ReplayResult]


@dataclass(frozen=True)
class TraceOutcome:
    """04 §4.3's per-trace output, plus what it took to produce it."""

    run_id: str
    fault: str | None
    diagnosed_step: int
    fix_pass: int
    control_pass: int
    regressions: int
    #: Every arm run must have had the fault active. Recorded per run so a zero is visible.
    fault_fired: tuple[int, ...] = ()

    @property
    def fix_repaired(self) -> bool:
        """DEC-091's per-trace outcome: at least 2 of 3."""
        return self.fix_pass >= 2

    @property
    def control_repaired(self) -> bool:
        return self.control_pass >= 2


class FaultWasDisabled(RuntimeError):
    """An arm run completed without the fault firing. The comparison would be meaningless."""


def verify_trace(
    trace: Trace,
    patch: Patch,
    diagnosed_step: int,
    run: RunFn,
    *,
    clean_seeds: Sequence[Trace] = (),
    runs_per_arm: int = RUNS_PER_ARM,
) -> TraceOutcome:
    """Run both arms from the diagnosed step − 1 and count passes.

    Raises `FaultWasDisabled` if any arm run finishes without the injection hook firing, which is
    the failure mode 04 §4.3 warns about and the one that would silently invert the result.
    """
    if trace.injection is None:
        raise ValueError(f"{trace.run_id!r} carries no injection; there is nothing to verify")
    upto = max(diagnosed_step - 1, 0)

    fired: list[int] = []

    injected_step = trace.injection.step

    def arm(active_patch: Patch | None) -> int:
        passes = 0
        for attempt in range(runs_per_arm):
            result = run(trace, upto, active_patch, attempt)
            fired.append(result.fault_fired)
            #: The guard has to cover the **continuation**, not just the replayed prefix. 04 §4.3
            #: replays to the *diagnosed* step minus 1, which on a correct diagnosis stops one
            #: step BEFORE the injected one - so in the normal case the fault fires while the run
            #: continues, not while it replays. An earlier version of this check only looked at
            #: the prefix and therefore passed every real run without testing anything.
            reached = result.trace.n_steps >= injected_step
            if reached and result.fault_fired == 0:
                raise FaultWasDisabled(
                    f"{trace.run_id!r}: the run reached step {result.trace.n_steps} >= the "
                    f"injected step {injected_step} (replayed to {upto}) but the fault never "
                    f"fired on attempt {attempt}; this arm would be a clean run"
                )
            passes += int(result.correct)
        return passes

    fix_pass = arm(patch)
    control_pass = arm(None)

    regressions = 0
    for seed in list(clean_seeds)[:REGRESSION_SEEDS]:
        outcome = run(seed, seed.n_steps, patch, 0)
        regressions += int(not outcome.correct)

    return TraceOutcome(
        run_id=trace.run_id,
        fault=str(trace.injection.fault),
        diagnosed_step=diagnosed_step,
        fix_pass=fix_pass,
        control_pass=control_pass,
        regressions=regressions,
        fault_fired=tuple(fired),
    )


def clean_hook(trace: Trace) -> FaultHook | None:
    """A hook with the fault switched **off**, for the regression check only.

    Named and separate so that disabling the fault is always an explicit, greppable act. Nothing
    in the fix or control arm may use it.
    """
    hook = hook_for(trace)
    if hook is None:
        return None
    return FaultHook(step=hook.step, content=hook.content, active=False)
