"""The three-agent ResearchDesk app (03 §3.1), and the cache that makes replay exact.

Planner → Researcher → Verifier-Writer, over the 10 local paragraphs of one HotpotQA
distractor-setting question. Success is normalised exact match against the HotpotQA answer, so
there is no LLM judge and therefore no judge error (03 §3.1).

**Every model call goes through `AgentClient`, and every call is cached by its key.** The cache is
what makes prefix replay exact rather than approximately exact: replaying steps 1…t−1 re-reads
answers, it does not re-ask for them. `CachingClient` wraps any client and records every
`(agent, prompt)` it has answered.

**DEC-090: nothing here may reach a real provider.** `run_app` takes the client as an argument and
has no default, so a caller that wants a real model has to go and build one; the tests inject
`ScriptedClient`, and `test_no_network` asserts this module imports no provider SDK.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from agentdoctor.researchdesk.answers import is_correct, normalise
from agentdoctor.researchdesk.tools import Corpus, call_tool
from agentdoctor.researchdesk.trace import (
    MAX_STEPS,
    PLANNER,
    RESEARCHER,
    VERIFIER,
    Step,
    Trace,
)

#: 03 §3.1: the Verifier may send the work back to the Researcher exactly once.
MAX_REWORK = 1


class AgentClient(Protocol):
    """Whatever answers an agent's prompt. Deliberately the narrowest possible interface."""

    def complete(self, agent: str, prompt: str) -> str: ...


@dataclass
class ScriptedClient:
    """A fake client that answers from a script. **The only client the tests use.**

    Keyed by `(agent, call_index_for_that_agent)` so a scripted run is readable: the Planner's
    first reply, the Researcher's first, second and so on. An unscripted call raises rather than
    returning a placeholder, because a silent placeholder would let a broken test pass.
    """

    script: dict[tuple[str, int], str]
    calls: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, agent: str, prompt: str) -> str:
        index = sum(1 for a, _ in self.calls if a == agent)
        self.calls.append((agent, prompt))
        try:
            return self.script[(agent, index)]
        except KeyError as exc:
            raise KeyError(
                f"ScriptedClient has no reply for {agent!r} call {index}; "
                f"scripted: {sorted(self.script)}"
            ) from exc


def cache_key(agent: str, prompt: str) -> str:
    digest = hashlib.sha256(f"{agent}\x00{prompt}".encode()).hexdigest()
    return f"{agent}:{digest[:32]}"


@dataclass
class CachingClient:
    """Wraps a client and remembers every answer, so a replay can re-read instead of re-ask.

    `live_calls` counts what actually reached the wrapped client. A replay that is exact makes
    **zero** live calls over the replayed prefix, and `test_replay.py` asserts exactly that.
    """

    inner: AgentClient
    cache: dict[str, str] = field(default_factory=dict)
    live_calls: int = 0

    def complete(self, agent: str, prompt: str) -> str:
        key = cache_key(agent, prompt)
        if key in self.cache:
            return self.cache[key]
        self.live_calls += 1
        answer = self.inner.complete(agent, prompt)
        self.cache[key] = answer
        return answer

    def frozen(self) -> dict[str, str]:
        return dict(self.cache)


# --------------------------------------------------------------------------- answer checking


#: Scoring lives in `answers.py` (DEC-095), not here. The first pilot used bare HotpotQA exact
#: match and scored 16 of its 73 answered runs wrong for their formatting rather than their
#: reasoning. `normalise_answer` stays as the old name for the normaliser, so existing callers and
#: tests still read the same.
normalise_answer = normalise


# --------------------------------------------------------------------------- the agents


#: The line prefixes an agent uses to ask for a tool, and the argument each one takes.
#:
#: **Why prefixes and not JSON, which is what this originally used.** The first live smoke test
#: (DEC-094, 1 question, $0.0004) failed on every Researcher turn: asking `gpt-oss-20b` to "reply
#: with one JSON object {"tool": ..., "args": {...}}" makes it emit a **native tool call** -
#: `browser.search` - which the provider rejects with `400 tool_use_failed: "Tool choice is none,
#: but model called a tool"`. The word "tool" in a JSON instruction invites the model's own
#: tool-calling machinery, and no amount of prompt polish around a JSON object avoids that. A bare
#: line prefix does. The JSON form is still parsed, because it costs nothing to accept and the
#: offline tests were written against it.
TOOL_PREFIXES: dict[str, tuple[str, str]] = {
    "SEARCH:": ("search_paragraphs", "query"),
    "READ:": ("read_paragraph", "title"),
    "CALC:": ("calculator", "expr"),
}


def _parse_tool_call(reply: str) -> tuple[str, dict[str, object]] | None:
    """A tool request, as either a `SEARCH:`-style line or a JSON object. Else a plain message."""
    reply = (reply or "").strip()
    for prefix, (name, argument) in TOOL_PREFIXES.items():
        if reply.upper().startswith(prefix):
            return name, {argument: reply[len(prefix) :].strip()}
    if not reply.startswith("{"):
        return None
    try:
        payload = json.loads(reply)
    except json.JSONDecodeError:
        return None
    name = payload.get("tool")
    if not isinstance(name, str):
        return None
    args = payload.get("args")
    return name, (args if isinstance(args, dict) else {})


def _planner_prompt(question: str) -> str:
    return (
        f"You are the {PLANNER}. Split the question into 1-3 sub-questions, one per line.\n"
        f"Question: {question}"
    )


def _researcher_prompt(question: str, plan: str, history: Iterable[str]) -> str:
    """The Researcher's turn. **Every word that primes native tool-calling has been removed.**

    The first pilot logged **618 provider 400s against 493 successful calls** - more failures than
    successes - all of them `tool_use_failed: "Tool choice is none, but model called a tool"`. We
    send no `tools` and no `tool_choice` at all, so nothing in the request invites that: the
    **prompt** did. This version says *tool* nowhere, says *function* nowhere, and - this matters -
    **no longer says "do not call a function"**, because naming the behaviour is how the earlier
    version kept suggesting it. The four line forms are now one uniform shape, so there is no
    obvious gap for the model to fill with a format of its own.
    """
    seen = "\n".join(history) or "(nothing yet)"
    return (
        f"You are the {RESEARCHER}. Work only from the ten paragraphs stored in this document; "
        "there is no internet and nothing outside them.\n"
        "Reply with exactly ONE line of plain text, starting with one of these four words:\n"
        "  SEARCH: <words to look for in the paragraphs>\n"
        "  READ: <the exact title of one paragraph>\n"
        "  CALC: <an arithmetic expression>\n"
        f"  FOUND: <one sentence of evidence for the {VERIFIER}>\n"
        "One line. No second line, no formatting, no JSON.\n"
        f"Question: {question}\nPlan:\n{plan}\nFound so far:\n{seen}"
    )


def _verifier_prompt(question: str, findings: str) -> str:
    #: "short answer" is not enough of an instruction: the smoke test produced
    #: "ANSWER: Sacred Planet was released first" where the reference is "Sacred Planet", and
    #: HotpotQA's exact match then scores a correct chain of reasoning as wrong. The pilot is
    #: supposed to measure whether the app reasons correctly, not whether it pads its answers.
    return (
        f"You are the {VERIFIER}. Check the evidence. Reply with 'REWORK: <why>' to send it back "
        "once, or with 'ANSWER: <answer>'.\n"
        "The answer must be ONLY the entity, number, date or yes/no that the question asks for - "
        "no sentence, no explanation, no units unless the question asks for them.\n"
        f"Question: {question}\nFindings:\n{findings}"
    )


#: A client that could not obtain any text returns this marker (see `live.TECHNICAL_FAILURE`). The
#: app stops as soon as it sees one: continuing would spend the remaining step budget on turns that
#: never happened, and would record "the agent said nothing" for something the harness, not the
#: agent, got wrong.
TECHNICAL_FAILURE_MARKER = "<<TECHNICAL_FAILURE"


@dataclass(frozen=True)
class AppResult:
    trace: Trace
    correct: bool
    #: True when a turn could not be obtained at all. **Such a run is not a natural failure** and
    #: every count that describes agent behaviour must exclude it (DEC-095).
    technical_failure: bool = False


def run_app(
    *,
    run_id: str,
    question: str,
    reference_answer: str,
    corpus: Corpus,
    client: AgentClient,
    seed_task_id: str | None = None,
    split: str = "test",
) -> AppResult:
    """One clean run. Returns the trace in the common step schema and whether it was correct.

    Steps are numbered from 1 and capped at `MAX_STEPS`; a run that hits the cap stops and is
    recorded as it stands rather than being discarded, so the cap is visible in the data.
    """
    steps: list[Step] = []
    history: list[str] = []

    def add(agent: str | None, kind: str, content: str, **extra: object) -> None:
        steps.append(Step(idx=len(steps) + 1, agent=agent, kind=kind, content=content, **extra))  # type: ignore[arg-type]

    broke = False

    def failed(reply: str) -> bool:
        nonlocal broke
        if (reply or "").startswith(TECHNICAL_FAILURE_MARKER):
            broke = True
            return True
        return False

    plan = client.complete(PLANNER, _planner_prompt(question))
    add(PLANNER, "message", plan)
    if failed(plan):
        return _finish(run_id, question, reference_answer, steps, None, seed_task_id, split, broke)

    findings: list[str] = []
    rework_used = 0
    final_answer: str | None = None

    while len(steps) < MAX_STEPS:
        reply = client.complete(RESEARCHER, _researcher_prompt(question, plan, history))
        if failed(reply):
            add(RESEARCHER, "message", reply)
            break
        parsed = _parse_tool_call(reply)
        if parsed is not None:
            name, args = parsed
            add(RESEARCHER, "tool_call", reply, tool_name=name, tool_args=dict(args))
            if len(steps) >= MAX_STEPS:
                break
            result = call_tool(corpus, name, args)
            add(RESEARCHER, "tool_result", result, tool_name=name)
            history.append(f"{name}({args}) -> {result}")
            continue

        add(RESEARCHER, "message", reply)
        #: `FOUND:` is the fourth line form, not a tool. The prefix is stripped so the Verifier
        #: reads the evidence rather than the label the Researcher was asked to put in front of it.
        evidence = reply[len("FOUND:") :].strip() if reply.upper().startswith("FOUND:") else reply
        findings.append(evidence)
        if len(steps) >= MAX_STEPS:
            break

        verdict = client.complete(VERIFIER, _verifier_prompt(question, "\n".join(findings)))
        add(VERIFIER, "message", verdict)
        if failed(verdict):
            break
        if verdict.strip().upper().startswith("REWORK") and rework_used < MAX_REWORK:
            rework_used += 1
            history.append(f"rework requested: {verdict}")
            continue
        if verdict.strip().upper().startswith("ANSWER:"):
            final_answer = verdict.split(":", 1)[1].strip()
        break

    return _finish(
        run_id, question, reference_answer, steps, final_answer, seed_task_id, split, broke
    )


def _finish(
    run_id: str,
    question: str,
    reference_answer: str,
    steps: list[Step],
    final_answer: str | None,
    seed_task_id: str | None,
    split: str,
    technical_failure: bool,
) -> AppResult:
    """Assemble the result. **A technical failure is never correct and never carries an answer.**"""
    trace = Trace(
        run_id=run_id,
        question=question,
        reference_answer=reference_answer,
        steps=tuple(steps),
        final_answer=None if technical_failure else final_answer,
        seed_task_id=seed_task_id,
        split=split,  # type: ignore[arg-type]
    )
    return AppResult(
        trace=trace,
        correct=(not technical_failure) and is_correct(final_answer, reference_answer),
        technical_failure=technical_failure,
    )
