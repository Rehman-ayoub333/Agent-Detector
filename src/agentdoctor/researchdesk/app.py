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
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from agentdoctor.researchdesk.answers import is_correct, normalise
from agentdoctor.researchdesk.tools import Corpus, call_tool, returned_evidence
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
#: match and scored 18 of its 73 answered runs wrong for their formatting rather than their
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


def _researcher_prompt(
    question: str,
    plan: str,
    history: Iterable[str],
    corpus: Corpus,
    nudge: str | None = None,
) -> str:
    """The Researcher's turn. **Every word that primes native tool-calling has been removed.**

    The first pilot logged **618 provider 400s against 493 successful calls** - more failures than
    successes - all of them `tool_use_failed: "Tool choice is none, but model called a tool"`. We
    send no `tools` and no `tool_choice` at all, so nothing in the request invites that: the
    **prompt** did. This version says *tool* nowhere, says *function* nowhere, and - this matters -
    **no longer says "do not call a function"**, because naming the behaviour is how the earlier
    version kept suggesting it. The four line forms are now one uniform shape, so there is no
    obvious gap for the model to fill with a format of its own.

    **The ten titles are listed, and that is a bug fix rather than a flourish.** `READ:` needs the
    *exact* title of a paragraph, and across the 120 runs of the 24 Dec pilot it was used **zero**
    times (`reports/researchdesk_search_audit.md`): the prompt asked for a title the model had
    never been shown and gave it no way of discovering one. The list makes the second tool
    reachable; it also tells the model, before it answers anything, that ten specific documents
    exist. **It does not say which are gold** — `Corpus.gold` is for the injector only.

    `nudge` is appended when the previous reply was refused. It goes in the prompt rather than in
    `history`, because `history` is the record of what the *agents* did and a refused reply is not
    a step (see `RejectedReply`). It also makes the retry a different prompt, so the cache returns
    a fresh answer instead of the refused one.
    """
    seen = "\n".join(history) or "(nothing yet)"
    titles = "\n".join(f"  {i + 1}. {p.title}" for i, p in enumerate(corpus.paragraphs))
    return (
        f"You are the {RESEARCHER}. Work only from the paragraphs stored in this document; "
        "there is no internet and nothing outside them.\n"
        "These are the paragraphs, by title:\n"
        f"{titles}\n"
        "Reply with exactly ONE line of plain text, starting with one of these four words:\n"
        "  SEARCH: <words to look for in the paragraphs>\n"
        "  READ: <one title, copied exactly from the list above>\n"
        "  CALC: <an arithmetic expression>\n"
        f"  FOUND: [<the title the evidence came from>] <one sentence for the {VERIFIER}>\n"
        "You may only say FOUND: after a SEARCH: or a READ: has returned a paragraph. Answering "
        "from your own knowledge of the subject is not an answer to this question.\n"
        "One line. No second line, no formatting, no JSON.\n"
        f"Question: {question}\nPlan:\n{plan}\nFound so far:\n{seen}"
        + (f"\n{nudge}" if nudge else "")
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


#: How many refused Researcher replies a run tolerates before it is abandoned. **Two re-asks, then
#: `NO-EVIDENCE`.** A third would turn one stubborn run into three paid calls for nothing, and a
#: run that has been told twice what the required shape is and still will not produce it is a
#: result rather than a transient.
MAX_FOUND_REJECTIONS = 2

#: `FOUND: [Some Title] the sentence`. The title is captured so the run records **which paragraph
#: the Researcher said it used**; it is never checked against the gold set, because requiring the
#: *right* paragraph would make the app refuse to be wrong, and a pilot whose failures have been
#: engineered out measures nothing.
_FOUND_WITH_TITLE = re.compile(r"^FOUND:\s*\[\s*(?P<title>[^\]]+?)\s*\]\s*(?P<evidence>.*)$", re.I)

#: Why a reply was sent back, and what the Researcher was told. Two reasons only, checked in this
#: order: a reply cannot be short of a citation if it has not looked at anything yet.
REJECT_NO_EVIDENCE = "no-evidence"
REJECT_NO_TITLE = "no-title"

NUDGES: dict[str, str] = {
    REJECT_NO_EVIDENCE: (
        "Your last reply was not accepted: no paragraph has been returned to you yet, so there is "
        "nothing you could have found. Send a SEARCH: or a READ: line now."
    ),
    REJECT_NO_TITLE: (
        "Your last reply was not accepted: it did not name the paragraph the evidence came from. "
        "Reply again in the form FOUND: [Title] <one sentence>, with the title in square brackets."
    ),
}


@dataclass(frozen=True)
class RejectedReply:
    """A Researcher reply the app refused, kept **outside** the trace.

    These are logged and reported, never numbered as steps. A refused reply is something the app
    did not let happen; recording it as step *n* would put a sentence into the trace that no later
    agent ever read, and an annotator asked which step caused the failure would be reading a step
    that was never in the run.
    """

    #: 1-based: the first refusal of this run, the second, and so on.
    attempt: int
    reason: str
    content: str


@dataclass(frozen=True)
class AppResult:
    trace: Trace
    correct: bool
    #: True when a turn could not be obtained at all. **Such a run is not a natural failure** and
    #: every count that describes agent behaviour must exclude it (DEC-095).
    technical_failure: bool = False
    #: True when a SEARCH: or READ: put a paragraph in front of the Researcher at least once.
    used_evidence: bool = False
    #: True when the run was abandoned because the Researcher would not look anything up. **This is
    #: app behaviour, not a harness fault**: the run stays in the accuracy denominator (it produced
    #: no answer, so it scores `NO-ANSWER`) and is counted separately on its own line.
    no_evidence: bool = False
    #: Every refused reply, in order. Reported; never shown as a step.
    rejected: tuple[RejectedReply, ...] = ()
    #: The paragraph titles the Researcher cited in its accepted `FOUND:` lines, as written — a
    #: title that does not exist is kept verbatim, because that is itself a finding.
    cited_titles: tuple[str, ...] = ()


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

    rejected: list[RejectedReply] = []
    cited: list[str] = []
    evidence_seen = False
    no_evidence = False

    plan = client.complete(PLANNER, _planner_prompt(question))
    add(PLANNER, "message", plan)
    if failed(plan):
        return _finish(run_id, question, reference_answer, steps, None, seed_task_id, split, broke)

    findings: list[str] = []
    rework_used = 0
    final_answer: str | None = None
    nudge: str | None = None

    while len(steps) < MAX_STEPS:
        reply = client.complete(
            RESEARCHER, _researcher_prompt(question, plan, history, corpus, nudge)
        )
        nudge = None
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
            evidence_seen = evidence_seen or returned_evidence(name, result)
            continue

        #: **The evidence gate.** A reply that is not a request for a paragraph is a claim to have
        #: found something, whether or not it carries the `FOUND:` label. Two things make such a
        #: claim unacceptable, checked in this order, and neither is about whether the claim is
        #: *true* — the app must stay able to be wrong:
        #:
        #: 1. nothing has been looked up yet, so there is no evidence to have found;
        #: 2. the claim does not say which paragraph it came from.
        #:
        #: A refused reply costs one call, is logged, and adds no step.
        reason = _reject_reason(reply, evidence_seen=evidence_seen)
        if reason is not None:
            if len(rejected) >= MAX_FOUND_REJECTIONS:
                no_evidence = True
                break
            rejected.append(RejectedReply(attempt=len(rejected) + 1, reason=reason, content=reply))
            nudge = NUDGES[reason]
            continue

        add(RESEARCHER, "message", reply)
        #: The accepted form is `FOUND: [Title] sentence`. The title travels to the Verifier with
        #: the sentence, because where the evidence came from is part of the evidence; the step
        #: itself keeps the reply exactly as written.
        match = _FOUND_WITH_TITLE.match(reply.strip())
        if match is None:  # pragma: no cover - `_reject_reason` has already guaranteed the shape
            raise AssertionError(f"accepted a finding without a title: {reply!r}")
        cited.append(match["title"])
        findings.append(f"[{match['title']}] {match['evidence']}".strip())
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
        run_id,
        question,
        reference_answer,
        steps,
        final_answer,
        seed_task_id,
        split,
        broke,
        used_evidence=evidence_seen,
        no_evidence=no_evidence,
        rejected=tuple(rejected),
        cited_titles=tuple(cited),
    )


def _reject_reason(reply: str, *, evidence_seen: bool) -> str | None:
    """Why this reply cannot be accepted as a finding, or `None` if it can.

    **Never looks at whether the evidence is correct**, and never compares the cited title against
    `Corpus.gold`. A run that cites the wrong paragraph is exactly the kind of natural failure the
    whole experiment is trying to collect.
    """
    if not evidence_seen:
        return REJECT_NO_EVIDENCE
    if _FOUND_WITH_TITLE.match(reply.strip()) is None:
        return REJECT_NO_TITLE
    return None


def _finish(
    run_id: str,
    question: str,
    reference_answer: str,
    steps: list[Step],
    final_answer: str | None,
    seed_task_id: str | None,
    split: str,
    technical_failure: bool,
    *,
    used_evidence: bool = False,
    no_evidence: bool = False,
    rejected: tuple[RejectedReply, ...] = (),
    cited_titles: tuple[str, ...] = (),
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
        used_evidence=used_evidence,
        no_evidence=no_evidence,
        rejected=rejected,
        cited_titles=cited_titles,
    )
