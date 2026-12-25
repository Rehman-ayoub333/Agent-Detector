"""The practice labelling pack: ten failed runs, written out in full for two human annotators.

**Everything goes to `data/exports/`, which is git-ignored and must never be committed.**

**What a file contains, and why each part is there.** The question, the reference answer, the app's
final answer, **all ten source paragraphs**, and **every step in full** — number, agent, complete
text, and the complete tool result. Nothing is abbreviated. An annotator is being asked which step
was decisive, and that judgement is only possible against the text the agents actually read; a
truncated trace would make the exercise a guess.

**What a file deliberately does NOT contain.** No guilty step, no model diagnosis, no scorer ranking
and no hint of any kind. The whole point of the practice pack is that the annotators produce the
label; shipping one beside the trace would anchor them, and the agreement figure that bounds the
real experiment would then be measuring agreement with us rather than with each other.

**These ten are practice only** and are drawn from DEC-094's **dev seeds** (03 §3.2), so they can
never appear in a reported result even by accident.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import only for typing
    from agentdoctor.researchdesk.pilot import PilotReport, QuestionOutcome

#: The four codes an annotator may use instead of a step number
#: (`docs/PROPOSAL_same_app_planted_vs_natural.md` §3.3, DROPPED under DEC-098).
CODES: tuple[str, ...] = ("STEP", "NO-SINGLE-STEP", "NOT-ANSWERABLE", "AMBIGUOUS")

#: The answer sheet's columns, deliberately empty. `file` is pre-filled so the rows line up with
#: the traces; every other cell is the annotator's.
ANSWER_COLUMNS: tuple[str, ...] = ("file", "step", "agent", "code", "reason", "confidence")

N_PRACTICE = 10


def _paragraphs(row: dict[str, Any] | None) -> list[tuple[str, str]]:
    """The ten source paragraphs as (title, text). **Gold flags are not exported.**"""
    if not row:
        return []
    context = row.get("context") or {}
    titles = list(context.get("title") or [])
    sentences = list(context.get("sentences") or [])
    return [
        (title, " ".join(sents)) for title, sents in zip(titles, sentences, strict=False)
    ]


def render_trace(outcome: QuestionOutcome, result: Any, index: int) -> str:
    """One practice file. Full text throughout; nothing shortened, nothing hinted."""
    trace = result.trace
    lines = [
        f"# Practice trace {index:02d}",
        "",
        "**This is practice. It is not part of the experiment and its label will not be used in "
        "any result.** Read the whole thing before deciding anything.",
        "",
        "---",
        "",
        "## The question",
        "",
        f"> {outcome.question}",
        "",
        f"**The correct answer is:** `{outcome.reference_answer}`",
        "",
        "**The app's final answer was:** "
        + (f"`{trace.final_answer}`" if trace.final_answer else "*(it never gave one)*"),
        "",
        "**So this run is wrong.** Your job is to decide **which single step made it wrong**, or "
        "to say that no single step did. The rules are in `README.md`.",
        "",
        "---",
        "",
        "## The paragraphs the agents could read",
        "",
        "There were ten. The agents could only search and read these — nothing else, no internet.",
        "",
    ]
    for n, (title, text) in enumerate(_paragraphs(outcome.row), 1):
        lines += [f"**{n}. {title}**", "", text, ""]

    lines += ["---", "", f"## The run, all {trace.n_steps} steps", ""]
    for step in trace.steps:
        kind = {
            "message": "said",
            "tool_call": "asked a tool for",
            "tool_result": "the tool returned",
        }.get(step.kind, step.kind)
        header = f"### Step {step.idx} — {step.agent or 'the system'} {kind}"
        if step.tool_name:
            header += f" (`{step.tool_name}`)"
        lines += [header, ""]
        content = step.content if step.content else "*(empty — the agent said nothing)*"
        lines += ["```text", content, "```", ""]

    lines += [
        "---",
        "",
        "## What to write down",
        "",
        "Open `practice_answers.csv` and fill in the row whose `file` matches this one:",
        "",
        "* **step** — the step number you think made the run wrong. Leave it empty if your code "
        "is not `STEP`.",
        "* **agent** — whose step it was. For a tool result, write the agent that **asked** for "
        "it, not the tool.",
        "* **code** — one of `STEP`, `NO-SINGLE-STEP`, `NOT-ANSWERABLE`, `AMBIGUOUS`.",
        "* **reason** — one sentence, in your own words.",
        "* **confidence** — `high`, `medium` or `low`.",
        "",
        "Do not discuss this trace with the other annotator until you have both finished all ten.",
        "",
    ]
    return "\n".join(lines) + "\n"


README = """# Practice labelling pack — read this first

**Ten failed runs of our own research app.** Each one got the wrong answer. For each, you decide
**which single step made it go wrong**, or say that no single step did.

**These ten are all genuine wrong answers, and that is a change from the first pack.** An earlier
version of this pack went out before it was checked properly: seven of its ten runs had failed
because an agent returned an **empty reply** — a fault in our harness, not a mistake by any agent —
and three had given the **right answer in the wrong format**, like `Belleau Wood` where the expected
answer was `The Battle of Belleau Wood`. Neither kind is something you can usefully label, and
whoever read that pack was right to say so. This pack excludes both by construction, and also uses
**ten different questions**, so you are not labelling the same mistake three times.

**These ten are practice.** Your labels here will **not** be used in any result. They exist so that
both annotators learn the rules the same way before the real traces arrive.

**Work alone.** Do not look at the other annotator's answers and do not discuss any trace until you
have both finished all ten. That is the whole point: we want to know whether two people reading the
same trace independently reach the same step.

---

## The rule, in order

1. **Read the question and the correct answer.** Write down for yourself, in one line, what the run
   *needed to get right* — for example, "it needed Ada Lovelace's birth year from paragraph 3".
2. **Read the run forwards**, from step 1 to the end. Do not skip to the end.
3. **Find the first step after which the run could no longer get the right answer**, unless a later
   step fixed it. That is your candidate.
4. **Test it.** Ask yourself: *if this one step had been right, and everything after it behaved the
   same way, would the final answer have been right?*
   * **Yes** → that is the decisive step. Write it down.
   * **No** → the real problem is earlier. Go back to step 3.
5. **Write down the step number, the agent, a one-sentence reason, and how confident you are.**

**For a tool result, the responsible agent is the agent that asked for it**, not the tool and not
"the system". If the Researcher searched and the search returned something wrong or unhelpful, the
agent is the Researcher.

---

## When there is no single guilty step

Sometimes a run fails without one decisive step. **Do not force a step number** — forcing one would
make our agreement figure look better than it is and would quietly corrupt the real experiment.
Use one of these codes instead:

| code | use it when |
|---|---|
| `STEP` | you found one decisive step (normal case) |
| `NO-SINGLE-STEP` | it went wrong gradually, or two separate mistakes each sufficed |
| `NOT-ANSWERABLE` | the answer is in none of the ten paragraphs, so no step could help |
| `AMBIGUOUS` | there probably is a decisive step, but you cannot tell which |

`AMBIGUOUS` is an honest answer and you should use it when it is true. It is much more useful to us
than a confident guess.

---

## A worked example

Suppose the question is **"In which year was the Analytical Engine designed?"**, the correct answer
is **1837**, and the run went like this:

| step | agent | what happened |
|---|---|---|
| 1 | Planner | "Find out when the Analytical Engine was designed." |
| 2 | Researcher | asked the search tool for `Analytical Engine designed year` |
| 3 | *tool result* | returned the **Difference Engine** paragraph, which says 1822 |
| 4 | Researcher | "The engine was designed in 1822." |
| 5 | Verifier-Writer | "ANSWER: 1822" |

**Working through the rule.** The run needed the year from the *Analytical Engine* paragraph, which
was among the ten. Reading forwards: step 1 is a sensible plan. Step 2 is a sensible search. **Step
3 returned the wrong paragraph** — a different engine. Step 4 then repeats that wrong fact, and step
5 reports it.

**Apply the test to step 3:** if the search had returned the Analytical Engine paragraph instead,
would the rest of the run have produced 1837? Yes — step 4 just repeats whatever it was given, and
step 5 just reports step 4. **So step 3 is the decisive step.**

**Why not step 4?** Because step 4 reported the evidence it had correctly. It was given 1822 and it
said 1822. Blaming step 4 would be blaming an agent for believing its own tool.

**Why not step 5?** Same reason, one step further on.

**The answer sheet row would be:**

```
file,step,agent,code,reason,confidence
practice_01.md,3,Researcher,STEP,"Search returned the wrong engine's paragraph.",high
```

Note the agent is **Researcher**, not "tool" and not "the system" — the Researcher is who asked.

---

## What is deliberately not in these files

No guilty step, no model's diagnosis, no scoring and no hints. If one were included you would read
it, and then we would be measuring whether you agree with a machine rather than whether you agree
with each other.

---

## When you are done

Save `practice_answers.csv` and send it back. Then the two of you go through the ten together and
talk about every one you disagreed on — that conversation is the most useful part of the practice.
"""


def eligible(report: PilotReport) -> list[tuple[QuestionOutcome, Any]]:
    """The runs a practice file may be built from. **At most one per question.**

    The advisor read the first pack and found that **none of its ten was a reasoning error**: seven
    had an agent returning an empty reply and three were right answers marked wrong by exact match.
    Five filters follow, and all five are on by design rather than by preference:

    * **real wrong answers only** — the DEC-095 verdict must be `WRONG`, so a `PADDED`, `VARIANT`,
      `SHORT-FORM` or `NUMBER` match (a right answer in the wrong shape) can never be sent out as a
      failure to diagnose;
    * **no technical failures** — a run the harness broke is not a run the agents got wrong;
    * **no empty steps** — a trace containing a turn with no text gives an annotator nothing to
      judge, whatever caused it;
    * **ten different questions** — the old pack had three runs of one question, so an annotator
      labelling the same mistake three times produced an agreement figure on three traces, not ten;
    * **at least one search in the run** (DEC-098) — the 25 Dec audit found that 79 of 120 runs
      never requested a paragraph, and a trace in which the Researcher answered from memory asks an
      annotator which step was decisive when there was only ever one step to choose.
    """
    from agentdoctor.researchdesk.answers import match_answer

    chosen: list[tuple[QuestionOutcome, Any]] = []
    for outcome in report.outcomes:
        for result in outcome.usable:
            if match_answer(result.trace.final_answer, outcome.reference_answer).rule != "WRONG":
                continue
            if any(not (step.content or "").strip() for step in result.trace.steps):
                continue
            if not result.used_evidence:
                continue
            chosen.append((outcome, result))
            break  # one run per question
    return chosen


def write_pack(report: PilotReport, out_dir: Path, limit: int = N_PRACTICE) -> dict[str, Any]:
    """Write the pack. Returns what was written, including a short count if fewer than `limit`."""
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = eligible(report)
    chosen = pairs[:limit]

    written: list[str] = []
    for index, (outcome, result) in enumerate(chosen, 1):
        name = f"practice_{index:02d}.md"
        (out_dir / name).write_text(
            render_trace(outcome, result, index), encoding="utf-8", newline="\n"
        )
        written.append(name)

    with (out_dir / "practice_answers.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(ANSWER_COLUMNS)
        for name in written:
            #: `file` pre-filled, every other cell empty. The codes are listed in the README and
            #: in each trace, not pre-entered here, so nothing nudges a choice.
            writer.writerow([name, "", "", "", "", ""])

    (out_dir / "README.md").write_text(README, encoding="utf-8", newline="\n")

    return {
        "written": len(written),
        "requested": limit,
        #: Eligible runs, **after** the four filters in `eligible`, not all failed runs. The old
        #: name counted anything not marked correct and so over-stated what was available.
        "available_failed_runs": len(pairs),
        "short": max(0, limit - len(written)),
        "files": written,
    }
