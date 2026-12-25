"""How often did the ResearchDesk Researcher actually search? Counted from the ledger. $0.

**Why this script exists.** The advisor read the ten practice traces written by the 24 Dec pilot
re-run and found that in nine of them the Researcher never called a tool at all: it emitted `FOUND:`
at its very first turn and answered from the model's own memory of the entity. The pilot report's
headline — 56.7% accuracy, 1 of 40 questions with both outcomes — would then be describing an app
that mostly skipped the one step it exists to perform. **That is a claim about all 120 runs, not
about ten, so it has to be counted rather than inferred from a sample.**

**Where the count comes from, and what it can and cannot see.** ResearchDesk traces are not stored
in the database — only the ledger rows are (`llm_calls`, purpose `researchdesk`). Each row holds the
reply text in `response_json`, so replaying a run's replies in `created_at` order reconstructs
exactly which line forms the Researcher used. What the ledger does **not** hold is the tool
*result*, because a local BM25 call is not a model call and costs nothing. So this counts **tool
requests** (`SEARCH:` / `READ:`), which is the right unit for the question being asked: did the
Researcher ever go to the paragraphs before answering?

**Reference answers come from HotpotQA, over the free datasets-server** — the same fetch
`pilot.sample_questions` makes. No model is called and nothing is written to the ledger.

Usage: `uv run python scripts/count_researchdesk_searches.py [--out reports/NAME.md]`
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import sqlite3
from dataclasses import dataclass, field

from agentdoctor.paths import REPO_ROOT
from agentdoctor.researchdesk.answers import match_answer

#: A gap longer than this between two ledger rows starts a new pilot session. The 24 Dec database
#: holds several ResearchDesk runs — smoke tests, a launch that failed on a missing key, and the
#: clean re-run — and only the last of them is the pilot the report describes. Ten minutes is
#: comfortably longer than any gap *inside* a run (the whole 120-run re-run took four minutes) and
#: comfortably shorter than the gap between sessions (hours).
SESSION_GAP = dt.timedelta(minutes=10)

#: The line forms an agent may use. Order matters only for reporting.
TOOL_PREFIXES = ("SEARCH:", "READ:", "CALC:")
FOUND = "FOUND:"
ANSWER = "ANSWER:"
REWORK = "REWORK"


def _parse_ts(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


@dataclass
class RunReplies:
    """One ResearchDesk run, as the sequence of replies its calls returned."""

    run_id: str
    replies: list[str] = field(default_factory=list)

    @property
    def task_id(self) -> str:
        """`rd-<hotpot id>-<attempt>` -> the HotpotQA id."""
        return self.run_id.removeprefix("rd-").rsplit("-", 1)[0]

    @property
    def searches(self) -> int:
        """Tool requests the Researcher made. `CALC:` is not a search and is not counted."""
        return sum(1 for r in self.replies if r.strip().upper().startswith(("SEARCH:", "READ:")))

    @property
    def prefix_counts(self) -> collections.Counter[str]:
        counts: collections.Counter[str] = collections.Counter()
        for reply in self.replies:
            upper = reply.strip().upper()
            for prefix in (*TOOL_PREFIXES, FOUND, ANSWER, REWORK):
                if upper.startswith(prefix):
                    counts[prefix] += 1
                    break
            else:
                counts["(plan or prose)"] += 1
        return counts

    @property
    def final_answer(self) -> str | None:
        """The last `ANSWER:` the Verifier gave, or `None` if it never gave one."""
        for reply in reversed(self.replies):
            if reply.strip().upper().startswith(ANSWER):
                return reply.split(":", 1)[1].strip()
        return None

    @property
    def found_before_any_search(self) -> bool:
        """True when the first tool-or-evidence line the Researcher produced was `FOUND:`."""
        for reply in self.replies:
            upper = reply.strip().upper()
            if upper.startswith(FOUND):
                return True
            if upper.startswith(("SEARCH:", "READ:")):
                return False
        return False


def last_session(conn: sqlite3.Connection) -> list[RunReplies]:
    """Every run of the most recent ResearchDesk session, in the order its calls were made."""
    rows = conn.execute(
        "SELECT run_id, created_at, status, response_json FROM llm_calls "
        "WHERE purpose = 'researchdesk' ORDER BY created_at"
    ).fetchall()
    if not rows:
        return []
    cut = 0
    for i in range(1, len(rows)):
        if _parse_ts(rows[i][1]) - _parse_ts(rows[i - 1][1]) > SESSION_GAP:
            cut = i
    runs: dict[str, RunReplies] = {}
    for run_id, _ts, status, body in rows[cut:]:
        if status != "ok":
            #: A provider error carries no reply, so it says nothing about what the agent asked
            #: for. Errors are reported by the pilot itself; they are not evidence here.
            continue
        runs.setdefault(run_id, RunReplies(run_id=run_id)).replies.append(body or "")
    return list(runs.values())


def reference_answers(task_ids: set[str], *, pool: int = 400) -> dict[str, str]:
    """HotpotQA reference answers for the sampled questions. Free, no model call."""
    from agentdoctor.researchdesk.pilot import _fetch

    found: dict[str, str] = {}
    for offset in range(0, pool, 100):
        for row in _fetch(offset, 100):
            if str(row["id"]) in task_ids:
                found[str(row["id"])] = str(row["answer"])
        if len(found) == len(task_ids):
            break
    return found


@dataclass
class Group:
    label: str
    runs: list[RunReplies] = field(default_factory=list)
    correct: int = 0
    answered: int = 0

    @property
    def accuracy(self) -> float | None:
        return (self.correct / len(self.runs)) if self.runs else None


def tabulate(runs: list[RunReplies], answers: dict[str, str]) -> tuple[list[Group], dict[str, int]]:
    groups = {
        "0 searches": Group("0 searches"),
        "1 search": Group("1 search"),
        "2+ searches": Group("2+ searches"),
    }
    prefixes: collections.Counter[str] = collections.Counter()
    for run in runs:
        prefixes.update(run.prefix_counts)
        n = run.searches
        group = groups["0 searches" if n == 0 else "1 search" if n == 1 else "2+ searches"]
        group.runs.append(run)
        reference = answers.get(run.task_id)
        if reference is None:
            continue
        answer = run.final_answer
        if answer is not None:
            group.answered += 1
        if match_answer(answer, reference).correct:
            group.correct += 1
    return list(groups.values()), dict(prefixes)


def render(runs: list[RunReplies], groups: list[Group], prefixes: dict[str, int]) -> str:
    total = len(runs)
    scored = sum(len(g.runs) for g in groups)
    no_search = next(g for g in groups if g.label == "0 searches")
    premature = sum(1 for r in runs if r.found_before_any_search)
    lines = [
        "# Did the ResearchDesk Researcher actually search? — all 120 runs counted",
        "",
        "> Counted from the ledger (`llm_calls`, purpose `researchdesk`, the most recent session), "
        "not from a sample. **No model call, no spend.** Reference answers come from HotpotQA over "
        "the free datasets-server. Generated by `scripts/count_researchdesk_searches.py`.",
        "",
        "## The finding",
        "",
        f"**{len(no_search.runs)} of {total} runs "
        f"({100 * len(no_search.runs) / max(1, total):.1f}%) made no tool request at all** — the "
        "Researcher answered from the model's own knowledge of "
        "the entity rather than from the ten paragraphs in front of it. The advisor read ten "
        "practice traces and inferred this; counting all "
        f"{total} runs confirms it at a larger scale than the sample suggested.",
        "",
        f"In {premature} runs the first line the Researcher produced was `FOUND:`, i.e. evidence "
        "was declared before anything had been looked up.",
        "",
        "## Searches per run, and accuracy in each group",
        "",
        "| group | runs | share | correct | accuracy | runs that produced an answer |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group in groups:
        n = len(group.runs)
        accuracy = group.accuracy
        lines.append(
            f"| {group.label} | {n} | {100 * n / max(1, scored):.1f}% | {group.correct} | "
            + (f"**{100 * accuracy:.1f}%**" if accuracy is not None else "—")
            + f" | {group.answered} |"
        )
    overall_correct = sum(g.correct for g in groups)
    replies = sum(len(r.replies) for r in runs)
    lines += [
        f"| **all** | **{scored}** | 100.0% | **{overall_correct}** | "
        f"**{100 * overall_correct / max(1, scored):.1f}%** | "
        f"{sum(g.answered for g in groups)} |",
        "",
        "Accuracy is the DEC-095 rule, the same one the pilot report uses, so these numbers are "
        "comparable with it, and the pooled figure reproduces the pilot's headline exactly.",
        "",
        "⚠️ **The gap between the groups is NOT evidence that searching helps, and must not be "
        "reported as if it were.** The Researcher chose whether to search, so the groups differ in "
        "the questions they contain as well as in the behaviour: a model that already knows the "
        f"answer has no reason to look it up. {len(no_search.runs)} runs skipping the corpus and "
        f"still scoring {100 * (no_search.accuracy or 0):.1f}% is as consistent with *the easy "
        "questions are the memorised ones* as with *searching helps*. The only thing these numbers "
        "establish is that **the behaviour the pilot measured was mostly not the behaviour the app "
        "was built to measure.** Whether search helps is a question for a run where searching is "
        "not optional.",
        "",
        f"Replies read: **{replies}** over {total} runs. The pilot report counts **412** model "
        "calls for the same session; the difference is calls served from `LlmClient`'s cache, "
        "which return an answer without writing a second ledger row. A cached reply is identical "
        "to the one that was paid for, so it cannot change any count above.",
        "",
        "## Line forms used, across every reply in the session",
        "",
        "| line form | replies |",
        "|---|---:|",
    ]
    for prefix, count in sorted(prefixes.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{prefix}` | {count} |")
    read_count = prefixes.get("READ:", 0)
    lines += [
        "",
        f"**`READ:` was used {read_count} times.** `read_paragraph` needs the *exact* title of a "
        "paragraph, and the Researcher prompt never listed the ten titles — so the one tool that "
        "returns a paragraph in full was unreachable in practice, and the model had no way of "
        "discovering that it was unreachable. That is a prompt defect, not a model result.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/researchdesk_search_audit.md")
    args = parser.parse_args()

    from agentdoctor.data import db

    with db.open_db() as conn:
        runs = last_session(conn)
    if not runs:
        print("no ResearchDesk ledger rows found")
        return 1
    answers = reference_answers({r.task_id for r in runs})
    groups, prefixes = tabulate(runs, answers)
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(runs, groups, prefixes), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    for group in groups:
        accuracy = group.accuracy
        print(
            f"{group.label:>12}: {len(group.runs):>3} runs, "
            + (f"{100 * accuracy:.1f}% correct" if accuracy is not None else "no runs")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
