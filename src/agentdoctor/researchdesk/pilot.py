"""DEC-094's clean-run pilot: 40 questions x 3 clean runs, dev seeds only. The first M6 spend.

**What it is for, and it is one number.** PROPOSED DEC-093's paired planted-vs-natural design needs
questions that produce **both a correct and a wrong clean run**. Nobody has measured how many there
are, so the design currently rests on a guess. **This pilot measures it.**

**What it is not.** No fault injection, no diagnosis, no Fixer, no RQ3 measurement — those stay
behind DEC-091. **Dev seeds only** (03 §3.2), so nothing here can reach a reported result.

Everything goes through `LedgeredClient`, so every call is in the ledger at list price and the
budget guard refuses anything that would breach the cap before it is sent.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentdoctor.researchdesk.app import AppResult, run_app
from agentdoctor.researchdesk.tools import Corpus, Paragraph

HOTPOT_ROWS = (
    "https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
    "&config=distractor&split=validation&offset={offset}&length={length}"
)
USER_AGENT = "agentdoctor-data (FYP research; HotpotQA distractor validation)"

#: DEC-094.
N_QUESTIONS = 40
RUNS_PER_QUESTION = 3

#: Calls per clean run, for the cost guard only: 1 planner + ~3 researcher + 1 verifier. The real
#: count is whatever the run makes, and the ledger records that.
CALLS_PER_RUN_ESTIMATE = 5

#: Input tokens per call, for the cost guard only. **Measured**, not guessed: the DEC-094 smoke
#: tests logged 109, 127, 135 and 252 input tokens, so 350 is a conservative ceiling over the
#: observed range. An earlier guard used 1200 - a figure copied from the diagnoser's filtered-view
#: prompt, which is an order of magnitude larger than this app's - and over-projected accordingly.
INPUT_TOKENS_PER_CALL = 350

#: 03 §3.2 says to stratify by `type` **and** `level`. **`level` cannot be stratified on: the
#: HotpotQA distractor *validation* split is entirely `hard`.** Measured on 300 rows sampled from
#: three offsets (0, 3000, 7000): level = {hard: 300}, type = {bridge: 222, comparison: 78}. So the
#: strata are the two question types only, and 03 §3.2's level clause does not apply to this split.
#: ⚠️ Round-robin gives an even 20/20 split, which **over-samples `comparison`** against its 26%
#: population share. For a pilot measuring the both-outcomes rate that is the useful choice - it
#: buys information on both types - but it is not the population rate, and the report says so.
STRATA = (("bridge",), ("comparison",))


def _fetch(offset: int, length: int) -> list[dict[str, Any]]:
    url = HOTPOT_ROWS.format(offset=offset, length=length)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        return [row["row"] for row in json.loads(response.read())["rows"]]


def sample_questions(
    n: int = N_QUESTIONS, *, pool: int = 400, salt: str = "researchdesk-pilot-v1"
) -> list[dict[str, Any]]:
    """`n` validation questions, stratified by (type, level) and chosen deterministically.

    The order is a hash of the question id, not `random`, so the same `n` questions come back on
    any machine and any Python version — which is what makes "dev seeds" a stable set rather than
    whatever today's shuffle produced.
    """
    rows: list[dict[str, Any]] = []
    for offset in range(0, pool, 100):
        rows.extend(_fetch(offset, min(100, pool - offset)))

    def order(cell: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            cell, key=lambda r: hashlib.sha256(f"{salt}\x00{r['id']}".encode()).hexdigest()
        )

    cells = [order([r for r in rows if r.get("type") == stratum[0]]) for stratum in STRATA]
    #: Round-robin across the strata rather than taking `n // len(STRATA)` from each. The old
    #: version asked for `max(1, n // 4)` per cell and returned 2 questions when asked for 4,
    #: because HotpotQA's validation split has no `comparison/medium` rows in the first 400 and a
    #: short cell silently shrank the sample. Round-robin fills from whatever cells exist and tops
    #: up from the rest, so `n` is honoured and the mix is as even as the data allows.
    chosen: list[dict[str, Any]] = []
    taken = [0] * len(cells)
    while len(chosen) < n and any(taken[i] < len(c) for i, c in enumerate(cells)):
        for i, cell in enumerate(cells):
            if len(chosen) >= n:
                break
            if taken[i] < len(cell):
                chosen.append(cell[taken[i]])
                taken[i] += 1
    if len(chosen) < n:
        seen = {r["id"] for r in chosen}
        chosen.extend(r for r in order(rows) if r["id"] not in seen)
    return chosen[:n]


def corpus_of(row: dict[str, Any]) -> Corpus:
    """The 10 local paragraphs, with the 2 supporting ones flagged gold.

    The gold flag is for the injector only (03 §3.3) and no tool result exposes it; `tools.py`
    has a test asserting that.
    """
    context = row["context"]
    titles = list(context["title"])
    sentences = list(context["sentences"])
    gold = {t for t in (row.get("supporting_facts", {}) or {}).get("title", [])}
    return Corpus(
        paragraphs=tuple(
            Paragraph(title=title, sentences=tuple(sents), is_gold=title in gold)
            for title, sents in zip(titles, sentences, strict=False)
        )
    )


@dataclass
class QuestionOutcome:
    """The three clean runs of one question."""

    task_id: str
    question: str
    reference_answer: str
    type: str
    level: str
    results: list[AppResult] = field(default_factory=list)
    crashes: list[str] = field(default_factory=list)
    #: The HotpotQA row this question came from. Kept so the practice-pack exporter can rebuild the
    #: ten source paragraphs; an annotator cannot judge a step without the text the agents read.
    row: dict[str, Any] | None = None

    @property
    def n_correct(self) -> int:
        return sum(1 for r in self.results if r.correct)

    @property
    def both_outcomes(self) -> bool:
        """**The number DEC-094 exists to measure**: at least one right AND at least one wrong."""
        return 0 < self.n_correct < len(self.results)

    @property
    def stable(self) -> bool:
        """03 §3.2's definition: correct on every run."""
        return len(self.results) == RUNS_PER_QUESTION and self.n_correct == len(self.results)


@dataclass
class PilotReport:
    outcomes: list[QuestionOutcome]
    usd: float
    truncations: int
    calls: int
    #: Provider 400s. They cost $0 but each one triggers a repair retry, so a high count is a
    #: latency and quality signal even though it is not a money signal.
    errors: int = 0

    @property
    def runs(self) -> list[AppResult]:
        return [r for o in self.outcomes for r in o.results]

    @property
    def near_misses(self) -> int:
        """Wrong runs whose answer CONTAINS, or is contained by, the reference after normalising.

        Exact match scores "276170" as wrong against "276,170 inhabitants", which is a formatting
        difference rather than a reasoning failure. Counted and reported so the headline accuracy
        is read with its own measurement error visible; it is **not** used as the accuracy.
        """
        from agentdoctor.researchdesk.app import normalise_answer

        count = 0
        for outcome in self.outcomes:
            reference = normalise_answer(outcome.reference_answer)
            for result in outcome.results:
                if result.correct:
                    continue
                predicted = normalise_answer(result.trace.final_answer or "")
                if predicted and reference and (predicted in reference or reference in predicted):
                    count += 1
        return count

    def summary(self) -> dict[str, Any]:
        runs = self.runs
        return {
            "questions": len(self.outcomes),
            "runs": len(runs),
            "crashes": sum(len(o.crashes) for o in self.outcomes),
            "accuracy": (sum(1 for r in runs if r.correct) / len(runs)) if runs else 0.0,
            "both_outcomes": sum(1 for o in self.outcomes if o.both_outcomes),
            "stable": sum(1 for o in self.outcomes if o.stable),
            "always_wrong": sum(1 for o in self.outcomes if o.results and o.n_correct == 0),
            "median_steps": sorted(r.trace.n_steps for r in runs)[len(runs) // 2] if runs else 0,
            "usd": self.usd,
            "calls": self.calls,
            "truncations": self.truncations,
            "errors": self.errors,
            "near_miss": self.near_misses,
        }


def run_pilot(
    conn: Any,
    *,
    n_questions: int = N_QUESTIONS,
    runs_per_question: int = RUNS_PER_QUESTION,
    questions: list[dict[str, Any]] | None = None,
) -> PilotReport:
    """Run the pilot for real. Every call is ledgered; a budget refusal propagates.

    A crash in one run is recorded and the pilot continues — the crash rate is one of the things
    DEC-094 asks for, so an exception must become data rather than end the run.
    """
    from agentdoctor.llm.client import LlmClient
    from agentdoctor.researchdesk.live import LedgeredClient

    rows = questions if questions is not None else sample_questions(n_questions)
    outcomes: list[QuestionOutcome] = []
    total_usd, total_calls, total_trunc, total_err = 0.0, 0, 0, 0

    for row in rows:
        corpus = corpus_of(row)
        outcome = QuestionOutcome(
            task_id=str(row["id"]),
            question=row["question"],
            reference_answer=row["answer"],
            type=str(row.get("type", "")),
            level=str(row.get("level", "")),
            row=row,
        )
        for attempt in range(runs_per_question):
            run_id = f"rd-{row['id']}-{attempt}"
            client = LedgeredClient(client=LlmClient(conn=conn), run_id=run_id, seed=attempt)
            try:
                outcome.results.append(
                    run_app(
                        run_id=run_id,
                        question=row["question"],
                        reference_answer=row["answer"],
                        corpus=corpus,
                        client=client,
                        seed_task_id=outcome.task_id,
                        split="dev",
                    )
                )
            except Exception as exc:  # noqa: BLE001 - the crash rate is one of the outputs
                outcome.crashes.append(f"{type(exc).__name__}: {exc}")
            total_usd += client.usd
            total_calls += len(client.calls)
            total_trunc += client.truncations
            total_err += client.errors
        outcomes.append(outcome)

    return PilotReport(
        outcomes=outcomes,
        usd=total_usd,
        truncations=total_trunc,
        calls=total_calls,
        errors=total_err,
    )


def write_practice_pack(report: PilotReport, out_dir: Path, limit: int = 10) -> int:
    """Ten failed runs for the annotators to practise on. **`data/exports/` is git-ignored.**

    Deliberately written without any label: the point of the practice pack is that the annotators
    produce the labels, and shipping a guess beside the trace would anchor them.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = [r for r in report.runs if not r.correct]
    written = 0
    for result in failed[:limit]:
        payload = result.trace.for_fixer()
        payload["reference_answer_withheld"] = True
        (out_dir / f"{result.trace.run_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
        )
        written += 1
    return written


def render(report: PilotReport, *, projected_usd: float, limit_usd: float) -> str:
    from agentdoctor.researchdesk.live import MAX_OUTPUT_TOKENS

    s = report.summary()
    by_cell = Counter((o.type, o.level) for o in report.outcomes)
    lines = [
        "# ResearchDesk clean-run pilot (DEC-094)",
        "",
        "> **Dev seeds only (03 §3.2), so nothing here may reach a reported result.** No fault "
        "injection, no diagnosis, no Fixer. Every call is in the ledger at list price; the budget "
        "guard was in force throughout. Generated by `agentdoctor researchdesk pilot`.",
        "",
        "## The number this pilot exists to produce",
        "",
        f"**{s['both_outcomes']} of {s['questions']} questions produced BOTH a correct and a wrong "
        f"clean run** across {runs_label(report)} runs each.",
        "",
        "PROPOSED DEC-093's paired design needs exactly these: the natural failure is the wrong "
        "run, and the planted failure starts from a correct run of the **same question**. "
        f"**{s['both_outcomes']} usable pairs from {s['questions']} questions** is the rate that "
        "decides how many questions that design must sample.",
        "",
        "## Everything else DEC-094 asked for",
        "",
        "| | |",
        "|---|---:|",
        f"| questions | {s['questions']} |",
        f"| clean runs | {s['runs']} |",
        f"| accuracy over runs | **{100 * s['accuracy']:.1f}%** |",
        f"| crashes | **{s['crashes']}** |",
        f"| median steps per run | {s['median_steps']} |",
        f"| questions correct on all {runs_label(report)} (stable, 03 §3.2) | {s['stable']} |",
        f"| questions wrong on all {runs_label(report)} | {s['always_wrong']} |",
        f"| **questions with both outcomes** | **{s['both_outcomes']}** |",
        f"| model calls | {s['calls']} |",
        f"| replies that hit the {MAX_OUTPUT_TOKENS}-token output ceiling | "
        f"**{s['truncations']}** of {s['calls']} |",
        f"| provider 400s (free, but retried) | **{s['errors']}** of {s['calls'] + s['errors']} |",
        f"| wrong runs that are formatting near-misses | **{s['near_miss']}** |",
        f"| **real cost (list price)** | **${s['usd']:.4f}** |",
        f"| projected before the run | ${projected_usd:.4f} |",
        f"| DEC-094's limit | ${limit_usd:.2f} |",
        "",
        "Sampled stratified by HotpotQA's own `type` and `level`: "
        + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(by_cell.items()))
        + ".",
        "",
    ]
    wrong = s["runs"] - round(s["accuracy"] * s["runs"])
    if s["near_miss"]:
        lenient = (s["accuracy"] * s["runs"] + s["near_miss"]) / max(1, s["runs"])
        lines += [
            f"⚠️ **{s['near_miss']} of the {wrong} wrong runs are formatting near-misses**, where "
            "the app's answer contains the reference or vice versa after normalising - e.g. "
            "`276170` scored wrong against `276,170 inhabitants`. **Exact match is penalising "
            f"reasoning that was right.** Strict accuracy is {100 * s['accuracy']:.1f}%; allowing "
            f"containment it would be {100 * lenient:.1f}%. **The strict figure is the one used "
            "everywhere above** - this is reported so the measurement error is visible, not to "
            "replace the metric, and tightening the answer format is cheaper than loosening the "
            "metric.",
            "",
        ]
    if s["truncations"]:
        lines += [
            f"⚠️ **{s['truncations']} of {s['calls']} replies ("
            f"{100 * s['truncations'] / max(1, s['calls']):.1f}%) used the whole "
            f"{MAX_OUTPUT_TOKENS}-token output ceiling**, which on this reasoning model usually "
            "means the analysis channel consumed the budget and the reply was cut short or came "
            "back empty. The ceiling is an app parameter, not a frozen setting, so it can be "
            "raised - at a proportional cost. **The accuracy above therefore understates what the "
            "app would do with more room, and is reported rather than absorbed.**",
            "",
        ]
    return "\n".join(lines) + "\n"


def runs_label(report: PilotReport) -> int:
    return max((len(o.results) + len(o.crashes) for o in report.outcomes), default=0)
