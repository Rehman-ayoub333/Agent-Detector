"""The ResearchDesk clean-run pilot: 40 questions x N clean runs, dev seeds only.

Three runs of it exist. **DEC-094** at 3 runs per question and temperature 0; **DEC-095** the same
after two harness faults were fixed; **DEC-098** at 5 runs and temperature 0.7, with its five
go/no-go limits fixed in `go_no_go` below before it ran.

**What it is for, and it is one number.** The same-app planted-vs-natural design needed questions
that produce **both a correct and a wrong clean run**, and this pilot measured how many there are:
4 of 40, then 1 of 40 at temperature 0, then **18 of 40 at temperature 0.7**.
⛔ **That design is now DROPPED** (`docs/PROPOSAL_same_app_planted_vs_natural.md`, DEC-098): the
pair supply was solved and the technical-failure limit was not.

**What it is not.** No fault injection, no diagnosis, no Fixer, no RQ3 measurement — those stay
behind DEC-091. **Dev seeds only** (03 §3.2), so nothing here can reach a reported result.

Everything goes through `LedgeredClient`, so every call is in the ledger at list price and the
budget guard refuses anything that would breach the cap before it is sent.

⚠️ **RE-RUNNING IS NOT FREE AND NOT IDEMPOTENT, and on 25 Dec 2026 that cost a number.** Answers are
cached, so a second pass over the same questions is almost entirely cache hits — but a **provider
refusal is never cached**, so a second pass necessarily re-attempts exactly the calls that failed,
and some of them succeed. Regenerating DEC-098's report to fix two presentation bugs moved its
technical-failure count from 29 of 200 to 22 of 200 and spent $0.0028 more. **The verdict did not
change, which is the only reason it was recorded as a note rather than treated as a second trial.**
If a report needs regenerating after a run with refusals in it, say so in the report: a count that
drifts downward every time it is recomputed is indistinguishable from one that was fished for.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentdoctor.researchdesk.app import (
    REJECT_NO_EVIDENCE,
    REJECT_NO_TITLE,
    AppResult,
    run_app,
)
from agentdoctor.researchdesk.tools import Corpus, Paragraph

HOTPOT_ROWS = (
    "https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
    "&config=distractor&split=validation&offset={offset}&length={length}"
)
USER_AGENT = "agentdoctor-data (FYP research; HotpotQA distractor validation)"

#: DEC-094.
N_QUESTIONS = 40
RUNS_PER_QUESTION = 3

#: Calls per clean run, for the cost guard only. **Raised from 5 when the evidence gate landed**,
#: because a refused reply is a paid call that produces no step: 1 planner + 2 refusals + 1 search
#: + 1 finding + 1 verifier + 1 rework round = 8. The 24 Dec pilot averaged 3.4 calls a run, so
#: this is a ceiling and not an estimate — which is what a guard is for. The real count is whatever
#: the run makes, and the ledger records that.
CALLS_PER_RUN_ESTIMATE = 8


#: Output tokens per call for the cost guard: the ceiling **plus the DEC-095 retry**. Without the
#: retry term the guard projected $0.3813 for a run whose true worst case — every call empty once
#: and retried at 3200 tokens — is $1.11, which is over DEC-095's $0.60 limit. A guard that can be
#: beaten by the retry it was written alongside is not a guard.
def output_tokens_per_call() -> int:
    from agentdoctor.researchdesk.live import MAX_OUTPUT_TOKENS, RETRY_OUTPUT_TOKENS

    return MAX_OUTPUT_TOKENS + RETRY_OUTPUT_TOKENS


#: Input tokens per call, for the cost guard only. **Measured over the 409 ledgered calls of the
#: 24 Dec pilot**: median 193, 95th percentile 619, **max 901** — so the earlier 350, set from four
#: smoke-test calls, was below the observed maximum and under-projected every run that searched.
#: 1500 covers the measured maximum plus the two things that push it up: the ten paragraph titles
#: now listed in the Researcher prompt, and a history that always contains at least one search
#: result because the evidence gate requires one.
INPUT_TOKENS_PER_CALL = 1500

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
    #: How many clean runs this question was asked for. **Not the module constant.** `stable` used
    #: to compare `len(usable)` against `RUNS_PER_QUESTION`, which is 3; DEC-098's trial asks for
    #: five, so a question with five good runs was scored unstable and one with exactly two
    #: technical failures and three correct runs was scored stable. It is on the outcome rather
    #: than read from the report so one question's count cannot be answered by another's.
    runs_requested: int = RUNS_PER_QUESTION

    @property
    def usable(self) -> list[AppResult]:
        """Runs that describe what the agents did. **Technical failures are not among them.**

        A run where the harness could not obtain an agent turn at all (DEC-095) is excluded from
        every count below. Counting it as a wrong answer would attribute a harness fault to the
        app, which is the error the first pilot made 49 times.
        """
        return [r for r in self.results if not r.technical_failure]

    @property
    def technical_failures(self) -> int:
        return len(self.results) - len(self.usable)

    @property
    def no_evidence(self) -> int:
        """Usable runs abandoned because the Researcher would not look anything up.

        **Counted, not excluded.** Unlike a technical failure this is the app's own behaviour, so
        removing it from the denominator would hide the exact thing the evidence gate was added to
        expose. These runs produce no answer and therefore score `NO-ANSWER`.
        """
        return sum(1 for r in self.usable if r.no_evidence)

    @property
    def n_correct(self) -> int:
        return sum(1 for r in self.usable if r.correct)

    @property
    def both_outcomes(self) -> bool:
        """**The number DEC-094 exists to measure**: at least one right AND at least one wrong.

        Over usable runs only, so a question does not qualify on the strength of a run that broke.
        """
        return 0 < self.n_correct < len(self.usable)

    @property
    def stable(self) -> bool:
        """03 §3.2's definition: correct on every run — and every run has to have happened."""
        return len(self.usable) == self.runs_requested and self.n_correct == len(self.usable)


@dataclass
class PilotReport:
    outcomes: list[QuestionOutcome]
    usd: float
    truncations: int
    calls: int
    #: Provider 400s. They cost $0 but each one triggers a repair retry, so a high count is a
    #: latency and quality signal even though it is not a money signal.
    errors: int = 0
    #: Empty replies on the first attempt, how many the one retry rescued, and how many agent turns
    #: could not be obtained at all. Reported separately: a silent retry would make the first
    #: pilot's empty-reply problem look solved when it had only been hidden.
    empty_first_try: int = 0
    recovered: int = 0
    unrecovered: int = 0
    provider_failures: int = 0
    #: Questions never attempted because the spend guard stopped the pilot. Reported, not hidden.
    stopped_early: int = 0
    #: The provider's own error codes, counted across every attempt including the internal
    #: retries. Reported by name, because `tool_use_failed` and `output_parse_failed` have
    #: different causes and only one of them is about our prompt.
    error_codes: dict[str, int] = field(default_factory=dict)
    #: Clean runs asked for per question, so the prose can say "all 5" rather than the module
    #: default of 3 while the report describes a run that asked for five.
    runs_per_question: int = RUNS_PER_QUESTION
    #: The sampling temperature the runs were made at. On the report because the both-outcomes
    #: rate is meaningless without it: at 0 it measures seed noise, at 0.7 it measures sampling.
    temperature: float = 0.0

    @property
    def runs(self) -> list[AppResult]:
        """Every run that was attempted, **including the ones the harness broke**."""
        return [r for o in self.outcomes for r in o.results]

    @property
    def usable(self) -> list[AppResult]:
        return [r for o in self.outcomes for r in o.usable]

    def rule_counts(self) -> Counter[str]:
        """How each usable run was scored, by DEC-095 clause. The audit trail for the accuracy."""
        from agentdoctor.researchdesk.answers import match_answer

        counts: Counter[str] = Counter()
        for outcome in self.outcomes:
            for result in outcome.usable:
                counts[match_answer(result.trace.final_answer, outcome.reference_answer).rule] += 1
        return counts

    def evidence_counts(self) -> dict[str, int]:
        """How the evidence gate behaved: use, refusals, abandonment, and citation quality.

        **The citation figures are a measurement and never a gate.** A `FOUND:` naming a paragraph
        that does not exist is accepted by the app on purpose — a run that cannot cite the wrong
        source cannot produce the kind of failure this experiment is here to collect — so the
        count of unknown titles belongs in the report rather than in the control flow.
        """
        #: Every key is seeded at zero. A `Counter` omits what never happened, and a report that
        #: has to write `0` is exactly the report where nothing happened — so the renderer must be
        #: able to read the key rather than guess whether its absence means zero or a typo.
        counts: Counter[str] = Counter(
            {
                "used_evidence": 0,
                "no_evidence_runs": 0,
                "rejected_replies": 0,
                f"rejected_{REJECT_NO_EVIDENCE}": 0,
                f"rejected_{REJECT_NO_TITLE}": 0,
                "citations": 0,
                "citations_naming_a_real_paragraph": 0,
                "citations_naming_nothing": 0,
            }
        )
        for outcome in self.outcomes:
            #: A question whose source row was not kept cannot have its citations checked. The
            #: pilot always keeps it; a hand-built report in a test may not, and inventing an
            #: empty title set there would score every citation as naming nothing.
            titles = (
                {p.title.strip().lower() for p in corpus_of(outcome.row).paragraphs}
                if outcome.row
                else None
            )
            for result in outcome.usable:
                counts["used_evidence"] += int(result.used_evidence)
                counts["no_evidence_runs"] += int(result.no_evidence)
                counts["rejected_replies"] += len(result.rejected)
                for rejection in result.rejected:
                    counts[f"rejected_{rejection.reason}"] += 1
                for title in result.cited_titles:
                    counts["citations"] += 1
                    if titles is None:
                        continue
                    if title.strip().lower() in titles:
                        counts["citations_naming_a_real_paragraph"] += 1
                    else:
                        counts["citations_naming_nothing"] += 1
        return dict(counts)

    def summary(self) -> dict[str, Any]:
        runs, usable = self.runs, self.usable
        rules = self.rule_counts()
        evidence = self.evidence_counts()
        return {
            **{f"evidence_{k}": v for k, v in evidence.items()},
            "evidence_rate": (evidence.get("used_evidence", 0) / len(usable) if usable else 0.0),
            "questions": len(self.outcomes),
            "runs": len(runs),
            "usable_runs": len(usable),
            "technical_failures": sum(o.technical_failures for o in self.outcomes),
            "crashes": sum(len(o.crashes) for o in self.outcomes),
            "accuracy": (sum(1 for r in usable if r.correct) / len(usable)) if usable else 0.0,
            #: HotpotQA's own metric over the same runs, so the effect of DEC-095 is visible.
            "exact_accuracy": (rules["EXACT"] / len(usable)) if usable else 0.0,
            "both_outcomes": sum(1 for o in self.outcomes if o.both_outcomes),
            "stable": sum(1 for o in self.outcomes if o.stable),
            "always_wrong": sum(1 for o in self.outcomes if o.usable and o.n_correct == 0),
            "median_steps": (
                sorted(r.trace.n_steps for r in usable)[len(usable) // 2] if usable else 0
            ),
            #: The three ways a usable run can fail to score, kept apart because they have three
            #: different fixes: the model, the prompt, and nothing.
            "real_wrong": rules["WRONG"],
            "padded": rules["PADDED"],
            "no_answer": rules["NO-ANSWER"],
            "usd": self.usd,
            "calls": self.calls,
            "truncations": self.truncations,
            "errors": self.errors,
            "rules": dict(rules),
        }


# --------------------------------------------------------------------------- DEC-098's limits


#: **DEC-098's five go/no-go limits, as committed on 25 Dec 2026 before the trial ran.**
#:
#: They live in code, and in one place, so the verdict is computed rather than written. The whole
#: value of a pre-committed limit is that nobody gets to read the number first and then decide what
#: counts as a pass — including me — so this table is the authority and the prose in the report is
#: generated from it. **Changing a value here changes a decision** and needs its own dated entry.
MIN_EVIDENCE_RATE = 0.95
MAX_TECHNICAL_FAILURE_RATE = 0.05
MIN_ACCURACY = 0.40
MAX_ACCURACY = 0.80
MIN_BOTH_OUTCOMES = 4
MIN_MEDIAN_STEPS = 5


@dataclass(frozen=True)
class Limit:
    """One of DEC-098's five limits, its measured value, and whether it held."""

    name: str
    requirement: str
    measured: str
    passed: bool


def go_no_go(report: PilotReport) -> tuple[list[Limit], bool]:
    """DEC-098's verdict. **GO only if all five hold**; any failure means DROPPED, for good."""
    s = report.summary()
    attempted = max(1, s["runs"])
    technical_rate = s["technical_failures"] / attempted
    limits = [
        Limit(
            "(a) runs that read a paragraph before answering",
            f"≥ {100 * MIN_EVIDENCE_RATE:.0f}% of usable runs",
            f"{100 * s['evidence_rate']:.1f}% "
            f"({s['evidence_used_evidence']} of {s['usable_runs']})",
            s["evidence_rate"] >= MIN_EVIDENCE_RATE,
        ),
        Limit(
            "(b) technical failures",
            f"< {100 * MAX_TECHNICAL_FAILURE_RATE:.0f}% of runs attempted",
            f"{100 * technical_rate:.1f}% ({s['technical_failures']} of {s['runs']})",
            technical_rate < MAX_TECHNICAL_FAILURE_RATE,
        ),
        Limit(
            "(c) accuracy over usable runs",
            f"between {100 * MIN_ACCURACY:.0f}% and {100 * MAX_ACCURACY:.0f}%",
            f"{100 * s['accuracy']:.1f}%",
            MIN_ACCURACY <= s["accuracy"] <= MAX_ACCURACY,
        ),
        Limit(
            "(d) questions giving both a right and a wrong run",
            f"≥ {MIN_BOTH_OUTCOMES} of {s['questions']}",
            f"{s['both_outcomes']} of {s['questions']}",
            s["both_outcomes"] >= MIN_BOTH_OUTCOMES,
        ),
        Limit(
            "(e) median steps per usable run",
            f"≥ {MIN_MEDIAN_STEPS}",
            str(s["median_steps"]),
            s["median_steps"] >= MIN_MEDIAN_STEPS,
        ),
    ]
    return limits, all(limit.passed for limit in limits)


def render_verdict(report: PilotReport) -> list[str]:
    """DEC-098's verdict as report lines, computed from the limits and never from a reading."""
    limits, go = go_no_go(report)
    s = report.summary()
    lines = [
        "## DEC-098's go/no-go verdict",
        "",
        "> The five limits below were **committed on 25 Dec 2026, before this run existed** "
        "(`docs/decisions.md`, DEC-098) and are evaluated in code, not by reading. **GO requires "
        "all five.** If any one fails, DEC-098 says the same-app planted-vs-natural experiment is "
        "**DROPPED and not attempted again** — no sixth run, no amended limit.",
        "",
        "| limit | required | measured | |",
        "|---|---|---:|:--:|",
    ]
    for limit in limits:
        lines.append(
            f"| {limit.name} | {limit.requirement} | {limit.measured} | "
            + ("✅" if limit.passed else "❌")
            + " |"
        )
    failed = [limit for limit in limits if not limit.passed]
    lines += [
        "",
        (
            "### ✅ GO — all five limits hold."
            if go
            else "### ⛔ NO-GO — "
            + ", ".join(limit.name.split(")")[0] + ")" for limit in failed)
            + (" failed." if len(failed) == 1 else " failed.")
        ),
        "",
    ]
    if go:
        lines += [
            "DEC-098's consequence: the paired design is **viable on this app**. The questions and "
            "cost needed for 40 matched pairs are estimated below, and a new practice pack of ten "
            "real wrong answers has been written to the git-ignored `data/exports/`.",
            "",
        ]
    else:
        lines += [
            "**DEC-098's consequence, applied: the same-app planted-vs-natural experiment is "
            "DROPPED.** This was fixed before the run precisely so that the result could not be "
            "re-read as a pass, and it is not being re-read as one now. The honest version of what "
            "this app can support is whatever the table above says it can — nothing is retried at "
            "a third setting, because DEC-098 forbids it and because a sixth attempt would make "
            "every earlier limit meaningless.",
            "",
        ]
    #: **Only on a GO.** DEC-098 asks for the 40-pair estimate as a consequence of passing, and
    #: printing a costing for an experiment the same page has just declared DROPPED reads as a plan.
    pairs = s["both_outcomes"]
    if go and pairs:
        rate = pairs / max(1, s["questions"])
        per_question = s["usd"] / max(1, s["questions"])
        needed = int(round(40 / rate))
        lines += [
            "### What 40 matched pairs would cost at the measured rate",
            "",
            f"At **{100 * rate:.1f}%** of questions yielding a pair ({pairs} of {s['questions']}), "
            f"40 pairs needs about **{needed:,} questions** sampled, at "
            f"**${per_question:.4f}** per question of clean runs = "
            f"**${needed * per_question:.2f}**. "
            "⚠️ That is the *clean-run* cost only: it excludes injection, diagnosis and the human "
            "labelling, which the same-app proposal costed at 5–7 hours per annotator for 40 "
            "pairs. "
            "**Money is not the constraint here; pair supply and wall-clock are.**",
            "",
        ]
    return lines


def run_pilot(
    conn: Any,
    *,
    n_questions: int = N_QUESTIONS,
    runs_per_question: int = RUNS_PER_QUESTION,
    questions: list[dict[str, Any]] | None = None,
    limit_usd: float | None = None,
    usd_per_run: float = 0.0,
    temperature: float = 0.0,
) -> PilotReport:
    """Run the pilot for real. Every call is ledgered; a budget refusal propagates.

    A crash in one run is recorded and the pilot continues — the crash rate is one of the things
    DEC-094 asks for, so an exception must become data rather than end the run.

    `limit_usd` is a **second, tighter guard than the $20 cap**: before each run the real spend so
    far plus `usd_per_run` is compared against it, and the pilot stops rather than start a run that
    could breach DEC-095's $0.60. The questions not attempted are reported, never hidden — a pilot
    that silently covered 31 of 40 questions would make the both-outcomes rate unreadable.
    """
    from agentdoctor.llm.client import LlmClient
    from agentdoctor.researchdesk.live import LedgeredClient

    rows = questions if questions is not None else sample_questions(n_questions)
    outcomes: list[QuestionOutcome] = []
    total_usd, total_calls, total_trunc, total_err = 0.0, 0, 0, 0
    total_empty, total_recovered, total_unrecovered, total_provider = 0, 0, 0, 0
    error_codes: Counter[str] = Counter()

    stopped_early = 0
    for position, row in enumerate(rows):
        if limit_usd is not None and total_usd + usd_per_run > limit_usd:
            stopped_early = len(rows) - position
            break
        corpus = corpus_of(row)
        outcome = QuestionOutcome(
            task_id=str(row["id"]),
            question=row["question"],
            reference_answer=row["answer"],
            type=str(row.get("type", "")),
            level=str(row.get("level", "")),
            row=row,
            runs_requested=runs_per_question,
        )
        for attempt in range(runs_per_question):
            run_id = f"rd-{row['id']}-{attempt}"
            #: One seed per attempt, so the five runs of a question are five different samples
            #: rather than five re-reads of one cached answer (`temperature` and `seed` are both
            #: in the cache key).
            client = LedgeredClient(
                client=LlmClient(conn=conn),
                run_id=run_id,
                seed=attempt,
                temperature=temperature,
            )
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
            total_empty += client.empty_first_try
            total_recovered += client.recovered
            total_unrecovered += client.technical_failures
            total_provider += client.provider_failures
            error_codes.update(client.error_codes)
        outcomes.append(outcome)

    return PilotReport(
        outcomes=outcomes,
        usd=total_usd,
        truncations=total_trunc,
        calls=total_calls,
        errors=total_err,
        empty_first_try=total_empty,
        recovered=total_recovered,
        unrecovered=total_unrecovered,
        provider_failures=total_provider,
        stopped_early=stopped_early,
        temperature=temperature,
        runs_per_question=runs_per_question,
        error_codes=dict(error_codes),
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
        "# ResearchDesk clean-run trial (DEC-098) — the last one",
        "",
        "> **Dev seeds only (03 §3.2), so nothing here may reach a reported result.** No fault "
        "injection, no diagnosis, no Fixer. Every call is in the ledger at list price; the budget "
        "guard was in force throughout. Generated by `agentdoctor researchdesk pilot`.",
        "",
        "> **What this run is, and what came before it.** The first pilot (DEC-094) scored "
        "HotpotQA exact match and counted every broken agent turn as a wrong answer, so 49 of 120 "
        "runs were harness faults recorded as app failures; **DEC-095** fixed both and re-ran it. "
        "That re-run was clean but, as the 25 Dec audit found, **79 of its 120 runs never "
        "requested a paragraph** and `READ:` was used zero times, so it measured what the model "
        "remembers "
        "rather than what the app retrieves (`reports/researchdesk_search_audit.md`). **This run "
        "is DEC-098's trial:** the evidence gate and the titled-`FOUND:` contract are in force, "
        "there are five runs per question at five seeds, and the temperature is 0.7 — because "
        "at temperature 0 the both-outcomes rate was measuring determinism rather than the app. "
        "**It is the last trial: DEC-098 says so before it ran.**",
        "",
        *render_verdict(report),
        "## The number this pilot exists to produce",
        "",
        f"**{s['both_outcomes']} of {s['questions']} questions produced BOTH a correct and a wrong "
        f"clean run**, counting usable runs only.",
        "",
        f"Runs were sampled at **temperature {report.temperature}**, "
        + (
            "one seed per run, so the five runs of a question are five genuinely different "
            "samples."
            if report.temperature > 0
            else "so repeated runs of a question differ only by seed."
        ),
        "",
        "The same-app paired design needs exactly these: the natural failure is the wrong "
        "run, and the planted failure starts from a correct run of the **same question**. "
        f"**{s['both_outcomes']} usable "
        f"{'pair' if s['both_outcomes'] == 1 else 'pairs'} from {s['questions']} questions** is "
        "the rate that decides how many questions that design must sample.",
        "",
        f"**{s['stable'] + s['always_wrong']} of the {s['questions']} questions gave the SAME "
        f"outcome on every usable run** ({s['stable']} right on all "
        f"{report.runs_per_question}, {s['always_wrong']} wrong on all of theirs)"
        + (
            ". At temperature 0 that figure was 39 of 40, because the runs then differed only by "
            "seed and the app was very nearly deterministic. **Sampling is what produced the "
            "pairs**, and the cost of it is in the technical-failure line below: the same "
            "sampling that makes two runs of one question differ also lets the model emit a "
            "native call the provider rejects."
            if report.temperature > 0
            else ". The runs differ only by seed at temperature 0, so **this app is very nearly "
            "deterministic** and the both-outcomes rate is a property of that, not of the "
            "questions being uniformly easy or hard."
        ),
        "",
        "## Accuracy, and what the wrong runs actually are",
        "",
        "| | |",
        "|---|---:|",
        f"| questions | {s['questions']} |",
        f"| runs attempted | {s['runs']} |",
        "| **technical failures (excluded from everything below)** | "
        f"**{s['technical_failures']}** |",
        f"| usable runs | {s['usable_runs']} |",
        f"| **accuracy over usable runs (DEC-095 rule)** | **{100 * s['accuracy']:.1f}%** |",
        f"| accuracy under bare exact match, same runs | {100 * s['exact_accuracy']:.1f}% |",
        f"| **real wrong answers** | **{s['real_wrong']}** |",
        f"| right answer wrapped in a sentence (`PADDED`, scored wrong) | {s['padded']} |",
        f"| usable runs that produced no answer | {s['no_answer']} |",
        f"| crashes | **{s['crashes']}** |",
        f"| median steps per usable run | {s['median_steps']} |",
        f"| questions correct on all {report.runs_per_question} (stable, 03 §3.2) | "
        f"{s['stable']} |",
        f"| questions wrong on all usable runs | {s['always_wrong']} |",
        f"| **questions with both outcomes** | **{s['both_outcomes']}** |",
        "",
        "Scoring clauses used (DEC-095): "
        + ", ".join(f"`{k}` {v}" for k, v in sorted(s["rules"].items()))
        + ".",
        "",
        "## Did the Researcher actually search?",
        "",
        "> The 24 Dec pilot's answer was mostly no: **79 of its 120 runs made no tool request at "
        "all** (`reports/researchdesk_search_audit.md`), and `READ:` was used zero times because "
        "the prompt asked for an exact paragraph title it had never shown the model. The prompt "
        "now lists the titles, a finding is refused until a search or a read has returned a "
        "paragraph, and a finding must name the paragraph it came from. These are the counts for "
        "**this** run.",
        "",
        "| | |",
        "|---|---:|",
        f"| **usable runs that read at least one paragraph before answering** | "
        f"**{s['evidence_used_evidence']} of {s['usable_runs']} "
        f"({100 * s['evidence_rate']:.1f}%)** |",
        f"| **runs abandoned as `NO-EVIDENCE`** (counted, not excluded) | "
        f"**{s['evidence_no_evidence_runs']}** |",
        f"| replies refused and re-asked | {s['evidence_rejected_replies']} |",
        f"| of those, refused for claiming a finding with nothing read | "
        f"{s['evidence_rejected_no-evidence']} |",
        f"| of those, refused for not naming a paragraph | {s['evidence_rejected_no-title']} |",
        f"| findings accepted | {s['evidence_citations']} |",
        f"| of those, naming a paragraph that exists | "
        f"{s['evidence_citations_naming_a_real_paragraph']} |",
        f"| of those, naming something that does not | "
        f"**{s['evidence_citations_naming_nothing']}** |",
        "",
        "⚠️ **A `NO-EVIDENCE` run stays in the accuracy denominator.** It is the app's own "
        "behaviour, not a harness fault: the Researcher was told twice what was required and did "
        "not do it. Excluding it the way a `TECHNICAL-FAILURE` is excluded would hide the one "
        "thing the gate exists to measure.",
        "",
        "⚠️ **A citation naming no real paragraph is accepted on purpose.** Refusing it would make "
        "the app unable to cite the wrong source, and a run that cannot be wrong in that way "
        "cannot produce the natural failures this app is built to collect.",
        "",
        "## Calls, empty replies and cost",
        "",
        "| | |",
        "|---|---:|",
        f"| model calls | {s['calls']} |",
        f"| replies that hit the {MAX_OUTPUT_TOKENS}-token output ceiling | "
        f"**{s['truncations']}** of {s['calls']} |",
        f"| empty on the first attempt | {report.empty_first_try} |",
        f"| rescued by the one retry | **{report.recovered}** |",
        f"| agent turns never obtained | **{report.unrecovered}** |",
        f"| of those, a provider refusal rather than truncation | {report.provider_failures} |",
        f"| provider 400s (free, but retried) | **{s['errors']}** of {s['calls'] + s['errors']} |",
        f"| **real cost (list price)** | **${s['usd']:.4f}** |",
        f"| projected before the run | ${projected_usd:.4f} |",
        f"| limit for this run | ${limit_usd:.2f} |",
        f"| questions not attempted (spend guard) | **{report.stopped_early}** |",
        "",
        "Sampled stratified by HotpotQA's own `type` and `level`: "
        + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in sorted(by_cell.items()))
        + ".",
        "",
    ]
    if s["technical_failures"]:
        truncated = max(0, report.unrecovered - report.provider_failures)
        lines += [
            "## Why the technical failures happened",
            "",
            f"⚠️ **{s['technical_failures']} of {s['runs']} runs are technical failures** "
            f"({100 * s['technical_failures'] / max(1, s['runs']):.1f}%): an agent turn could not "
            "be obtained even after the retry. **They are excluded from accuracy and from the "
            "both-outcomes count**, because a run the harness broke is not a run the agents got "
            "wrong. They are not free - the calls are in the ledger and in the cost above.",
            "",
            f"They split into **{report.provider_failures} provider refusals** and "
            f"**{truncated} turns that came back empty twice**. The refusals, by the provider's "
            "own error code, counted across every attempt including the client's internal "
            "retries:",
            "",
            "| provider error code | attempts |",
            "|---|---:|",
        ]
        for code, count in sorted(report.error_codes.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{code}` | {count} |")
        lines += [
            "",
            "**`tool_use_failed` is the first pilot's failure mode returning.** It means the model "
            "emitted a *native* call — `repo_browser.search`, `assistant<|channel|>analysis` — "
            "against a request that sends no tool list and no tool choice at all. DEC-095 removed "
            "every word that invites it from the prompt, and the temperature-0 re-run logged "
            "**zero** of them; this run, at 0.7, logs them again. **The prompt did not change "
            "between those two runs. The sampling did.** So the honest reading is that the same "
            "knob that bought run-to-run variation also re-opened a format failure the prompt "
            "alone cannot close, and the two cannot be separated by anything measured here.",
            "",
        ]
    if s["padded"]:
        lines += [
            f"⚠️ **{s['padded']} usable runs gave the right answer inside a sentence** and are "
            "scored **wrong**. DEC-095 rejects them on purpose: accepting 'the prediction contains "
            "the reference' would also accept an answer that names the wrong item in a comparison "
            "question. The fix is the Verifier prompt, not the metric.",
            "",
        ]
    if s["truncations"]:
        lines += [
            f"⚠️ **{s['truncations']} of {s['calls']} replies ("
            f"{100 * s['truncations'] / max(1, s['calls']):.1f}%) used the whole "
            f"{MAX_OUTPUT_TOKENS}-token output ceiling**, which on this reasoning model usually "
            "means the analysis channel consumed the budget and the reply was cut short or came "
            "back empty. The ceiling is an app parameter, not a frozen setting, so it can be "
            "raised - at a proportional cost.",
            "",
        ]
    return "\n".join(lines) + "\n"
