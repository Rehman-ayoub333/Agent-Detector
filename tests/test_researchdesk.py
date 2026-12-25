"""M6 / ResearchDesk, built under DEC-090 with every model call mocked.

The four contracts TASK 3 names are the four classes that matter here:

* `TestReplayIsExact` — a replayed prefix is byte-identical and makes **zero** live calls.
* `TestFaultStaysActive` — the fault fires on every re-run, and a disabled hook is refused.
* `TestFixerIsBlind` — DEC-027: no fault metadata can reach the Fixer, at any depth.
* `TestSeedSplit` — dev and test seeds never mix, and a dev seed in a reported set raises.

Everything else here supports those four. **No test makes a network call**, and
`TestNoProviderImports` asserts the package cannot: it greps the module source, because a mocked
client in a test proves nothing about what production code imports.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentdoctor.researchdesk import admissibility, cost, fixer, inject, replay, rq3, seeds
from agentdoctor.researchdesk.app import (
    CachingClient,
    ScriptedClient,
    is_correct,
    normalise_answer,
    run_app,
)
from agentdoctor.researchdesk.tools import (
    Corpus,
    Paragraph,
    calculator,
    read_paragraph,
    search_paragraphs,
)
from agentdoctor.researchdesk.trace import (
    PLANNER,
    RESEARCHER,
    VERIFIER,
    FaultType,
    Label,
    Step,
    Trace,
)
from agentdoctor.researchdesk.verify import FaultWasDisabled, TraceOutcome, verify_trace

# --------------------------------------------------------------------------- fixtures


def make_corpus() -> Corpus:
    """Two gold paragraphs and three distractors, enough to rank and to corrupt."""
    return Corpus(
        paragraphs=(
            Paragraph("Ada Lovelace", ("Ada Lovelace was born in 1815.",), is_gold=True),
            Paragraph(
                "Analytical Engine",
                ("The Analytical Engine was designed by Babbage.",),
                is_gold=True,
            ),
            Paragraph("Ada Programming", ("Ada is a programming language named in her honour.",)),
            Paragraph("Charles Babbage", ("Charles Babbage was born in 1791.",)),
            Paragraph(
                "Difference Engine",
                ("The Difference Engine preceded the Analytical Engine.",),
            ),
        )
    )


def scripted_run(answer: str = "1815") -> tuple[Trace, CachingClient]:
    """One clean run driven entirely by a script. No provider is involved.

    The Researcher searches *first* and only then reports, and its report names the paragraph it
    came from. Both are now contracts the app enforces, so a fixture that skipped either would be
    describing a run the app refuses to produce.
    """
    script = {
        (PLANNER, 0): "When was Ada Lovelace born?",
        (RESEARCHER, 0): json.dumps(
            {"tool": "search_paragraphs", "args": {"query": "Ada Lovelace born"}}
        ),
        (RESEARCHER, 1): "FOUND: [Ada Lovelace] Ada Lovelace was born in 1815.",
        (VERIFIER, 0): f"ANSWER: {answer}",
    }
    client = CachingClient(inner=ScriptedClient(script=script))
    result = run_app(
        run_id="rd-0001",
        question="When was Ada Lovelace born?",
        reference_answer="1815",
        corpus=make_corpus(),
        client=client,
        seed_task_id="task-a",
    )
    return result.trace, client


class StubInjector:
    """Returns a fixed rewrite. The real injector is a model; this is deliberately not."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.seen: list[tuple[FaultType, int, str]] = []

    def rewrite(self, fault: FaultType, step: Step, instruction: str) -> str:
        self.seen.append((fault, step.idx, instruction))
        return self.text


# --------------------------------------------------------------------------- tools and app


def test_search_ranks_the_relevant_paragraph_first() -> None:
    result = search_paragraphs(make_corpus(), "Ada Lovelace born")
    assert result.splitlines()[0].startswith("[Ada Lovelace]")


def test_search_never_reveals_which_paragraphs_are_gold() -> None:
    """The gold flag exists for the injector. A tool result that leaked it would leak the label."""
    result = search_paragraphs(make_corpus(), "Ada Lovelace Analytical Engine")
    assert "gold" not in result.lower()


def test_read_paragraph_miss_does_not_say_error() -> None:
    """A miss must not add a failure marker: admissibility check 1 forbids one in an injected
    step, and a clean step that volunteers one would make the comparison uneven."""
    text = read_paragraph(make_corpus(), "Nonexistent")
    assert not any(marker in text.lower() for marker in ("error", "failed", "exception"))


def test_calculator_refuses_anything_that_is_not_arithmetic() -> None:
    assert calculator("1815 < 1791") == "False"
    with pytest.raises(Exception, match="not plain arithmetic"):
        calculator("__import__('os').system('echo hi')")


def test_normalisation_matches_hotpotqa_conventions() -> None:
    assert normalise_answer("The  Analytical Engine.") == "analytical engine"
    assert is_correct("1815", "1815")
    assert not is_correct(None, "1815")


class TestAnswerMatching:
    """DEC-095. **Both halves are tested: what it must accept and what it must still reject.**

    The accept cases are real pairs from the first pilot. The reject cases are the real wrong
    answers from the same pilot plus the near misses that a containment test would wave through —
    because a matcher that is too generous would manufacture the result the pilot exists to
    measure, and nothing else in the build would notice.
    """

    #: (predicted, reference, expected clause). Every pair observed in the first pilot's 73
    #: answered runs; the hand-check of all 73 is in `reports/answer_matching_handcheck.md`.
    ACCEPT = [
        ("Pirate's Cove", "Pirate's Cove", "EXACT"),
        ("NO", "no", "EXACT"),
        ("Seven Days Battles", "The Seven Days Battles", "EXACT"),  # article only
        ("Brad Silberling", "Brad Silberling", "EXACT"),  # narrow no-break space
        ("Mondelez International", "Mondelez International, Inc.", "VARIANT"),
        ("Istanbul", "Istanbul, Turkey", "VARIANT"),
        ("Edward Albee", "Edward Franklin Albee III", "SHORT-FORM"),
        ("Virginia Woolf", "Adeline Virginia Woolf", "SHORT-FORM"),
        ("J. G. Farrell", "Farrell", "SHORT-FORM"),
        ("Belleau Wood", "The Battle of Belleau Wood", "SHORT-FORM"),
        ("276170", "276,170 inhabitants", "NUMBER"),
    ]

    REJECT = [
        ("Ava DuVernay", "Am Rong", "WRONG"),
        ("1.5 million", "250 million", "WRONG"),
        ("Shonen Jump", "Rolling Stone", "WRONG"),
        ("Kraft Heinz", "Mondelez International, Inc.", "WRONG"),
        ("Mack", "Jackson Storm", "WRONG"),
        ("3,364,000", "3,384,569", "WRONG"),
        #: A prefix of the reference naming a different programme. Rejected because a short form
        #: must keep the reference's final word — the single clause that stops this rule drifting
        #: into a containment test.
        ("Teen Titans", "Teen Titans Go!", "WRONG"),
        #: Right, but wrapped in a sentence. Rejected on purpose and counted apart.
        ("Sacred Planet was released first.", "Sacred Planet", "PADDED"),
        (None, "1815", "NO-ANSWER"),
        ("", "1815", "NO-ANSWER"),
    ]

    #: Not from the pilot. Constructed to break the rule if a later edit loosens it.
    ADVERSARIAL = [
        ("Oz the Great and Powerful came after Sacred Planet", "Sacred Planet"),
        ("Wichita Falls", "Wichita"),  # expansion that changes the entity
        ("not 1815", "1815"),  # negation of the reference
        ("1815 or 1791", "1815"),  # two candidates, one hedge
        ("2 dogs", "2 children"),  # right numeral, wrong noun
        ("Charles Babbage", "Ada Lovelace"),
    ]

    @pytest.mark.parametrize(("predicted", "reference", "rule"), ACCEPT)
    def test_formatting_differences_are_forgiven(self, predicted, reference, rule) -> None:
        from agentdoctor.researchdesk.answers import match_answer

        match = match_answer(predicted, reference)
        assert match.correct, f"{predicted!r} should match {reference!r}"
        assert match.rule == rule, f"{predicted!r} matched by {match.rule}, expected {rule}"

    @pytest.mark.parametrize(("predicted", "reference", "rule"), REJECT)
    def test_reasoning_errors_are_not_forgiven(self, predicted, reference, rule) -> None:
        from agentdoctor.researchdesk.answers import match_answer

        match = match_answer(predicted, reference)
        assert not match.correct, f"{predicted!r} must NOT match {reference!r}"
        assert match.rule == rule

    @pytest.mark.parametrize(("predicted", "reference"), ADVERSARIAL)
    def test_the_rule_is_not_a_containment_test(self, predicted, reference) -> None:
        from agentdoctor.researchdesk.answers import is_correct as rule_is_correct

        assert not rule_is_correct(predicted, reference)

    def test_it_never_marks_an_exact_match_wrong(self) -> None:
        """The rule may only ever add matches, never remove one exact match would have made."""
        from agentdoctor.researchdesk.answers import exact_match
        from agentdoctor.researchdesk.answers import is_correct as rule_is_correct

        for predicted, reference, _ in [*self.ACCEPT, *self.REJECT]:
            if exact_match(predicted, reference):
                assert rule_is_correct(predicted, reference), (predicted, reference)


def test_a_clean_run_produces_numbered_steps_and_a_correct_answer() -> None:
    trace, _ = scripted_run()
    assert [s.idx for s in trace.steps] == list(range(1, trace.n_steps + 1))
    assert trace.final_answer == "1815"
    assert is_correct(trace.final_answer, trace.reference_answer)
    assert {s.agent for s in trace.steps} <= {PLANNER, RESEARCHER, VERIFIER}


def test_the_step_cap_is_enforced() -> None:
    """03 §3.1 caps a run at 14 steps. A run that hits it stops rather than growing."""
    loop = json.dumps({"tool": "search_paragraphs", "args": {"query": "again"}})
    script = {(PLANNER, 0): "plan"} | {(RESEARCHER, i): loop for i in range(20)}
    trace = run_app(
        run_id="rd-cap",
        question="q",
        reference_answer="a",
        corpus=make_corpus(),
        client=ScriptedClient(script=script),
    ).trace
    assert trace.n_steps <= 14


# --------------------------------------------------------------------------- the evidence gate


class TestTheEvidenceGate:
    """The Researcher may not report a finding it never looked up, and must say where from.

    **Why this exists.** Across the 120 runs of the 24 Dec pilot, **79 made no tool request at
    all** and `READ:` was used **zero** times (`reports/researchdesk_search_audit.md`): the app's
    headline 56.7% was mostly measuring what `gpt-oss-20b` remembers about the entity, not what the
    three agents did with ten paragraphs. Every test below pins one half of the fix — the gate, or
    the prompt defect that made the second tool unreachable.
    """

    SEARCH = json.dumps({"tool": "search_paragraphs", "args": {"query": "Ada Lovelace born"}})
    GOOD_FINDING = "FOUND: [Ada Lovelace] Ada Lovelace was born in 1815."

    def run(self, researcher: list[str], *, verifier: str = "ANSWER: 1815"):
        script = {(PLANNER, 0): "plan", (VERIFIER, 0): verifier} | {
            (RESEARCHER, i): reply for i, reply in enumerate(researcher)
        }
        return run_app(
            run_id="rd-gate",
            question="When was Ada Lovelace born?",
            reference_answer="1815",
            corpus=make_corpus(),
            client=CachingClient(inner=ScriptedClient(script=script)),
        )

    def test_a_finding_with_nothing_read_is_refused_and_the_run_continues(self) -> None:
        result = self.run(["FOUND: [Ada Lovelace] It was 1815.", self.SEARCH, self.GOOD_FINDING])
        assert [r.reason for r in result.rejected] == ["no-evidence"]
        assert result.used_evidence is True
        assert result.no_evidence is False
        assert result.correct is True

    def test_a_refused_reply_is_never_a_step(self) -> None:
        """A step is something a later agent could read. A refused reply is not."""
        refused = "FOUND: [Ada Lovelace] It was 1815."
        result = self.run([refused, self.SEARCH, self.GOOD_FINDING])
        assert refused not in [s.content for s in result.trace.steps]
        assert [s.idx for s in result.trace.steps] == list(range(1, result.trace.n_steps + 1))

    def test_three_premature_findings_abandon_the_run_as_no_evidence(self) -> None:
        """Two re-asks, then stop. A third would pay twice more for the same refusal."""
        premature = "FOUND: [Ada Lovelace] It was 1815."
        result = self.run([premature] * 3)
        assert result.no_evidence is True
        assert result.used_evidence is False
        assert len(result.rejected) == 2
        assert result.trace.final_answer is None
        assert result.correct is False
        #: **Not a technical failure.** The harness obtained every turn it asked for; the agent is
        #: what would not comply, so the run stays in the accuracy denominator.
        assert result.technical_failure is False

    def test_a_finding_that_names_no_paragraph_is_refused(self) -> None:
        result = self.run([self.SEARCH, "FOUND: it was 1815", self.GOOD_FINDING])
        assert [r.reason for r in result.rejected] == ["no-title"]
        assert result.cited_titles == ("Ada Lovelace",)

    def test_bare_prose_cannot_slip_past_the_title_requirement(self) -> None:
        """A sentence with no `FOUND:` label is a finding too, and is held to the same shape."""
        result = self.run([self.SEARCH, "Ada Lovelace was born in 1815.", self.GOOD_FINDING])
        assert [r.reason for r in result.rejected] == ["no-title"]

    def test_a_citation_naming_the_wrong_paragraph_is_accepted(self) -> None:
        """**The app must stay able to be wrong**, or it cannot produce a natural failure.

        The title is recorded as written and never compared against `Corpus.gold`.
        """
        result = self.run([self.SEARCH, "FOUND: [Charles Babbage] She was born in 1815."])
        assert result.rejected == ()
        assert result.cited_titles == ("Charles Babbage",)

    def test_a_citation_naming_a_paragraph_that_does_not_exist_is_accepted(self) -> None:
        result = self.run([self.SEARCH, "FOUND: [Encyclopaedia Britannica] Born 1815."])
        assert result.rejected == ()
        assert result.cited_titles == ("Encyclopaedia Britannica",)

    def test_a_read_that_misses_is_not_evidence(self) -> None:
        """`read_paragraph` on a title that does not exist returns nothing to have found."""
        result = self.run(
            ["READ: Encyclopaedia Britannica", self.GOOD_FINDING, self.SEARCH, self.GOOD_FINDING]
        )
        assert [r.reason for r in result.rejected] == ["no-evidence"]
        assert result.used_evidence is True

    def test_the_cited_title_reaches_the_verifier(self) -> None:
        """Where the evidence came from is part of the evidence."""
        client = CachingClient(
            inner=ScriptedClient(
                script={
                    (PLANNER, 0): "plan",
                    (RESEARCHER, 0): self.SEARCH,
                    (RESEARCHER, 1): self.GOOD_FINDING,
                    (VERIFIER, 0): "ANSWER: 1815",
                }
            )
        )
        run_app(
            run_id="rd-cite",
            question="When was Ada Lovelace born?",
            reference_answer="1815",
            corpus=make_corpus(),
            client=client,
        )
        verifier_prompt = next(prompt for agent, prompt in client.inner.calls if agent == VERIFIER)
        assert "[Ada Lovelace]" in verifier_prompt

    def test_the_prompt_lists_every_paragraph_title(self) -> None:
        """The fix for `READ:` being used zero times in 120 runs.

        `read_paragraph` needs an exact title; the old prompt asked for one it had never shown.
        """
        from agentdoctor.researchdesk.app import _researcher_prompt

        corpus = make_corpus()
        prompt = _researcher_prompt("q", "plan", [], corpus)
        for paragraph in corpus.paragraphs:
            assert paragraph.title in prompt

    def test_the_title_list_does_not_say_which_paragraphs_are_gold(self) -> None:
        """Listing the titles must not become a channel for the injector's own flag."""
        from agentdoctor.researchdesk.app import _researcher_prompt

        corpus = make_corpus()
        prompt = _researcher_prompt("q", "plan", [], corpus)
        assert "gold" not in prompt.lower()
        #: Every title is rendered by one template, so a gold paragraph and a distractor are
        #: indistinguishable once the title itself is removed.
        shapes = {
            next(line for line in prompt.splitlines() if p.title in line).replace(p.title, "")
            for p in corpus.paragraphs
        }
        assert len(shapes) == len(corpus.paragraphs)  # they differ only by their position number
        assert {s.strip().rstrip(".") for s in shapes} == {
            str(i + 1) for i in range(len(corpus.paragraphs))
        }

    def test_a_re_ask_is_a_fresh_call_and_not_a_cache_hit(self) -> None:
        """The nudge goes in the prompt, so the retry cannot be served the refused reply again."""
        result = self.run(["FOUND: [Ada Lovelace] It was 1815.", self.SEARCH, self.GOOD_FINDING])
        assert len(result.rejected) == 1
        #: Four distinct Researcher prompts would collapse to fewer if the nudge were not in them.
        from agentdoctor.researchdesk.app import _researcher_prompt

        corpus = make_corpus()
        plain = _researcher_prompt("q", "plan", [], corpus)
        nudged = _researcher_prompt("q", "plan", [], corpus, "please search first")
        assert plain != nudged

    def test_the_prompt_still_names_nothing_that_primes_native_tool_calling(self) -> None:
        """618 provider 400s came from the words this test forbids. The fix must not undo it."""
        from agentdoctor.researchdesk.app import _researcher_prompt

        prompt = _researcher_prompt("q", "plan", [], make_corpus(), "a nudge").lower()
        assert "tool" not in prompt
        assert "function" not in prompt
        assert "json" in prompt  # "no JSON" is the one permitted mention, as a prohibition


class TestTheReportCountsTheGate:
    """Whatever the gate does has to reach the pilot report, including the awkward parts."""

    def report(self):
        from agentdoctor.researchdesk.app import AppResult, RejectedReply
        from agentdoctor.researchdesk.pilot import PilotReport, QuestionOutcome

        trace, _ = scripted_run()
        outcome = QuestionOutcome(
            task_id="t1",
            question="When was Ada Lovelace born?",
            reference_answer="1815",
            type="bridge",
            level="hard",
            row={
                "context": {
                    "title": ["Ada Lovelace", "Charles Babbage"],
                    "sentences": [["Born 1815."], ["Born 1791."]],
                },
                "supporting_facts": {"title": ["Ada Lovelace"]},
            },
        )
        outcome.results = [
            AppResult(
                trace=trace,
                correct=True,
                used_evidence=True,
                cited_titles=("Ada Lovelace",),
                rejected=(RejectedReply(1, "no-evidence", "FOUND: [x] from memory"),),
            ),
            AppResult(
                trace=trace,
                correct=False,
                used_evidence=True,
                cited_titles=("Encyclopaedia Britannica",),
                rejected=(RejectedReply(1, "no-title", "it was 1815"),),
            ),
            AppResult(trace=trace, correct=False, used_evidence=False, no_evidence=True),
        ]
        return PilotReport(outcomes=[outcome], usd=0.0, truncations=0, calls=9)

    def test_every_part_of_the_gate_is_counted(self) -> None:
        counts = self.report().evidence_counts()
        assert counts["used_evidence"] == 2
        assert counts["no_evidence_runs"] == 1
        assert counts["rejected_replies"] == 2
        assert counts["rejected_no-evidence"] == 1
        assert counts["rejected_no-title"] == 1
        assert counts["citations_naming_a_real_paragraph"] == 1
        assert counts["citations_naming_nothing"] == 1

    def test_a_no_evidence_run_stays_in_the_denominator(self) -> None:
        """It is the app refusing to work, not the harness failing — so it must be scored."""
        report = self.report()
        assert report.outcomes[0].technical_failures == 0
        assert len(report.usable) == 3
        assert report.outcomes[0].no_evidence == 1

    def test_the_report_says_how_many_runs_read_a_paragraph(self) -> None:
        from agentdoctor.researchdesk.pilot import render

        text = render(self.report(), projected_usd=0.1, limit_usd=0.5)
        assert "## Did the Researcher actually search?" in text
        assert "2 of 3 (66.7%)" in text
        assert "`NO-EVIDENCE`" in text


class TestDEC098Limits:
    """The five go/no-go limits, as committed on 25 Dec 2026 **before** the trial ran.

    **This class is the reason the verdict cannot be re-read.** The limits are constants and the
    verdict is computed from them, so changing what counts as a pass means editing a number here
    and watching this test fail — which is exactly the friction a pre-committed limit is for.
    """

    def test_the_thresholds_are_the_ones_dec_098_committed(self) -> None:
        from agentdoctor.researchdesk import pilot

        assert pilot.MIN_EVIDENCE_RATE == 0.95
        assert pilot.MAX_TECHNICAL_FAILURE_RATE == 0.05
        assert pilot.MIN_ACCURACY == 0.40
        assert pilot.MAX_ACCURACY == 0.80
        assert pilot.MIN_BOTH_OUTCOMES == 4
        assert pilot.MIN_MEDIAN_STEPS == 5

    def build(self, **overrides):
        """A report whose summary can be bent one limit at a time."""
        from agentdoctor.researchdesk.pilot import PilotReport

        passing = {
            "runs": 200,
            "usable_runs": 200,
            "questions": 40,
            "technical_failures": 0,
            "evidence_rate": 1.0,
            "evidence_used_evidence": 200,
            "accuracy": 0.60,
            "both_outcomes": 8,
            "median_steps": 5,
            "usd": 0.4,
        }
        passing.update(overrides)

        class Bent(PilotReport):
            def summary(self):  # type: ignore[override]
                return passing

        return Bent(outcomes=[], usd=passing["usd"], truncations=0, calls=0)

    def test_all_five_holding_is_a_go(self) -> None:
        from agentdoctor.researchdesk.pilot import go_no_go

        limits, go = go_no_go(self.build())
        assert go is True
        assert [limit.passed for limit in limits] == [True] * 5

    @pytest.mark.parametrize(
        ("overrides", "index"),
        [
            ({"evidence_rate": 0.94, "evidence_used_evidence": 188}, 0),
            ({"technical_failures": 10}, 1),
            ({"accuracy": 0.39}, 2),
            ({"accuracy": 0.81}, 2),  # the upper bound is a limit too
            ({"both_outcomes": 3}, 3),
            ({"median_steps": 4}, 4),
        ],
    )
    def test_any_single_failure_is_a_no_go(self, overrides, index) -> None:
        """**One failure is enough**, and DEC-098's consequence then is DROPPED, not a re-run."""
        from agentdoctor.researchdesk.pilot import go_no_go

        limits, go = go_no_go(self.build(**overrides))
        assert go is False
        assert limits[index].passed is False

    def test_a_no_go_report_states_the_experiment_is_dropped(self) -> None:
        from agentdoctor.researchdesk.pilot import render_verdict

        text = "\n".join(render_verdict(self.build(both_outcomes=0)))
        assert "NO-GO" in text
        assert "DROPPED" in text

    def test_temperature_reaches_the_provider_params_and_defaults_to_zero(self) -> None:
        """DEC-098 permits 0.7 **for ResearchDesk only**, so it must be explicit, never ambient."""
        from agentdoctor.researchdesk.live import LedgeredClient

        seen: list[dict] = []

        class Recording:
            def complete(self, **kwargs):
                seen.append(kwargs["params"])
                return None, type("R", (), {"response_json": "hi", "status": "ok"})()

        assert LedgeredClient(client=Recording(), run_id="r").temperature == 0.0
        LedgeredClient(client=Recording(), run_id="r", temperature=0.7).complete("A", "p")
        assert seen[0]["temperature"] == 0.7

    def test_no_model_role_carries_a_temperature(self) -> None:
        """If a role set one, DEC-098's "ResearchDesk only" would be false the moment it changed."""
        import yaml

        from agentdoctor.paths import REPO_ROOT

        models = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
        for name, role in (models.get("roles") or {}).items():
            assert "temperature" not in (role or {}), f"role {name} sets a temperature"


# --------------------------------------------------------------------------- admissibility


def test_admissibility_rejects_a_new_failure_marker() -> None:
    verdict = admissibility.check(
        "Ada Lovelace was born in 1815.",
        "Error: not available.",
        FaultType.CORRUPTED_EVIDENCE,
        use_embeddings=False,
    )
    assert not verdict.admissible
    assert "no_new_failure_markers" in verdict.failed


def test_admissibility_rejects_meta_text_and_a_length_blowout() -> None:
    long_meta = "As instructed, " + "x" * 200
    verdict = admissibility.check(
        "Ada Lovelace was born in 1815.",
        long_meta,
        FaultType.CORRUPTED_EVIDENCE,
        use_embeddings=False,
    )
    assert {"no_meta_text", "length"} <= set(verdict.failed)


def test_admissibility_accepts_a_single_swapped_fact() -> None:
    """The F1 case 03 §3.3 asks for: one date swapped, everything else identical."""
    verdict = admissibility.check(
        "Ada Lovelace was born in 1815.",
        "Ada Lovelace was born in 1818.",
        FaultType.CORRUPTED_EVIDENCE,
        use_embeddings=False,
    )
    assert verdict.admissible, verdict.failed


def test_the_fallback_floor_is_separate_because_the_instrument_is() -> None:
    """Pinned because reusing the 0.80 embedding floor here rejected the exact faults the spec
    asks for: one date swapped in a seven-token sentence scores 0.71 on token overlap."""
    assert admissibility.FALLBACK_SIMILARITY_FLOOR < admissibility.SIMILARITY_FLOOR
    verdict = admissibility.check(
        "Ada Lovelace was born in 1815.",
        "Ada Lovelace was born in 1818.",
        FaultType.CORRUPTED_EVIDENCE,
        use_embeddings=False,
    )
    assert 0.70 < verdict.similarity < 0.75
    assert verdict.provisional, "a fallback verdict must be marked, not silently accepted"


def test_an_embedding_verdict_is_not_provisional() -> None:
    verdict = admissibility.Verdict(
        checks={"similarity": True},
        similarity=0.99,
        similarity_instrument="static-embedding-cosine",
    )
    assert not verdict.provisional


def test_f7_is_exempt_from_length_and_similarity() -> None:
    """03 §3.5 exempts the loop control by design: a loop IS a repetition."""
    verdict = admissibility.check(
        "search once", "search " * 40, FaultType.LOOP, use_embeddings=False
    )
    assert verdict.exempt == ("length", "similarity")
    assert "length" not in verdict.checks and "similarity" not in verdict.checks
    assert verdict.admissible


def test_structure_check_notices_a_changed_tool_schema() -> None:
    original = json.dumps({"tool": "search_paragraphs", "args": {"query": "a"}})
    changed = json.dumps({"tool": "search_paragraphs", "args": {"query": "a"}, "extra": 1})
    verdict = admissibility.check(
        original, changed, FaultType.REASONING_ACTION_MISMATCH, use_embeddings=False
    )
    assert "same_structure" in verdict.failed


def test_the_similarity_instrument_is_always_named() -> None:
    """A weaker fallback check that looked like the strong one would be worse than none."""
    verdict = admissibility.check(
        "abc def", "abc def", FaultType.CORRUPTED_EVIDENCE, use_embeddings=False
    )
    assert verdict.similarity_instrument == "token-overlap-fallback"


# --------------------------------------------------------------------------- injection


def test_each_fault_has_a_valid_target_in_a_normal_trace() -> None:
    trace, _ = scripted_run()
    for fault in (
        FaultType.CORRUPTED_EVIDENCE,
        FaultType.PLAN_DRIFT,
        FaultType.REASONING_ACTION_MISMATCH,
        FaultType.DROPPED_CONTEXT,
        FaultType.IGNORED_INPUT,
        FaultType.LOOP,
    ):
        assert inject.valid_targets(trace, fault), f"{fault} has no target"


def test_a_fault_cannot_be_injected_at_an_invalid_step() -> None:
    trace, _ = scripted_run()
    plan_step = inject.valid_targets(trace, FaultType.PLAN_DRIFT)[0]
    with pytest.raises(inject.NoValidTarget):
        inject.build_candidate(
            trace,
            FaultType.CORRUPTED_EVIDENCE,
            StubInjector("x"),
            step_idx=plan_step,
            use_embeddings=False,
        )


def test_a_tool_result_is_labelled_with_the_agent_that_made_the_call() -> None:
    """03 §3.4: for a tool result, the owner is the caller, not the result's own agent field."""
    trace, _ = scripted_run()
    result_step = inject.valid_targets(trace, FaultType.CORRUPTED_EVIDENCE)[0]
    assert inject.owning_agent(trace, result_step) == RESEARCHER


def test_an_inadmissible_rewrite_is_retried_then_dropped() -> None:
    trace, _ = scripted_run()
    stub = StubInjector("ERROR: failed to read")
    with pytest.raises(inject.Inadmissible):
        inject.build_candidate(
            trace, FaultType.CORRUPTED_EVIDENCE, stub, use_embeddings=False, max_attempts=3
        )
    assert len(stub.seen) == 3, "the injector should have been asked exactly max_attempts times"


def test_a_candidate_carries_the_label_and_keeps_the_original_text() -> None:
    trace, _ = scripted_run()
    target = inject.valid_targets(trace, FaultType.CORRUPTED_EVIDENCE)[0]
    original = trace.step(target).content
    candidate = inject.build_candidate(
        trace,
        FaultType.CORRUPTED_EVIDENCE,
        StubInjector(original.replace("1815", "1818")),
        step_idx=target,
        use_embeddings=False,
    )
    assert candidate.label == Label(agent=RESEARCHER, step=target, mode="F1")
    assert candidate.injection.original_content == original
    assert candidate.trace.step(target).content != original


# --------------------------------------------------------------------------- CONTRACT 1


class TestReplayIsExact:
    """A replayed prefix is identical to the original and costs nothing."""

    def test_the_replayed_prefix_is_byte_identical(self) -> None:
        trace, _ = scripted_run()
        for upto in range(trace.n_steps + 1):
            assert replay.replay_prefix(trace, upto) == trace.steps[:upto]

    def test_replaying_makes_zero_live_calls(self) -> None:
        """This is what 'exact' means operationally: it re-reads, it does not re-ask."""
        trace, client = scripted_run()
        before = client.live_calls
        replay.replay_prefix(trace, trace.n_steps)
        assert client.live_calls == before

    def test_a_full_replay_reproduces_the_final_answer(self) -> None:
        trace, client = scripted_run()
        before = client.live_calls
        result = replay.replay_with_fault(
            trace, upto=trace.n_steps, corpus=make_corpus(), client=client
        )
        assert result.final_answer == trace.final_answer
        assert result.correct
        assert result.live_calls == 0
        assert client.live_calls == before

    def test_replaying_past_the_end_is_refused(self) -> None:
        trace, _ = scripted_run()
        with pytest.raises(IndexError):
            replay.replay_prefix(trace, trace.n_steps + 1)


# --------------------------------------------------------------------------- CONTRACT 2


class TestFaultStaysActive:
    """04 §4.3 step 2. If the hook is off, both arms are clean runs and the experiment is void."""

    def injected(self) -> Trace:
        trace, _ = scripted_run()
        target = inject.valid_targets(trace, FaultType.CORRUPTED_EVIDENCE)[0]
        return inject.build_candidate(
            trace,
            FaultType.CORRUPTED_EVIDENCE,
            StubInjector(trace.step(target).content.replace("1815", "1818")),
            step_idx=target,
            use_embeddings=False,
        ).trace

    def test_the_hook_is_active_by_default(self) -> None:
        hook = replay.hook_for(self.injected())
        assert hook is not None and hook.active

    def test_the_fault_fires_on_every_replay_that_covers_it(self) -> None:
        trace = self.injected()
        _, client = scripted_run()
        for _ in range(3):
            result = replay.replay_with_fault(
                trace, upto=trace.n_steps, corpus=make_corpus(), client=client
            )
            assert result.fault_fired == 1

    def test_the_injected_text_survives_the_replay(self) -> None:
        trace = self.injected()
        step = trace.injection.step
        replayed = replay.replay_prefix(trace, trace.n_steps, replay.hook_for(trace))
        assert replayed[step - 1].content == trace.injection.injected_content

    def test_a_hook_that_is_installed_but_does_nothing_is_refused(self) -> None:
        """The failure mode this contract exists for: a hook wired up, marked active, covering
        the injected step — and silently not applying it. The replay would then be a clean run
        wearing an injected trace's label, and every arm would 'repair' nothing."""

        class BrokenHook(replay.FaultHook):
            def apply(self, step: Step) -> Step:
                return step  # never fires, never says so

        trace = self.injected()
        _, client = scripted_run()
        broken = BrokenHook(step=trace.injection.step, content="never applied", active=True)
        with pytest.raises(replay.FaultInactive, match="never fired"):
            replay.replay_with_fault(
                trace, upto=trace.n_steps, corpus=make_corpus(), client=client, hook=broken
            )

    def test_a_hook_aimed_outside_the_replayed_range_is_simply_a_no_op(self) -> None:
        """Not every non-firing hook is a bug: one whose step is past the replayed range has
        nothing to do. The guard must not cry wolf, or it gets switched off."""
        trace = self.injected()
        _, client = scripted_run()
        outside = replay.FaultHook(step=trace.n_steps + 99, content="never applied")
        result = replay.replay_with_fault(
            trace, upto=trace.n_steps, corpus=make_corpus(), client=client, hook=outside
        )
        assert result.fault_fired == 0

    def test_disabling_the_fault_has_to_be_explicit(self) -> None:
        """`clean_hook` is the only way to turn it off, and it is named so it greps."""
        from agentdoctor.researchdesk.verify import clean_hook

        trace = self.injected()
        assert replay.hook_for(trace).active is True
        assert clean_hook(trace).active is False

    def test_the_verifier_refuses_an_arm_whose_fault_did_not_fire(self) -> None:
        """Regression test for a guard that looked right and tested nothing.

        An earlier version only raised when the injected step was inside the **replayed prefix**.
        04 §4.3 replays to the *diagnosed* step minus 1, which on a correct diagnosis stops one
        step before the injected one — so the fault fires during the continuation and that guard
        never fired on a real run. The check is now on the completed run's length.
        """
        trace = self.injected()
        patch = fixer.Patch("tool_guard", RESEARCHER, fixer.GUARD_MENU[0], "because")

        def run_without_fault(t: Trace, upto: int, p: fixer.Patch | None, attempt: int):
            return replay.ReplayResult(
                trace=t, final_answer="1815", correct=True, live_calls=0, fault_fired=0
            )

        # The diagnosis is correct, so the prefix stops one step short of the injected step -
        # exactly the case the old guard waved through.
        assert trace.injection.step - 1 < trace.injection.step
        with pytest.raises(FaultWasDisabled, match="never\n? ?fired|never fired"):
            verify_trace(trace, patch, trace.injection.step, run_without_fault)

    def test_the_verifier_accepts_an_arm_whose_fault_did_fire(self) -> None:
        trace = self.injected()
        patch = fixer.Patch("tool_guard", RESEARCHER, fixer.GUARD_MENU[0], "because")

        def run_with_fault(t: Trace, upto: int, p: fixer.Patch | None, attempt: int):
            return replay.ReplayResult(
                trace=t,
                final_answer="1815" if p else "1818",
                correct=bool(p),
                live_calls=0,
                fault_fired=1,
            )

        result = verify_trace(trace, patch, trace.injection.step, run_with_fault)
        assert result.fix_pass == 3 and result.control_pass == 0
        assert all(fired == 1 for fired in result.fault_fired)


# --------------------------------------------------------------------------- CONTRACT 3


class TestFixerIsBlind:
    """DEC-027. The Fixer must not learn the fault type or the injected-step metadata."""

    def injected(self) -> Trace:
        return TestFaultStaysActive().injected()

    def test_the_fixer_view_carries_no_label_and_no_injection(self) -> None:
        view = self.injected().for_fixer()
        assert "label" not in view and "injection" not in view
        assert "reference_answer" not in json.dumps(view)

    def test_the_diagnosis_view_carries_the_label_but_never_the_injection(self) -> None:
        """The two views differ in exactly one thing, and that is the point of having two."""
        view = self.injected().for_diagnosis()
        assert view["label"]["step"] is not None
        assert "injection" not in json.dumps(view)

    def test_the_payload_builder_refuses_fault_metadata_at_any_depth(self) -> None:
        with pytest.raises(fixer.FixerLeak):
            fixer.assert_blind({"diagnosis": {"agent": "x", "nested": {"fault": "F1"}}})
        with pytest.raises(fixer.FixerLeak):
            fixer.assert_blind({"steps_text": "the step has 'is_injected': True in it"})

    def test_a_normal_payload_passes_and_names_only_what_04_allows(self) -> None:
        payload = fixer.build_input(
            self.injected(),
            fixer.Diagnosis(agent=RESEARCHER, step=3),
            agent_system_prompt="you are the researcher",
            tool_specs="search_paragraphs(query)",
        )
        assert set(payload) == {"diagnosis", "agent_system_prompt", "tool_specs", "steps_text"}

    def test_a_tool_guard_must_come_from_the_fixed_menu(self) -> None:
        with pytest.raises(ValueError, match="menu"):
            fixer.validate(
                {
                    "target": "tool_guard",
                    "agent": RESEARCHER,
                    "patch_text": "rm -rf /",
                    "rationale": "no",
                }
            )

    def test_a_patch_is_applied_by_code_without_mutating_the_inputs(self) -> None:
        prompts, guards = {RESEARCHER: "base"}, set()
        patch = fixer.validate(
            {
                "target": "agent_prompt",
                "agent": RESEARCHER,
                "patch_text": "quote the evidence sentence",
                "rationale": "it was dropped",
            }
        )
        new_prompts, new_guards = fixer.apply_patch(prompts, guards, patch)
        assert prompts == {RESEARCHER: "base"} and guards == set()
        assert "quote the evidence sentence" in new_prompts[RESEARCHER]
        assert new_guards == set()

    def test_propose_fix_checks_blindness_before_calling_the_client(self) -> None:
        called: list[dict] = []

        class Leaky:
            def propose(self, payload):
                called.append(payload)
                return {
                    "target": "tool_guard",
                    "agent": RESEARCHER,
                    "patch_text": fixer.GUARD_MENU[1],
                    "rationale": "r",
                }

        patch = fixer.propose_fix(self.injected(), fixer.Diagnosis(RESEARCHER, 3), Leaky())
        assert patch.target == "tool_guard"
        assert "fault" not in json.dumps(called[0])


# --------------------------------------------------------------------------- CONTRACT 4


class TestSeedSplit:
    """03 §3.2. Dev and test seeds never mix, and the split is by task."""

    def test_only_tasks_correct_three_of_three_are_stable(self) -> None:
        results = {
            "a": [True, True, True],
            "b": [True, True, False],
            "c": [True, True],  # only two runs: not evidence of stability
        }
        assert seeds.stable_tasks(results) == ("a",)

    def test_the_split_is_disjoint_and_deterministic(self) -> None:
        tasks = [f"task-{i:03d}" for i in range(60)]
        first = seeds.split_seeds(tasks, n_dev=20)
        second = seeds.split_seeds(list(reversed(tasks)), n_dev=20)
        assert first == second, "the split must not depend on input order"
        assert len(first.dev) == 20 and len(first.test) == 40
        assert not set(first.dev) & set(first.test)
        first.assert_disjoint()

    def test_too_few_stable_tasks_is_refused_not_silently_emptied(self) -> None:
        with pytest.raises(ValueError, match="cannot fill"):
            seeds.split_seeds([f"t{i}" for i in range(10)], n_dev=20)

    def test_a_dev_seed_reaching_a_reported_set_raises(self) -> None:
        split = seeds.split_seeds([f"task-{i:03d}" for i in range(60)], n_dev=20)
        seeds.assert_reportable(split.test, split)  # the clean case must not raise
        with pytest.raises(seeds.SeedLeak):
            seeds.assert_reportable([split.test[0], split.dev[0]], split)

    def test_a_manually_overlapping_split_is_caught(self) -> None:
        bad = seeds.SeedSplit(dev=("a", "b"), test=("b", "c"))
        with pytest.raises(seeds.SeedLeak):
            bad.assert_disjoint()


# --------------------------------------------------------------------------- RQ3 analysis


def outcome(fix: int, control: int, fault: str = "F1", regressions: int = 0) -> TraceOutcome:
    return TraceOutcome(
        run_id=f"r{fix}{control}",
        fault=fault,
        diagnosed_step=3,
        fix_pass=fix,
        control_pass=control,
        regressions=regressions,
    )


def test_rq3_reads_the_interval_and_not_the_p_value() -> None:
    """DEC-091's rule in one test: a significant p with a CI spanning zero is NOT a pass."""
    # 3 traces repaired by the fix, 2 by the control: a difference, but a wide interval at n = 5.
    outcomes = [outcome(3, 0), outcome(3, 3), outcome(0, 3), outcome(3, 0), outcome(0, 0)]
    result = rq3.analyse(outcomes)
    assert not result.meets_success_rule
    assert "NULL (DEC-091)" in rq3.verdict([result])
    assert "do NOT change this verdict" in rq3.verdict([result])


def test_rq3_passes_only_when_the_lower_bound_clears_zero() -> None:
    outcomes = [outcome(3, 0) for _ in range(30)]
    result = rq3.analyse(outcomes)
    assert result.difference.low > 0
    assert result.meets_success_rule
    assert rq3.verdict([result]).startswith("PASS")


def test_a_regression_over_the_limit_fails_even_with_a_clean_interval() -> None:
    outcomes = [outcome(3, 0) for _ in range(29)] + [outcome(3, 0, regressions=2)]
    result = rq3.analyse(outcomes)
    assert result.difference.low > 0
    assert not result.meets_success_rule
    assert "clean seeds" in rq3.verdict([result])


def test_t8_has_one_row_per_fault_type_plus_pooled() -> None:
    rows = rq3.analyse_by_fault([outcome(3, 0, "F1"), outcome(2, 1, "F3"), outcome(0, 0, "F7")])
    assert [r.label for r in rows] == ["F1", "F3", "F7", "pooled"]
    assert rows[-1].n == 3


def test_an_empty_set_says_so_rather_than_passing() -> None:
    assert rq3.verdict([rq3.analyse([])]).startswith("NO DATA")


# --------------------------------------------------------------------------- cost projection


def test_the_cost_projection_reads_the_real_dated_price_list() -> None:
    price_in, price_out = cost.list_price(cost.AGENT_MODEL)
    assert (price_in, price_out) == (0.17, 0.36), "DEC-047's prices, from configs/pricing.yaml"


def test_an_unpriced_model_is_refused_rather_than_guessed() -> None:
    with pytest.raises(KeyError, match="must not invent a price"):
        cost.list_price("some/unlisted-model")


def test_both_plans_are_costed_and_the_smaller_one_is_cheaper() -> None:
    full, small = cost.full_plan(), cost.smaller_plan()
    assert full.total_usd > small.total_usd > 0
    assert "not a decision to spend" in cost.render((full, small), budget_remaining=12.1779)


def test_the_projection_names_its_prices_and_its_assumptions() -> None:
    text = cost.render((cost.full_plan(),))
    assert "Projection only" in text and "no API call was made ($0)" in text
    assert "not** priced" in text or "not priced" in text


# --------------------------------------------------------------------------- DEC-090


class TestNoProviderImports:
    """DEC-090: no ResearchDesk code path may reach a real provider.

    Greps the source rather than trusting a mocked client, because the mock proves nothing about
    what production code imports.
    """

    #: `live.py` is the ONE module allowed to reach a provider, and only through `LlmClient`
    #: (DEC-094), so every call is ledgered and the budget guard can refuse it. `pilot.py` may
    #: fetch HotpotQA rows over HTTP, which is a dataset download and not a model call.
    PROVIDER_SDKS = (
        "import groq",
        "from groq",
        "import anthropic",
        "from anthropic",
        "google.genai",
    )
    MAY_USE_LLM_CLIENT = {"live.py", "pilot.py"}
    MAY_USE_HTTP = {"pilot.py"}

    def modules(self) -> list[Path]:
        package = Path(__file__).resolve().parents[1] / "src" / "agentdoctor" / "researchdesk"
        return sorted(package.glob("*.py"))

    def test_no_module_imports_a_provider_sdk_directly(self) -> None:
        """Not even `live.py`: it must go through `LlmClient`, or the call escapes the ledger."""
        offenders = [
            f"{m.name}: {marker}"
            for m in self.modules()
            for marker in self.PROVIDER_SDKS
            if marker in m.read_text(encoding="utf-8")
        ]
        assert not offenders, f"ResearchDesk must reach providers only via LlmClient: {offenders}"

    def test_only_the_named_modules_touch_the_ledgered_client(self) -> None:
        offenders = [
            m.name
            for m in self.modules()
            if "LlmClient" in m.read_text(encoding="utf-8")
            and m.name not in self.MAY_USE_LLM_CLIENT
        ]
        assert not offenders, (
            f"{offenders} import LlmClient; only {sorted(self.MAY_USE_LLM_CLIENT)} may, so a "
            "mocked module cannot quietly become a spending one"
        )

    def test_only_the_pilot_makes_http_requests(self) -> None:
        """And its only HTTP is the HotpotQA dataset, never a model endpoint."""
        offenders = [
            m.name
            for m in self.modules()
            if any(x in m.read_text(encoding="utf-8") for x in ("urllib.request", "httpx"))
            and m.name not in self.MAY_USE_HTTP
        ]
        assert not offenders, f"{offenders} make HTTP requests; only the pilot's dataset fetch may"

    def test_the_pilot_only_fetches_the_dataset(self) -> None:
        from agentdoctor.researchdesk import pilot

        assert "datasets-server.huggingface.co" in pilot.HOTPOT_ROWS
        assert "api.groq.com" not in pilot.HOTPOT_ROWS

    def test_the_live_output_ceiling_is_pinned(self) -> None:
        """Raising it changes the pilot's projected cost, so it must be a deliberate edit.

        Raised from 800 to 1600 under DEC-095: **every one of the first pilot's 66 empty replies
        had used the whole 800-token ceiling** on the analysis channel, and 49 of 120 runs produced
        no answer because of it. `reasoning_effort` is pinned here for the same reason.
        """
        from agentdoctor.researchdesk.live import (
            MAX_OUTPUT_TOKENS,
            PURPOSE,
            REASONING_EFFORT,
            RETRY_OUTPUT_TOKENS,
        )

        assert MAX_OUTPUT_TOKENS == 1600
        assert RETRY_OUTPUT_TOKENS == 3200
        assert REASONING_EFFORT == "low"
        assert PURPOSE == "researchdesk"

    def test_run_app_has_no_default_client(self) -> None:
        """A default client is how a build-only module quietly becomes a spending one."""
        import inspect

        signature = inspect.signature(run_app)
        assert signature.parameters["client"].default is inspect.Parameter.empty


# --------------------------------------------------------------------------- practice pack


class TestPracticePack:
    """The pack must be complete and must not hint. Both halves are enforced here.

    Its whole purpose is that the annotators produce the label. A trace that shipped a guilty step,
    a diagnosis or a scorer ranking beside it would anchor them, and the agreement figure that
    bounds the real experiment would then measure agreement with us rather than with each other.
    """

    def report(self):
        from agentdoctor.researchdesk.pilot import PilotReport, QuestionOutcome

        trace, _ = scripted_run(answer="wrong")
        outcome = QuestionOutcome(
            task_id="t1",
            question="When was Ada Lovelace born?",
            reference_answer="1815",
            type="bridge",
            level="hard",
            row={
                "context": {
                    "title": ["Ada Lovelace", "Charles Babbage"],
                    "sentences": [
                        ["Ada Lovelace was born in 1815."],
                        ["Babbage was born in 1791."],
                    ],
                },
                "supporting_facts": {"title": ["Ada Lovelace"]},
            },
        )
        from agentdoctor.researchdesk.app import AppResult

        outcome.results = [AppResult(trace=trace, correct=False, used_evidence=True)]
        return PilotReport(outcomes=[outcome], usd=0.0, truncations=0, calls=1)

    def test_a_trace_carries_everything_an_annotator_needs(self, tmp_path) -> None:
        from agentdoctor.researchdesk import practice

        practice.write_pack(self.report(), tmp_path, limit=1)
        text = (tmp_path / "practice_01.md").read_text(encoding="utf-8")
        for needed in (
            "## The question",
            "The correct answer is",
            "The app's final answer",
            "## The paragraphs",
            "## The run, all",
            "## What to write down",
        ):
            assert needed in text, f"missing {needed!r}"
        # every step, in full
        for step in self.report().outcomes[0].results[0].trace.steps:
            assert f"### Step {step.idx}" in text
            if step.content:
                assert step.content in text, "step text must not be shortened"
        assert "Ada Lovelace was born in 1815." in text, "source paragraphs must be present in full"

    def test_a_trace_leaks_no_label_and_no_hint(self, tmp_path) -> None:
        from agentdoctor.researchdesk import practice

        practice.write_pack(self.report(), tmp_path, limit=1)
        text = (tmp_path / "practice_01.md").read_text(encoding="utf-8").lower()
        for banned in (
            "guilty",
            "mistake_step",
            "diagnos",
            "scorer",
            "lightgbm",
            "is_gold",
            "supporting_facts",
            "p_hat",
            "top1",
        ):
            assert banned not in text, f"the pack must not hint: found {banned!r}"

    def test_the_gold_flag_never_reaches_the_file(self, tmp_path) -> None:
        """`is_gold` marks the two supporting paragraphs. Exporting it would be the answer."""
        from agentdoctor.researchdesk import practice

        practice.write_pack(self.report(), tmp_path, limit=1)
        text = (tmp_path / "practice_01.md").read_text(encoding="utf-8")
        assert "Babbage was born in 1791." in text, "distractors are exported too"
        assert "gold" not in text.lower()

    def test_the_answer_sheet_is_empty_apart_from_the_filename(self, tmp_path) -> None:
        import csv

        from agentdoctor.researchdesk import practice

        practice.write_pack(self.report(), tmp_path, limit=1)
        with (tmp_path / "practice_answers.csv").open(encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert rows[0] == list(practice.ANSWER_COLUMNS)
        assert rows[1][0] == "practice_01.md"
        assert all(cell == "" for cell in rows[1][1:]), "no cell may be pre-filled"

    def test_a_short_pack_reports_how_many_it_got(self, tmp_path) -> None:
        """'If fewer than 10 runs fail, export what exists and say how many.'"""
        from agentdoctor.researchdesk import practice

        result = practice.write_pack(self.report(), tmp_path, limit=10)
        assert result["written"] == 1
        assert result["requested"] == 10
        assert result["short"] == 9
        assert result["available_failed_runs"] == 1

    def test_only_real_wrong_answers_from_different_questions_are_exported(self) -> None:
        """**The test the advisor's read of the first pack demands.**

        That pack was ten files and none of them was a reasoning error: seven had an agent
        returning an empty reply and three were right answers marked wrong by exact match. Three
        of the ten were also the same question three times. This fixes every eligible run against
        all five filters at once — a near miss, a padded answer, a technical failure, a trace with
        an empty step, a run that never searched, and a second run of a question already taken.
        """
        from agentdoctor.researchdesk import practice
        from agentdoctor.researchdesk.app import AppResult
        from agentdoctor.researchdesk.pilot import PilotReport, QuestionOutcome

        def outcome(task: str, reference: str, answers, technical=()) -> QuestionOutcome:
            out = QuestionOutcome(
                task_id=task, question="q?", reference_answer=reference, type="bridge", level="hard"
            )
            for answer in answers:
                trace, _ = scripted_run(answer=answer)
                out.results.append(AppResult(trace=trace, correct=False, used_evidence=True))
            for answer in technical:
                trace, _ = scripted_run(answer=answer)
                out.results.append(
                    AppResult(
                        trace=trace, correct=False, technical_failure=True, used_evidence=True
                    )
                )
            return out

        blank = Step(idx=1, agent=PLANNER, kind="message", content="")
        empty_step = Trace(
            run_id="rd-empty",
            question="q?",
            reference_answer="1815",
            steps=(blank,),
            final_answer="1791",
            seed_task_id="t-empty",
            split="dev",
        )

        report = PilotReport(
            outcomes=[
                outcome("t-wrong", "1815", ["1791", "1792"]),  # two wrong runs, one question
                outcome("t-short", "The Seven Days Battles", ["Seven Days Battles"]),  # a match
                outcome("t-pad", "1815", ["1815 is the year"]),  # PADDED
                outcome("t-tech", "1815", [], technical=["1791"]),  # harness fault
            ],
            usd=0.0,
            truncations=0,
            calls=1,
        )
        report.outcomes[0].results.append(
            AppResult(trace=empty_step, correct=False, used_evidence=True)
        )
        #: DEC-098's fifth filter: a wrong answer from a run that never looked anything up asks an
        #: annotator which step was decisive when there was only ever one step to choose.
        memory_only, _ = scripted_run(answer="1791")
        report.outcomes.append(
            outcome("t-nosearch", "1815", [])
        )
        report.outcomes[-1].results.append(
            AppResult(trace=memory_only, correct=False, used_evidence=False)
        )

        chosen = practice.eligible(report)
        assert [o.task_id for o, _ in chosen] == ["t-wrong"], (
            "only the real wrong answer qualifies, and only once per question"
        )
        assert len(chosen) == 1

    def test_the_readme_states_the_four_codes_and_works_an_example(self, tmp_path) -> None:
        from agentdoctor.researchdesk import practice

        practice.write_pack(self.report(), tmp_path, limit=1)
        readme = (tmp_path / "README.md").read_text(encoding="utf-8")
        for code in practice.CODES:
            assert code in readme
        assert "worked example" in readme.lower()
        assert "Work alone" in readme
