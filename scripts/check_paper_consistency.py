"""Do the paper's own sections agree with each other? $0, no API call, no network.

**Why this exists, and how it differs from `check_paper_claims.py`.** That script checks
*provenance*: every substantive number appears in the `reports/` file it is supposed to come from.
It cannot catch a number that is wrong in **one section and right in another**, because it only asks
whether the value exists somewhere in the paper. Two such disagreements have already shipped here:

* §3.4 of the draft said **37 of 184** out-of-domain prompts are trimmed while §7 said the measured
  **9 of 184** — the estimate survived in one section after the other was corrected.
* Limitation 3 said *"up to 8.2 points of the scorer's recall is attributable to one string"* and
  *"the calibration set's cleanliness is luck of sampling"*, while §5.1/§5.2 showed the scorer gains
  **+1.8** when the flagged runs are removed, and every clean split is clean **by construction**.

So this checks **internal agreement**: a quantity restated in two places must carry the same value,
and a retracted phrasing must not reappear.

**What a hit means.** A `VALUE` hit is a real disagreement: fix the section that is wrong. A
`RETRACTED` hit means a phrasing the evidence contradicts is back in the text. Lines that *quote* a
retracted phrasing in order to correct it are allowed, and must say so **in the same paragraph** —
the allowance is a literal marker from `QUOTING_MARKERS`, so an accidental reintroduction, which
will not carry one, still fails.

Usage: `uv run python scripts/check_paper_consistency.py` — exits non-zero on any hit.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
#: `docs/RESULTS.md` holds the detailed result sections that used to live in `README.md`
#: (26 Dec 2026). It is checked here for the same reason the README is: moving prose out of the
#: front page must not move it out of the checker's reach.
#: `docs/RELATED_WORK.md` holds the novelty correction itself (26 Dec 2026) and is the one file
#: whose whole subject is a withdrawn claim, so it is the last one that may go unchecked.
FILES = (
    "docs/paper/submission.md",
    "docs/paper/draft.md",
    "README.md",
    "docs/RESULTS.md",
    "docs/RELATED_WORK.md",
)

#: A paragraph containing one of these may also contain a retracted phrasing, because it is naming
#: that phrasing in order to correct or disown it. **Every marker is itself a negation**, so a
#: reintroduced claim cannot hide behind one: writing "no published study routes…" without also
#: writing that it is not true, is withdrawn, or that we claim no priority still fails.
QUOTING_MARKERS = (
    "an earlier draft",
    "rather than *pre-registered*",
    "withdrawn",
    "it was recorded as",
    "is not the first",
    "that is not true",
    "no priority claim",
)


@dataclass(frozen=True)
class Fact:
    """One quantity the paper states in more than one place. Every statement must agree."""

    label: str
    pattern: str
    value: str
    source: str


@dataclass(frozen=True)
class Retracted:
    """A phrasing the measured evidence contradicts. It must not reappear unquoted."""

    pattern: str
    why: str


#: Values come from `reports/`, never from the papers themselves.
FACTS: tuple[Fact, ...] = (
    Fact(
        "trimmed out-of-domain prompts",
        r"\*{0,2}(\d+) of 184\*{0,2} (?:Test A )?(?:runs|prompts)[^.]{0,60}?trim",
        "9",
        "reports/m4_results.md",
    ),
    Fact("untrimmed remainder", r"(?:the )?(\d+) untrimmed", "175", "reports/m4_results.md"),
    Fact(
        "scorer gain when flagged runs are removed",
        r"moves the (?:frozen )?scorer \*{0,2}up\*{0,2} (\d\.\d)",
        "1.8",
        "reports/rq1_baselines.md",
    ),
    Fact(
        "leak share, validation",
        r"(\d\.\d)% of (?:our )?validation(?: runs| split)",
        "8.2",
        "reports/rq1_baselines.md",
    ),
    Fact(
        "guilty step visible to the arms, out of domain",
        r"(?:only )?\*{0,2}(\d\d\.\d)%\*{0,2} of runs, against 96",
        "65.7",
        "reports/m4_exploratory.md",
    ),
    Fact(
        "both arms wrong, out of domain",
        r"\*{0,2}(\d+) of 184\*{0,2} (?:out-of-domain |Test A )?runs are (?:answered )?wrong",
        "107",
        "reports/m4_exploratory.md",
    ),
    Fact(
        "no-scorer policy accuracy, out of domain",
        r"no-scorer[^.]{0,80}?(\d\d\.\d)%|scores \*{0,2}(\d\d\.\d)%\*{0,2} out of domain \(9\.8",
        "23.9",
        "reports/m4_exploratory.md",
    ),
)

RETRACTED: tuple[Retracted, ...] = (
    Retracted(
        r"8\.2 points[^.\n]{0,80}attributable",
        "the scorer gains +1.8 when the flagged runs are removed, so the 8.2 figure is the "
        "leak detector's gain over the position prior, not inflation in our numbers",
    ),
    Retracted(
        r"luck of sampling",
        "every clean split is clean by construction: the two leaking frameworks are entirely "
        "single-agent and are structurally excluded from any multi-agent sample",
    ),
    Retracted(
        r"the failure is in the \*?transfer of the (?:signal|evidence)\*?(?! as a whole)",
        "a policy with no scorer-derived signals also fails to beat its rate-matched control out "
        "of domain, so the signal SET is what did not transfer; the scorer is not established as "
        "the cause",
    ),
    Retracted(
        r"the scorer signals do carry information",
        "withdrawn: rate-matched, both policies are at or below chance out of domain",
    ),
    Retracted(
        r"\bpre-regist(?:ered|ration|rations)\b",
        "the plan was fixed in our own version-controlled log, not an external registry, so the "
        "paper says 'pre-specified'",
    ),
    #: DEC-092. arXiv:2612.08485 (5 Dec 2026) gates an LLM judge on the same 184 Who&When runs,
    #: with a cheap-to-strong cascade (its §5.5.5), a random gate (§5.5.4) and a threshold fixed in
    #: advance (§3.3). Every claim below was false the day it was written and must not return.
    Retracted(
        r"no published study routes|no study of cheap-to-strong",
        "WITHDRAWN by DEC-092: arXiv:2612.08485 §5.5.5 publishes a cheap-judge-to-strong-judge "
        "cascade for failure attribution on the same benchmark",
    ),
    Retracted(
        r"first escalation policy for failure attribution|first cost-aware (gating|escalation) "
        r"study",
        "WITHDRAWN by DEC-092: we claim no priority. The remaining difference is a learned policy, "
        "both models priced, and planted as well as natural errors",
    ),
    Retracted(
        r"this question has not been studied for\s+failure attribution|"
        r"has not been applied to failure attribution|"
        r"not for \*diagnosing\* them\.",
        "WITHDRAWN by DEC-092: cost-aware gating HAS been studied for failure attribution; say "
        "what is different instead of what is absent",
    ),
    Retracted(
        r"to our knowledge,? (no|this is the first)",
        "WITHDRAWN by DEC-092: a 'to our knowledge' hedge on a claim we now know to be false is "
        "not a hedge. State the difference, not the absence",
    ),
    #: 25 Dec 2026. Scorer v3's selected mix trains on **482 injected runs against 215 natural
    #: ones**, so it was never "a scorer trained on a corpus of natural failures" and the step from
    #: v1 to v3 added natural failures to a planted corpus rather than exchanging one origin for
    #: the other. Both claims below were in an earlier draft of Appendix K.2 and are withdrawn.
    Retracted(
        r"the operative variable is (?:the )?\*{0,2}corpus|"
        r"corpus,? not the fault's origin|"
        r"\bcorpus bought everything\b|"
        r"changing the corpus bought",
        "WITHDRAWN 25 Dec 2026: scorer v3's training set is 482 injected runs to 215 natural, and "
        "the corpora differ in length, roles, task mix and harness too, so the experiment does "
        "not separate fault origin from corpus in EITHER direction",
    ),
    Retracted(
        r"(?:trained|training) on a (?:published )?corpus of \*?natural\*? failures",
        "WITHDRAWN 25 Dec 2026: 482 of scorer v3's 697 training runs are PLANTED. Say 'an outside "
        "corpus that included natural failures'",
    ),
)


#: A global find-and-replace is the one edit that can destroy a sentence whose *subject* is the
#: word being replaced. It happened here: "we write **pre-specified** rather than *pre-registered*"
#: became "... rather than *pre-specified*", a tautology that survived two checkers and a reading,
#: because every individual replacement was correct. Matched over whitespace-normalised text, since
#: the broken phrase spanned a line break and a per-line scan missed it.
TAUTOLOGY = re.compile(
    r"\*{0,2}([A-Za-z][\w'-]{3,})\*{0,2}\s+(?:rather than|instead of|and not|not|over)\s+"
    r"\*{0,2}\1\*{0,2}\b",
    re.IGNORECASE,
)
DOUBLED_WORD = re.compile(r"\b(\w{4,})\s+\1\b", re.IGNORECASE)

#: The submission's main text has a length budget, and a budget nobody measures is a wish. Counted
#: from `## Abstract` to the appendix marker, over whitespace-separated tokens that contain a letter
#: or a digit — so markdown table pipes and emphasis markers are not counted as words.
#:
#: **Only `submission.md`.** `draft.md` is the longer internal version with reading notes and is
#: deliberately not held to this.
WORD_BUDGET_FILE = "docs/paper/submission.md"
#: Raised from 7,000 to 7,500 on 25 Dec 2026 by Rehman, to make room for the third dataset
#: (DEC-099). The budget is enforced rather than remembered for the same reason it was
#: introduced: the way a length limit is met is by moving detail to an appendix, never by
#: dropping a limitation or a negative result.
WORD_BUDGET = 7500
WORD_BUDGET_START = "## Abstract"
WORD_BUDGET_END = "## A. "
_WORDLIKE = re.compile(r"[A-Za-z0-9]")


def main_text_words(text: str) -> int:
    """Words in the submission's main text, appendices excluded."""
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith(WORD_BUDGET_START))
        end = next(i for i, line in enumerate(lines) if line.startswith(WORD_BUDGET_END))
    except StopIteration:  # pragma: no cover - a missing marker is reported by the caller
        return -1
    body = re.sub(r"[|*`>#]", " ", "\n".join(lines[start:end]))
    return sum(1 for token in body.split() if _WORDLIKE.search(token))


def main() -> int:
    problems: list[str] = []
    for rel in FILES:
        path = REPO / rel
        if not path.exists():
            problems.append(f"{rel}: MISSING")
            continue
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        #: Paragraph index per line, so an allowance marker anywhere in the paragraph counts.
        #: The marker is matched against the paragraph's **whitespace-normalised text**, not line
        #: by line: these files are hard-wrapped at 100 characters, so a marker phrase routinely
        #: straddles a line break and a per-line check silently fails to find it.
        para_of: list[int] = []
        para_lines: dict[int, list[str]] = {0: []}
        para = 0
        for line in lines:
            if not line.strip():
                para += 1
                para_lines.setdefault(para, [])
            para_of.append(para)
            para_lines.setdefault(para, []).append(line)
        allowed = {
            index: any(
                marker in re.sub(r"\s+", " ", " ".join(body)).lower()
                for marker in QUOTING_MARKERS
            )
            for index, body in para_lines.items()
        }

        for fact in FACTS:
            seen = {
                next(g for g in m.groups() if g is not None)
                for m in re.finditer(fact.pattern, text, re.IGNORECASE)
            }
            wrong = sorted(v for v in seen if v != fact.value)
            if wrong:
                problems.append(
                    f"VALUE  {rel}: '{fact.label}' is stated as {wrong} somewhere, but "
                    f"{fact.source} says {fact.value}"
                )

        for item in RETRACTED:
            for n, line in enumerate(lines, 1):
                if re.search(item.pattern, line, re.IGNORECASE) and not allowed[para_of[n - 1]]:
                    problems.append(f"RETRACTED  {rel}:{n}: {item.why}")

        flat = re.sub(r"\s+", " ", text)
        for match in TAUTOLOGY.finditer(flat):
            problems.append(
                f"TAUTOLOGY  {rel}: {match.group(0)[:60]!r} — a word contrasted with itself, "
                "which is what a global find-and-replace does to a sentence about that word"
            )
        for match in DOUBLED_WORD.finditer(flat):
            problems.append(f"DOUBLED  {rel}: {match.group(0)!r}")

    words = main_text_words((REPO / WORD_BUDGET_FILE).read_text(encoding="utf-8"))
    if words < 0:
        problems.append(f"{WORD_BUDGET_FILE}: could not find the main-text markers to count words")
    elif words > WORD_BUDGET:
        problems.append(
            f"LENGTH  {WORD_BUDGET_FILE}: main text is {words:,} words, over the {WORD_BUDGET:,} "
            "budget. Move detail to an appendix rather than dropping a limitation or a negative "
            "result"
        )

    print(
        f"checked {len(FILES)} files, {len(FACTS)} restated facts, {len(RETRACTED)} retractions, "
        f"plus tautologies, doubled words and the main text at {words:,} of "
        f"{WORD_BUDGET:,} words"
    )
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("every restated fact agrees; no retracted phrasing has reappeared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
