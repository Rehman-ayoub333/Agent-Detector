"""Answer matching for ResearchDesk (DEC-095). **Formatting is forgiven; reasoning is not.**

The first pilot scored HotpotQA exact match and reported 32.5% accuracy. Hand-checking **all 73
answered runs** of that pilot (not a sample — every run that produced an answer) showed that the
metric, not the app, was wrong on 18 of them: `Belleau Wood` against `The Battle of Belleau Wood`,
`276170` against `276,170 inhabitants`, `Virginia Woolf` against `Adeline Virginia Woolf`,
`Mondelez International` against `Mondelez International, Inc.`, `Istanbul` against
`Istanbul, Turkey`. **None of those is a reasoning error**, and a pilot that counts them as failures
measures its own answer format.

**The rule is written to be hard to be generous with**, because a loose matcher would manufacture
the result the pilot exists to measure. Every clause below is a *closed* transformation of the
reference — a fixed suffix list, the text before a comma, a subsequence that must still end on the
reference's last word — never a similarity score and never "the prediction mentions the answer".

**What it deliberately still scores wrong**, each verified against the stored pilot:

* `Teen Titans` for `Teen Titans Go!` — a prefix of the reference that names a *different*
  programme. Rejected because a short form has to keep the reference's final word.
* `3,364,000` for `3,384,569` — a number read off the wrong row. Rejected: numerals must be equal.
* `Sacred Planet was released first.` for `Sacred Planet` — correct, but padded. **Rejected on
  purpose.** Accepting "the prediction contains the reference" would also accept
  `Oz the Great and Powerful came after Sacred Planet` for a comparison question, which names the
  wrong film. Padding is counted and reported separately (`PADDED`) instead, and the Verifier prompt
  is what fixes it.
* `Ava DuVernay` for `Am Rong`, `Kraft Heinz` for `Mondelez`, `Mack` for `Jackson Storm`,
  `Shonen Jump` for `Rolling Stone`, `1.5 million` for `250 million` — plain wrong answers.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: Trailing company forms. Dropped from the reference so `Mondelez International` matches
#: `Mondelez International, Inc.` — the pilot produced exactly that, twice.
COMPANY_SUFFIXES = frozenset(
    {
        "inc",
        "incorporated",
        "ltd",
        "limited",
        "llc",
        "llp",
        "plc",
        "corp",
        "corporation",
        "co",
        "company",
        "sa",
        "ag",
        "nv",
        "gmbh",
        "pty",
    }
)

#: Trailing generational forms in a person's name. `Edward Franklin Albee III` -> `Edward Albee`.
NAME_SUFFIXES = frozenset({"jr", "sr", "i", "ii", "iii", "iv", "v"})

#: Longest short form accepted for a one-word reference: `Farrell` -> `J. G. Farrell` is 3 tokens.
#: A cap is needed because without one, a one-word reference would accept any sentence ending on it.
MAX_EXPANSION_TOKENS = 4


def normalise(text: str) -> str:
    """Lowercase; articles, punctuation, unicode spaces and thousands separators removed.

    ` ` (narrow no-break space) matters in practice, not in theory: the model wrote
    `Brad Silberling` and `J. G. Farrell`, and `NFKD` alone leaves it in place, so a
    correct answer compared unequal to itself.
    """
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(" " if unicodedata.category(ch) == "Zs" else ch for ch in text)
    text = text.lower()
    #: Thousands separators go before punctuation stripping, so `276,170` becomes one token
    #: `276170` rather than the two tokens `276 170`.
    text = re.sub(r"(?<=\d)[, ](?=\d\d\d\b)", "", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


def exact_match(predicted: str | None, reference: str) -> bool:
    """HotpotQA's own metric, kept so both figures can be reported side by side."""
    if predicted is None:
        return False
    return normalise(predicted) == normalise(reference)


def _variants(reference: str) -> list[list[str]]:
    """Acceptable forms of the reference. **Derived from the reference alone, never the answer.**"""
    base = normalise(reference).split()
    out: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add(tokens: list[str]) -> None:
        if tokens and tuple(tokens) not in seen:
            seen.add(tuple(tokens))
            out.append(tokens)

    add(base)
    #: The text before the first comma: `Istanbul, Turkey` -> `Istanbul`. Taken from the raw string
    #: because `normalise` has already removed the comma.
    head = normalise(str(reference).split(",")[0])
    if head:
        add(head.split())
    for variant in list(out):
        if len(variant) > 1 and variant[-1] in COMPANY_SUFFIXES | NAME_SUFFIXES:
            add(variant[:-1])
    return out


def _is_subsequence(small: list[str], large: list[str]) -> bool:
    it = iter(large)
    return all(token in it for token in small)


def _numerals(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t.isdigit()]


def _number_match(predicted: list[str], variant: list[str]) -> bool:
    """One numeral each, equal, and the words around them do not disagree.

    `276170` for `276,170 inhabitants` passes. `3,364,000` for `3,384,569` does not: the rule is
    about how a number is written, not about which number was read.

    **The prediction may only drop words, never add them.** Allowing the other direction accepted
    **`not 1815` for `1815`** — the numeral matched and the reference had no words to disagree
    with. `TestAnswerMatching`'s adversarial cases caught that before any run used it.
    """
    pn, vn = _numerals(predicted), _numerals(variant)
    if len(pn) != 1 or len(vn) != 1 or pn[0] != vn[0]:
        return False
    pw = [t for t in predicted if not t.isdigit()]
    vw = [t for t in variant if not t.isdigit()]
    return _is_subsequence(pw, vw)


def _short_form(predicted: list[str], variant: list[str]) -> bool:
    """A recognised short or long form of the same name.

    Two directions, each with a guard that stops it being a containment test:

    * **shorter than the reference** — the prediction's words appear in the reference in order
      **and the last word is the reference's last word**. `Virginia Woolf` for
      `Adeline Virginia Woolf` and `Belleau Wood` for `The Battle of Belleau Wood` pass;
      `Teen Titans` for `Teen Titans Go!` fails, which is the point.
    * **longer than a one-word reference** — only for a single-token reference, only up to
      `MAX_EXPANSION_TOKENS`, the reference must still be the final word, **and every word in
      front of it must be a single-letter initial**. `J. G. Farrell` for `Farrell` passes.
      The initials clause is not decoration: without it the rule accepted **`not 1815` for
      `1815`**, which an adversarial test in `TestAnswerMatching` found before any run used it.
    """
    if not predicted or not variant:
        return False
    if len(predicted) < len(variant):
        return (
            len(predicted) >= 2
            and predicted[-1] == variant[-1]
            and _is_subsequence(predicted, variant)
        )
    if len(variant) == 1 and 1 < len(predicted) <= MAX_EXPANSION_TOKENS:
        return predicted[-1] == variant[0] and all(len(t) == 1 for t in predicted[:-1])
    return False


@dataclass(frozen=True)
class Match:
    """Whether the answer counts, and **which clause said so** — so every match is auditable."""

    correct: bool
    rule: str

    #: The reference appears inside a longer answer — usually padding (`Sacred Planet was released
    #: first.`), but also a negation (`not 1815`). **Scored wrong either way**; kept apart only
    #: because padding is fixed by the Verifier prompt and a wrong answer is not.
    @property
    def padded(self) -> bool:
        return self.rule == "PADDED"


def match_answer(predicted: str | None, reference: str) -> Match:
    """DEC-095's rule. Returns the verdict and the clause that produced it."""
    if predicted is None or not normalise(predicted):
        return Match(False, "NO-ANSWER")
    pred = normalise(predicted).split()
    for variant in _variants(reference):
        if pred == variant:
            return Match(True, "EXACT" if variant == normalise(reference).split() else "VARIANT")
    for variant in _variants(reference):
        if _number_match(pred, variant):
            return Match(True, "NUMBER")
        if _short_form(pred, variant):
            return Match(True, "SHORT-FORM")
    #: Right answer, wrong shape. **Not accepted** (see the module docstring) but distinguished from
    #: a wrong answer, because the two call for different fixes: one is a prompt, one is the model.
    for variant in _variants(reference):
        if len(pred) > len(variant) and _is_subsequence(variant, pred):
            return Match(False, "PADDED")
    return Match(False, "WRONG")


def is_correct(predicted: str | None, reference: str) -> bool:
    return match_answer(predicted, reference).correct
