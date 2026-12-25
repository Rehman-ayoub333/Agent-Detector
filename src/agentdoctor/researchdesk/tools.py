"""The three local tools of 03 §3.1. No network, no API, deterministic.

Every "search" happens over the 10 paragraphs that ship with a HotpotQA distractor-setting
question (2 gold + 8 distractors), so a run is free, deterministic and re-runnable — which is the
whole reason this app exists (03 §3.1).

**BM25 is implemented here rather than taken from `rank-bm25`.** 08 §3 lists that package as an
April dependency, but adding one now would mean a new pin for ~30 lines of arithmetic that has to
be deterministic anyway. The formula is the standard Okapi BM25 with the usual k1 = 1.5, b = 0.75;
`test_tools.py` pins its ranking on a fixture so a future swap to the library has something to
agree with.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

#: Okapi BM25's usual constants. Fixed here because a retrieval change would alter every trace.
BM25_K1 = 1.5
BM25_B = 0.75

#: 03 §3.1: `search_paragraphs` returns the top 3.
SEARCH_TOP_K = 3

_WORD = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass(frozen=True)
class Paragraph:
    """One of the 10 paragraphs attached to a question."""

    title: str
    sentences: tuple[str, ...]
    #: True for the 2 gold paragraphs. **Used by the injector to pick a target and by nothing
    #: else** — no agent and no tool result may read it, or the label leaks into the input.
    is_gold: bool = False

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass(frozen=True)
class Corpus:
    """The 10 local paragraphs for one question."""

    paragraphs: tuple[Paragraph, ...]

    def by_title(self, title: str) -> Paragraph | None:
        wanted = title.strip().lower()
        for paragraph in self.paragraphs:
            if paragraph.title.strip().lower() == wanted:
                return paragraph
        return None

    @property
    def gold(self) -> tuple[Paragraph, ...]:
        return tuple(p for p in self.paragraphs if p.is_gold)


def _bm25_scores(corpus: Corpus, query: str) -> list[float]:
    documents = [tokenise(p.text) for p in corpus.paragraphs]
    n = len(documents)
    if n == 0:
        return []
    avg_len = sum(len(d) for d in documents) / n
    frequency: Counter[str] = Counter()
    for document in documents:
        frequency.update(set(document))

    scores = []
    query_terms = tokenise(query)
    for document in documents:
        counts = Counter(document)
        length = len(document)
        score = 0.0
        for term in query_terms:
            if term not in counts:
                continue
            df = frequency[term]
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            tf = counts[term]
            denominator = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * length / avg_len)
            score += idf * tf * (BM25_K1 + 1.0) / denominator
        scores.append(score)
    return scores


def search_paragraphs(corpus: Corpus, query: str, top_k: int = SEARCH_TOP_K) -> str:
    """BM25 over the 10 local paragraphs, top `top_k`. Ties break on title, so it is total.

    Returns the rendered tool result a step will carry. **It never names which paragraphs are
    gold**: that field exists for the injector only.
    """
    scores = _bm25_scores(corpus, query)
    ranked = sorted(
        zip(corpus.paragraphs, scores, strict=True),
        key=lambda pair: (-pair[1], pair[0].title),
    )
    lines = []
    for paragraph, score in ranked[:top_k]:
        lines.append(f"[{paragraph.title}] (score {score:.3f}) {paragraph.text}")
    return "\n".join(lines) if lines else "no paragraphs matched"


#: What a search and a read say when they found nothing. **Named rather than inlined** because
#: `returned_evidence` has to recognise them, and a gate that matched a string typed out a second
#: time would silently stop working the day one of these is reworded.
NO_SEARCH_MATCH = "no paragraphs matched"
NO_SUCH_PARAGRAPH = "no paragraph titled"


def read_paragraph(corpus: Corpus, title: str) -> str:
    paragraph = corpus.by_title(title)
    if paragraph is None:
        #: Deliberately NOT the word "error": 03 §3.5's admissibility check 1 forbids an injected
        #: step from adding failure markers, and a clean step that volunteers one would make the
        #: comparison uneven. A miss reads as an ordinary empty result.
        return f"{NO_SUCH_PARAGRAPH} {title!r} is available"
    return f"[{paragraph.title}] {paragraph.text}"


def returned_evidence(name: str, result: str) -> bool:
    """Did this tool result actually put a paragraph in front of the agent?

    The evidence gate in `app.py` turns on this and nothing else. Two results do **not** count:
    a search that matched no paragraph and a read of a title that does not exist — in both cases
    the agent has asked but has still seen nothing. `calculator` never counts: arithmetic over
    numbers the agent supplied itself is not a look-up.
    """
    if name == "search_paragraphs":
        return result.strip() != NO_SEARCH_MATCH
    if name == "read_paragraph":
        return not result.strip().startswith(NO_SUCH_PARAGRAPH)
    return False


class CalculatorRefused(ValueError):
    """The expression was not a plain arithmetic comparison."""


#: Only these characters may appear. No names, no calls, no attribute access, so `eval` cannot
#: reach anything — and the guard is a whitelist rather than a blacklist on purpose.
_SAFE_EXPR = re.compile(r"^[0-9\s+\-*/().<>=]+$")


def calculator(expression: str) -> str:
    """Date and number comparisons (03 §3.1). Arithmetic only, evaluated under a whitelist."""
    if not _SAFE_EXPR.match(expression or ""):
        raise CalculatorRefused(f"expression is not plain arithmetic: {expression!r}")
    if "==" not in expression and "=" in expression:
        raise CalculatorRefused("use == for comparison")
    try:
        value = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
    except (SyntaxError, ZeroDivisionError, TypeError) as exc:
        raise CalculatorRefused(str(exc)) from exc
    return str(value)


#: The tool menu an agent may call, by name.
TOOLS: tuple[str, ...] = ("search_paragraphs", "read_paragraph", "calculator")


def call_tool(corpus: Corpus, name: str, args: dict[str, object]) -> str:
    """Dispatch by name. Unknown tools raise rather than returning an error string."""
    if name == "search_paragraphs":
        return search_paragraphs(corpus, str(args.get("query", "")))
    if name == "read_paragraph":
        return read_paragraph(corpus, str(args.get("title", "")))
    if name == "calculator":
        return calculator(str(args.get("expr", "")))
    raise KeyError(f"unknown tool {name!r}; have {TOOLS}")
