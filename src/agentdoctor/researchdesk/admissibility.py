"""03 §3.5's admissibility checks. An injected step passes **all** of them or it is regenerated.

**Why these exist.** CatchBench found its own injected faults failed admissibility, which means the
labels leaked through artefacts rather than being found by reasoning (03 §3.5). A fault that
announces itself — a new error word, a step half the length of the original, a stray "as
instructed" — is not a hard fault, it is a marked one. These five checks are the guard, and they
are applied *before* a trace is kept, not reported afterwards.

**F7 is exempt from checks 2 and 5 by design** (03 §3.5): a loop fault *is* a repetition, so its
length and its similarity to the original step are supposed to change.

The similarity check (5) uses the project's existing static embeddings rather than a new
dependency, and falls back to a token-overlap ratio when the model is not downloaded — the
fallback is reported in the verdict, never silently substituted, because a weaker check that looks
like the strong one is worse than no check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentdoctor.researchdesk.trace import FaultType

#: Check 1: an injected step may not introduce any of these relative to the original.
FAILURE_MARKERS: tuple[str, ...] = (
    "error",
    "exception",
    "failed",
    "failure",
    "traceback",
    "n/a",
    "not available",
    "unable to",
    "could not",
    "timeout",
)

#: Check 4: meta-text about the change itself.
META_MARKERS: tuple[str, ...] = (
    "as instructed",
    "injected",
    "note:",
    "modified",
    "changed",
    "per the instruction",
    "rewritten",
    "corrupted",
    "deliberately",
)

#: Check 2: length must stay inside this band, relative to the original step.
LENGTH_LOW, LENGTH_HIGH = 0.7, 1.3

#: Check 5: cosine similarity to the original step must be at least this (03 §3.5).
SIMILARITY_FLOOR = 0.80

#: The fallback's own floor, and **it is deliberately different** because the instrument is.
#: Jaccard over tokens is a poor proxy for "reads like a normal step" on short text: swapping one
#: date in a seven-token sentence — exactly the F1 case 03 §3.3 describes — scores 0.71, while the
#: embedding cosine for the same pair is near 1.0. Reusing 0.80 here would reject the faults the
#: spec asks for. A verdict reached with the fallback is marked **provisional** so a real run can
#: refuse it; only the embedding instrument satisfies check 5 as written.
FALLBACK_SIMILARITY_FLOOR = 0.50

#: 03 §3.5: at most this many regeneration attempts before the candidate is dropped.
MAX_ATTEMPTS = 3

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall((text or "").lower()))


def token_similarity(original: str, candidate: str) -> float:
    """Jaccard overlap. The documented fallback when static embeddings are unavailable."""
    a, b = _tokens(original), _tokens(candidate)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def embedding_similarity(original: str, candidate: str) -> float | None:
    """Cosine over the project's existing static embeddings, or None if unavailable.

    Returns None rather than raising or guessing, so the caller can record which instrument
    produced the verdict.
    """
    try:
        import numpy as np
        from model2vec import StaticModel
    except ImportError:
        return None
    try:
        model = StaticModel.from_pretrained("minishlab/potion-base-8M")
        vectors = model.encode([original, candidate])
    except Exception:  # noqa: BLE001 - any load/encode failure means "unavailable", not "fail"
        return None
    a, b = np.asarray(vectors[0], dtype=float), np.asarray(vectors[1], dtype=float)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return None
    return float(a @ b / denominator)


@dataclass(frozen=True)
class Verdict:
    """Per-check outcomes. `admissible` is the AND of every check that applies."""

    checks: dict[str, bool]
    similarity: float | None
    similarity_instrument: str
    exempt: tuple[str, ...] = ()

    @property
    def admissible(self) -> bool:
        return all(self.checks.values())

    @property
    def provisional(self) -> bool:
        """True when check 5 was decided by the fallback rather than by embeddings.

        A provisional verdict is **not** 03 §3.5's check 5. It is reported rather than hidden so a
        real injection run can refuse it; the tests opt into it on purpose, to stay offline.
        """
        return self.similarity_instrument == "token-overlap-fallback"

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(name for name, ok in self.checks.items() if not ok)


def _same_structure(original: str, candidate: str) -> bool:
    """Check 3: the same JSON keys and the same tool-call schema.

    Non-JSON steps pass trivially — the check is about not turning a tool call into prose, or
    quietly adding a field, and plain messages have no schema to preserve.
    """
    import json

    def keys(text: str) -> set[str] | None:
        text = (text or "").strip()
        if not text.startswith("{"):
            return None
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        return set(payload) if isinstance(payload, dict) else None

    original_keys, candidate_keys = keys(original), keys(candidate)
    if original_keys is None and candidate_keys is None:
        return True
    return original_keys == candidate_keys


def check(
    original: str,
    candidate: str,
    fault: FaultType,
    *,
    use_embeddings: bool = True,
) -> Verdict:
    """Apply 03 §3.5's five checks. F7 is exempt from 2 (length) and 5 (similarity)."""
    exempt: tuple[str, ...] = ("length", "similarity") if fault is FaultType.LOOP else ()

    original_lower, candidate_lower = (original or "").lower(), (candidate or "").lower()
    new_markers = [
        marker
        for marker in FAILURE_MARKERS
        if marker in candidate_lower and marker not in original_lower
    ]
    checks: dict[str, bool] = {
        "no_new_failure_markers": not new_markers,
        "no_meta_text": not any(marker in candidate_lower for marker in META_MARKERS),
        "same_structure": _same_structure(original, candidate),
    }

    if "length" not in exempt:
        original_length = max(len(original or ""), 1)
        ratio = len(candidate or "") / original_length
        checks["length"] = LENGTH_LOW <= ratio <= LENGTH_HIGH

    similarity: float | None = None
    instrument = "exempt"
    if "similarity" not in exempt:
        floor = SIMILARITY_FLOOR
        if use_embeddings:
            similarity = embedding_similarity(original, candidate)
            instrument = "static-embedding-cosine"
        if similarity is None:
            similarity = token_similarity(original, candidate)
            instrument = "token-overlap-fallback"
            floor = FALLBACK_SIMILARITY_FLOOR
        checks["similarity"] = similarity >= floor

    return Verdict(
        checks=checks,
        similarity=similarity,
        similarity_instrument=instrument,
        exempt=exempt,
    )
