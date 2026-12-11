"""GAIA-overlap removal between Who&When Pro and Who&When (DEC-023, Milestone 1 task 5).

Both datasets draw on GAIA, so a Who&When Pro trace can share its seed question with a Who&When
test run. Training or fitting on such a trace would leak the headline test set.

Three bands, per docs/09 task 5:

1. exact match after normalisation (lowercase, punctuation stripped, whitespace collapsed) → remove
2. model2vec `potion-base-8M` cosine **≥ 0.95** → remove
3. **0.90 ≤ cosine < 0.95** → excluded for now and written to `reports/overlap_review.csv`,
   for Rehman to judge by hand

Removed runs get `split = 'excluded'` and an `excluded_reason`. Nothing is deleted, so a reviewed
borderline pair can be put back later.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agentdoctor.data.raw_io import normalise_for_match
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR

log = get_logger("data.overlap")

REVIEW_CSV = REPORTS_DIR / "overlap_review.csv"

EMBED_MODEL = "minishlab/potion-base-8M"  # DEC-032
REMOVE_COSINE = 0.95
REVIEW_COSINE = 0.90

REASON_EXACT = "gaia_overlap_exact"
REASON_COSINE = "gaia_overlap_cosine_ge_0.95"
REASON_REVIEW = "gaia_overlap_review_0.90_0.95"


@dataclass
class OverlapMatch:
    """One Who&When Pro run matched against its closest Who&When question."""

    run_id: str
    benchmark: str
    band: str  # "exact" | "remove" | "review"
    cosine: float
    who_when_run_id: str
    wwp_question: str
    who_when_question: str

    @property
    def reason(self) -> str:
        return {
            "exact": REASON_EXACT,
            "remove": REASON_COSINE,
            "review": REASON_REVIEW,
        }[self.band]


@dataclass
class OverlapResult:
    """What task 5 found and did."""

    n_wwp: int = 0
    n_who_when: int = 0
    matches: list[OverlapMatch] = field(default_factory=list)
    excluded_by_benchmark: dict[str, int] = field(default_factory=dict)
    band_counts: dict[str, int] = field(default_factory=dict)
    m_before: int = 0
    m_after: int = 0
    embed_model: str = EMBED_MODEL
    embed_available: bool = True
    note: str = ""

    @property
    def n_excluded(self) -> int:
        return len(self.matches)

    @property
    def n_review(self) -> int:
        return sum(1 for match in self.matches if match.band == "review")


def cosine_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row of `left` against every row of `right`."""
    left_norm = left / np.clip(np.linalg.norm(left, axis=1, keepdims=True), 1e-12, None)
    right_norm = right / np.clip(np.linalg.norm(right, axis=1, keepdims=True), 1e-12, None)
    return left_norm @ right_norm.T


def embed(texts: list[str], *, model_name: str = EMBED_MODEL) -> np.ndarray:
    """Embed with model2vec. No torch, CPU only, fine on 8 GB RAM (DEC-032/043)."""
    from model2vec import StaticModel

    model = StaticModel.from_pretrained(model_name)
    return np.asarray(model.encode(texts), dtype=np.float32)


def band_of(cosine: float) -> str | None:
    """Which DEC-023 band a cosine falls in, or None when the pair is unrelated."""
    if cosine >= REMOVE_COSINE:
        return "remove"
    if cosine >= REVIEW_COSINE:
        return "review"
    return None


def find_overlap(
    wwp: list[tuple[str, str, str]],
    who_when: list[tuple[str, str]],
    *,
    model_name: str = EMBED_MODEL,
    chunk: int = 512,
    embedder=embed,
) -> OverlapResult:
    """Compare WWP questions with Who&When questions.

    `wwp` is (run_id, benchmark, question); `who_when` is (run_id, question).
    """
    result = OverlapResult(n_wwp=len(wwp), n_who_when=len(who_when), embed_model=model_name)
    if not wwp or not who_when:
        return result

    # --- band 1: exact match after normalisation
    who_when_by_norm: dict[str, str] = {}
    for run_id, question in who_when:
        who_when_by_norm.setdefault(normalise_for_match(question), run_id)

    matched: set[str] = set()
    for run_id, benchmark, question in wwp:
        hit = who_when_by_norm.get(normalise_for_match(question))
        if hit is not None:
            matched.add(run_id)
            result.matches.append(
                OverlapMatch(
                    run_id=run_id,
                    benchmark=benchmark,
                    band="exact",
                    cosine=1.0,
                    who_when_run_id=hit,
                    wwp_question=question,
                    who_when_question=dict(who_when)[hit],
                )
            )

    # --- bands 2 and 3: embedding cosine on everything not already matched
    remaining = [row for row in wwp if row[0] not in matched]
    if remaining:
        try:
            who_when_vectors = embedder(
                [question for _, question in who_when], model_name=model_name
            )
        except Exception as exc:  # pragma: no cover - only without the model files
            result.embed_available = False
            result.note = (
                f"model2vec `{model_name}` unavailable ({type(exc).__name__}), so only the exact "
                "match pass ran. The cosine bands must be re-run before any split is trusted."
            )
            log.warning("model2vec unavailable: %s", exc, extra={"event": "embed_missing"})
            _finish(result)
            return result

        who_when_ids = [run_id for run_id, _ in who_when]
        who_when_questions = [question for _, question in who_when]

        for start in range(0, len(remaining), chunk):
            block = remaining[start : start + chunk]
            vectors = embedder([question for _, _, question in block], model_name=model_name)
            similarity = cosine_matrix(vectors, who_when_vectors)
            best = similarity.argmax(axis=1)
            for row, (run_id, benchmark, question) in enumerate(block):
                column = int(best[row])
                cosine = float(similarity[row, column])
                band = band_of(cosine)
                if band is None:
                    continue
                result.matches.append(
                    OverlapMatch(
                        run_id=run_id,
                        benchmark=benchmark,
                        band=band,
                        cosine=cosine,
                        who_when_run_id=who_when_ids[column],
                        wwp_question=question,
                        who_when_question=who_when_questions[column],
                    )
                )

    _finish(result)
    return result


def _finish(result: OverlapResult) -> None:
    bands: dict[str, int] = {}
    by_benchmark: dict[str, int] = {}
    for match in result.matches:
        bands[match.band] = bands.get(match.band, 0) + 1
        by_benchmark[match.benchmark] = by_benchmark.get(match.benchmark, 0) + 1
    result.band_counts = bands
    result.excluded_by_benchmark = dict(sorted(by_benchmark.items(), key=lambda kv: -kv[1]))


def write_review_csv(result: OverlapResult, path: Path | None = None) -> Path:
    """Write the borderline pairs for manual review. Created even when empty (docs/09 task 5)."""
    path = REVIEW_CSV if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "wwp_run_id",
                "benchmark",
                "cosine",
                "who_when_run_id",
                "wwp_question",
                "who_when_question",
                "keep_or_remove",
            ]
        )
        for match in sorted(
            (m for m in result.matches if m.band == "review"),
            key=lambda m: -m.cosine,
        ):
            writer.writerow(
                [
                    match.run_id,
                    match.benchmark,
                    f"{match.cosine:.4f}",
                    match.who_when_run_id,
                    match.wwp_question.replace("\n", " ")[:600],
                    match.who_when_question.replace("\n", " ")[:600],
                    "",
                ]
            )
    log.info(
        "wrote %d borderline pairs", result.n_review, extra={"event": "overlap_review_written"}
    )
    return path


def questions_for_overlap(
    conn: sqlite3.Connection,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]]]:
    """Pull the questions both sides need, straight from SQLite."""
    wwp = [
        (row["run_id"], row["benchmark"] or "", row["task_question"] or "")
        for row in conn.execute(
            "SELECT run_id, benchmark, task_question FROM runs "
            "WHERE source = 'who_when_pro' ORDER BY run_id"
        )
    ]
    who_when = [
        (row["run_id"], row["task_question"] or "")
        for row in conn.execute(
            "SELECT run_id, task_question FROM runs WHERE source = 'who_when' ORDER BY run_id"
        )
    ]
    return wwp, who_when


def count_multi_agent(conn: sqlite3.Connection, *, only_included: bool = False) -> int:
    """M: Who&When Pro text runs whose label agent is not null (DEC-021)."""
    query = (
        "SELECT COUNT(*) AS n FROM runs "
        "WHERE source = 'who_when_pro' AND is_multi_agent = 1"
    )
    if only_included:
        query += " AND (split IS NULL OR split != 'excluded')"
    return int(conn.execute(query).fetchone()["n"])


def remove_overlap(
    conn: sqlite3.Connection,
    *,
    model_name: str = EMBED_MODEL,
    review_path: Path | None = None,
    embedder=embed,
) -> OverlapResult:
    """Find the overlap, mark the runs excluded, write the review CSV, recompute M."""
    wwp, who_when = questions_for_overlap(conn)
    result = find_overlap(wwp, who_when, model_name=model_name, embedder=embedder)

    result.m_before = count_multi_agent(conn)
    conn.executemany(
        "UPDATE runs SET split = 'excluded', excluded_reason = ? WHERE run_id = ?",
        [(match.reason, match.run_id) for match in result.matches],
    )
    conn.commit()
    result.m_after = count_multi_agent(conn, only_included=True)

    write_review_csv(result, review_path)
    log.info(
        "overlap: excluded %d runs (%s); M %d -> %d",
        result.n_excluded,
        result.band_counts,
        result.m_before,
        result.m_after,
        extra={"event": "overlap_done"},
    )
    return result


def render_overlap_section(result: OverlapResult) -> list[str]:
    """The `## 6. GAIA-overlap removal` section of `reports/week1_checks.md`."""
    from agentdoctor.data.checks import dec021_case

    out: list[str] = []
    add = out.append

    add("## 6. GAIA-overlap removal (DEC-023)")
    add("")
    add(
        f"Every one of the **{result.n_wwp}** Who&When Pro text questions was compared with all "
        f"**{result.n_who_when}** Who&When questions: exact match after normalisation, then "
        f"`{result.embed_model}` cosine (DEC-032)."
    )
    if not result.embed_available:
        add("")
        add(f"⚠️ {result.note}")
    add("")
    add("| band | rule | action | runs |")
    add("|---|---|---|---:|")
    add(
        f"| exact | identical after lowercasing, punctuation strip, whitespace collapse | removed "
        f"| {result.band_counts.get('exact', 0)} |"
    )
    add(
        f"| cosine ≥ {REMOVE_COSINE} | nearest Who&When question | removed "
        f"| {result.band_counts.get('remove', 0)} |"
    )
    add(
        f"| {REVIEW_COSINE} ≤ cosine < {REMOVE_COSINE} | nearest Who&When question "
        f"| excluded pending review | {result.band_counts.get('review', 0)} |"
    )
    add(f"| **total excluded** | | | **{result.n_excluded}** |")
    add("")

    if result.excluded_by_benchmark:
        add("Excluded runs by benchmark:")
        add("")
        add("| benchmark | excluded |")
        add("|---|---:|")
        for benchmark, count in result.excluded_by_benchmark.items():
            add(f"| `{benchmark}` | {count} |")
        add("")
    else:
        add("No Who&When Pro question matched a Who&When question in any band.")
        add("")

    removed = sorted(
        (m for m in result.matches if m.band in {"exact", "remove"}), key=lambda m: -m.cosine
    )
    if removed:
        add("Removed runs (exact and cosine ≥ 0.95 bands), for reproducibility:")
        add("")
        add("| wwp run | cosine | nearest Who&When run |")
        add("|---|---:|---|")
        for match in removed:
            add(f"| `{match.run_id}` | {match.cosine:.4f} | `{match.who_when_run_id}` |")
        add("")

    add(
        f"**`reports/overlap_review.csv` holds {result.n_review} borderline pair(s).** "
        "**DEC-057 decided they stay excluded**: that is 11 of 6,257 runs, so excluding them "
        "costs 0.18% of the data and removes any leakage doubt about the headline benchmark. "
        "The CSV is kept as the evidence trail, and is written even when empty."
    )
    add("")
    add("### 6.1 M recomputed after removal")
    add("")
    case_before, _, _ = dec021_case(result.m_before)
    case_after, action_after, title_after = dec021_case(result.m_after)
    add("| | M | DEC-021 case |")
    add("|---|---:|---|")
    add(f"| before overlap removal | {result.m_before} | {case_before} |")
    add(f"| **after overlap removal** | **{result.m_after}** | **{case_after}** |")
    add("")
    add(f"- What we do: {action_after}")
    add(f"- Title / RQ wording: {title_after}")
    add("")
    return out
