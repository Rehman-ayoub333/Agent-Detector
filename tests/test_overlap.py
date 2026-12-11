"""Task 5 tests: GAIA-overlap detection with a stub embedder (DEC-023)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from agentdoctor.data import db, overlap
from agentdoctor.data.parse_who_when import parse_who_when
from agentdoctor.data.parse_wwp import parse_wwp

# Who&When side of the toy set.
WHO_WHEN = [
    ("ww_1", "How many crocodiles were found in Florida from 2000 to 2020?"),
    ("ww_2", "What is the capital of Peru?"),
]

# One exact match (modulo case and punctuation), one near-duplicate, one unrelated.
WWP = [
    ("wwp_exact", "gaia", "how many crocodiles were found in florida from 2000 to 2020"),
    ("wwp_near", "gaia", "How many crocodiles were discovered in Florida between 2000 and 2020?"),
    ("wwp_other", "math", "Compute the integral of x squared."),
]


# Fake embeddings keyed by the text itself, never by position: `find_overlap` embeds the two sides
# in separate calls, so a positional stub would make unrelated texts look identical.
#
# Each text becomes a 2-D unit vector at a chosen angle, which fixes every pairwise cosine:
#   crocodile question        0.00
#   "discovered ... between"  0.40  -> cos 0.921 against it, i.e. inside the 0.90-0.95 review band
#   Peru question             1.40  -> cos 0.170 against the crocodile question
#   integral question         0.70  -> cos 0.765 against both, i.e. below every band
_ANGLES = {
    WHO_WHEN[0][1]: 0.00,
    WWP[1][2]: 0.40,
    WHO_WHEN[1][1]: 1.40,
    WWP[2][2]: 0.70,
    WWP[0][2]: 0.00,  # the exact-match text; caught before the embedding pass
}


def _unit(angle: float) -> list[float]:
    return [float(np.cos(angle)), float(np.sin(angle))]


def stub_embedder(texts: list[str], *, model_name: str = "") -> np.ndarray:
    """Content-keyed stub. Unseen text is parked at 3.0 rad, far from every angle above."""
    return np.asarray([_unit(_ANGLES.get(text, 3.0)) for text in texts], dtype=np.float32)


def orthogonal_embedder(texts: list[str], *, model_name: str = "") -> np.ndarray:
    """Every distinct text gets its own basis vector: cosine 1 if identical, else 0.

    Used where a test wants only the exact-match pass to fire.
    """
    import hashlib

    dimension = 4096
    out = np.zeros((len(texts), dimension), dtype=np.float32)
    for row, text in enumerate(texts):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        out[row, int(digest, 16) % dimension] = 1.0
    return out


# --------------------------------------------------------------------------- helpers


def test_cosine_matrix_matches_hand_computed_values() -> None:
    left = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    right = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)

    got = overlap.cosine_matrix(left, right)

    assert got[0, 0] == pytest.approx(1.0)
    assert got[0, 1] == pytest.approx(1 / np.sqrt(2), abs=1e-6)
    assert got[1, 0] == pytest.approx(0.0)
    assert got[1, 1] == pytest.approx(1 / np.sqrt(2), abs=1e-6)


def test_cosine_matrix_handles_a_zero_vector() -> None:
    got = overlap.cosine_matrix(np.zeros((1, 2), dtype=np.float32), np.ones((1, 2), np.float32))
    assert np.isfinite(got).all()


@pytest.mark.parametrize(
    ("cosine", "expected"),
    [
        (1.00, "remove"),
        (0.96, "remove"),
        (0.95, "remove"),  # the threshold is inclusive
        (0.949, "review"),
        (0.90, "review"),  # inclusive
        (0.899, None),
        (0.10, None),
    ],
)
def test_band_of_thresholds(cosine: float, expected: str | None) -> None:
    assert overlap.band_of(cosine) == expected


# --------------------------------------------------------------------------- detection


def test_find_overlap_classifies_each_toy_pair() -> None:
    result = overlap.find_overlap(WWP, WHO_WHEN, embedder=stub_embedder)
    by_run = {match.run_id: match for match in result.matches}

    assert set(by_run) == {"wwp_exact", "wwp_near"}
    assert by_run["wwp_exact"].band == "exact"
    assert by_run["wwp_exact"].who_when_run_id == "ww_1"
    assert by_run["wwp_exact"].cosine == 1.0
    assert by_run["wwp_near"].band == "review"
    assert 0.90 <= by_run["wwp_near"].cosine < 0.95
    assert by_run["wwp_near"].who_when_run_id == "ww_1"  # the nearest, not just any match
    assert "wwp_other" not in by_run


def test_find_overlap_exact_match_ignores_case_and_punctuation() -> None:
    wwp = [("a", "gaia", "  WHAT is the Capital of PERU?!  ")]
    result = overlap.find_overlap(wwp, WHO_WHEN, embedder=stub_embedder)

    assert len(result.matches) == 1
    assert result.matches[0].band == "exact"
    assert result.matches[0].who_when_run_id == "ww_2"


def test_find_overlap_removes_at_cosine_095() -> None:
    """A pair placed at cosine > 0.95 must be removed, not sent to review."""

    def near_identical(texts: list[str], *, model_name: str = "") -> np.ndarray:
        angles = {"question A": 0.0, "question B": 0.1}  # cos(0.1) ~ 0.995
        return np.asarray(
            [[np.cos(angles.get(t, 2.0)), np.sin(angles.get(t, 2.0))] for t in texts],
            dtype=np.float32,
        )

    result = overlap.find_overlap(
        [("a", "gaia", "question B")], [("ww_1", "question A")], embedder=near_identical
    )
    assert [m.band for m in result.matches] == ["remove"]
    assert result.matches[0].reason == overlap.REASON_COSINE


def test_find_overlap_reports_counts_and_reasons() -> None:
    result = overlap.find_overlap(WWP, WHO_WHEN, embedder=stub_embedder)

    assert result.n_wwp == 3
    assert result.n_who_when == 2
    assert result.n_excluded == 2
    assert result.band_counts == {"exact": 1, "review": 1}
    assert result.excluded_by_benchmark == {"gaia": 2}
    assert result.n_review == 1
    assert {m.reason for m in result.matches} == {overlap.REASON_EXACT, overlap.REASON_REVIEW}


def test_find_overlap_handles_empty_inputs() -> None:
    assert overlap.find_overlap([], WHO_WHEN, embedder=stub_embedder).n_excluded == 0
    assert overlap.find_overlap(WWP, [], embedder=stub_embedder).n_excluded == 0


def test_find_overlap_survives_a_missing_embedding_model() -> None:
    def broken(texts: list[str], *, model_name: str = "") -> np.ndarray:
        raise OSError("model files not found")

    result = overlap.find_overlap(WWP, WHO_WHEN, embedder=broken)

    assert result.embed_available is False
    assert "unavailable" in result.note
    assert result.band_counts == {"exact": 1}  # the exact pass still ran


def test_find_overlap_chunking_does_not_change_the_result() -> None:
    whole = overlap.find_overlap(WWP, WHO_WHEN, embedder=stub_embedder)
    chunked = overlap.find_overlap(WWP, WHO_WHEN, chunk=1, embedder=stub_embedder)

    assert {m.run_id: m.band for m in whole.matches} == {
        m.run_id: m.band for m in chunked.matches
    }


# --------------------------------------------------------------------------- outputs


def test_write_review_csv_is_created_even_when_empty(tmp_path: Path) -> None:
    path = overlap.write_review_csv(overlap.OverlapResult(), tmp_path / "review.csv")

    assert path.is_file()
    rows = list(csv.reader(path.open(encoding="utf-8")))
    assert len(rows) == 1  # header only
    assert rows[0][0] == "wwp_run_id"
    assert rows[0][-1] == "keep_or_remove"


def test_write_review_csv_lists_both_questions(tmp_path: Path) -> None:
    result = overlap.find_overlap(WWP, WHO_WHEN, embedder=stub_embedder)
    path = overlap.write_review_csv(result, tmp_path / "review.csv")

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["wwp_run_id"] == "wwp_near"
    assert "crocodiles" in rows[0]["wwp_question"]
    assert "crocodiles" in rows[0]["who_when_question"]
    assert rows[0]["keep_or_remove"] == ""


def test_remove_overlap_marks_runs_excluded_and_recomputes_m(
    tmp_path: Path, wwp_jsonl: Path, who_when_dir: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl)) + list(parse_who_when(directory=who_when_dir))

    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        before = overlap.count_multi_agent(conn)

        # the magentic-one fixture shares its question with a Who&When fixture row
        conn.execute(
            "UPDATE runs SET task_question = ? WHERE run_id = ?",
            ("How much did I save with a season pass?", "gaia_magentic-one_0007"),
        )
        conn.commit()

        result = overlap.remove_overlap(
            conn, review_path=tmp_path / "review.csv", embedder=orthogonal_embedder
        )

        assert result.band_counts.get("exact") == 1
        assert result.matches[0].run_id == "gaia_magentic-one_0007"

        reloaded = db.read_run(conn, "gaia_magentic-one_0007")
        assert reloaded.meta.split == "excluded"
        assert reloaded.meta.excluded_reason == overlap.REASON_EXACT

        assert result.m_before == before
        assert result.m_after == before - 1  # that run was multi-agent


def test_render_overlap_section_states_both_m_values() -> None:
    result = overlap.OverlapResult(
        n_wwp=6257, n_who_when=184, m_before=2073, m_after=2000, band_counts={"exact": 5}
    )
    text = "\n".join(overlap.render_overlap_section(result))

    assert "## 6. GAIA-overlap removal (DEC-023)" in text
    assert "| before overlap removal | 2073 |" in text
    assert "**2000**" in text
    assert "M >= 1000 (enough)" in text
