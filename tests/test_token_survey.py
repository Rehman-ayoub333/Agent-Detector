"""Part 3 tests: the prompt-size survey is read-only and its statistics are right."""

from __future__ import annotations

import pytest

from agentdoctor.diagnose.token_survey import (
    SURVEY_SETS,
    THRESHOLDS,
    SetTokens,
    render_section,
)


def bucket(values: list[int], name: str = "promptdev") -> SetTokens:
    return SetTokens(
        name=name,
        tokens=list(values),
        run_ids=[f"r{i}" for i in range(len(values))],
    )


def test_thresholds_and_sets_match_the_brief() -> None:
    assert THRESHOLDS == (6_000, 8_000, 16_000, 32_000)
    # `val` joined the list for DEC-065's acceptance check ("0 over-cap on Test A and val").
    assert SURVEY_SETS == ("promptdev", "routerfit", "testB", "testA", "val")


def test_counts_above_each_threshold() -> None:
    sizes = bucket([1_000, 7_000, 9_000, 20_000, 40_000])

    assert sizes.above(6_000) == 4
    assert sizes.above(8_000) == 3
    assert sizes.above(16_000) == 2
    assert sizes.above(32_000) == 1


def test_threshold_comparison_is_strict() -> None:
    assert bucket([8_000]).above(8_000) == 0, "exactly at the threshold is not above it"
    assert bucket([8_001]).above(8_000) == 1


def test_median_p90_and_max() -> None:
    sizes = bucket(list(range(1, 101)))

    assert sizes.n == 100
    assert sizes.median == pytest.approx(50.0, abs=1.0)
    assert sizes.p90 == pytest.approx(90.0, abs=1.0)
    assert sizes.maximum == 100


def test_empty_bucket_is_safe() -> None:
    empty = bucket([])
    assert (empty.n, empty.median, empty.p90, empty.maximum) == (0, 0.0, 0.0, 0)
    assert empty.above(8_000) == 0
    assert empty.largest() == []


def test_largest_returns_the_biggest_runs_in_order() -> None:
    sizes = bucket([100, 9_000, 500, 12_000])

    assert sizes.largest(2) == [("r3", 12_000), ("r1", 9_000)]


def test_render_section_reports_every_set_and_threshold() -> None:
    text = "\n".join(
        render_section(
            {
                "promptdev": bucket([1_000, 9_000], "promptdev"),
                "testA": bucket([3_000, 20_000], "testA"),
            }
        )
    )

    assert "Prompt size across the evaluation sets" in text
    assert "promptdev" in text and "testA" in text
    for threshold in THRESHOLDS:
        assert f"> {threshold // 1000}k" in text
    assert "MAX_STEP_CHARS` is untouched" in text, "the report must say nothing was changed"
