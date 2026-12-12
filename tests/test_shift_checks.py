"""Part 5 tests: S1 length-only features, S2 relative k, S3 run-length shape."""

from __future__ import annotations

import pytest

from agentdoctor.scorer.build import FEATURE_NAMES
from agentdoctor.scorer.evaluate import (
    LENGTH_ONLY_FEATURES,
    RELATIVE_K_GRID,
    RelativeK,
    find_relative_k,
    run_length_shape,
)
from agentdoctor.scorer.run_scorer import ShiftChecks, render_shift_section
from helpers import ranking

# --------------------------------------------------------------------------- S1


def test_length_only_features_are_real_feature_names() -> None:
    assert LENGTH_ONLY_FEATURES == ("n_chars", "n_lines", "chars_over_run_median")
    for name in LENGTH_ONLY_FEATURES:
        assert name in FEATURE_NAMES, f"{name} must exist in the feature table"


def test_shift_checks_reports_the_gap_in_points() -> None:
    from agentdoctor.scorer.evaluate import evaluate_ranking

    full = evaluate_ranking([ranking(1, run_id=f"r{i}") for i in range(10)], resamples=100)
    length = evaluate_ranking(
        [ranking(1, run_id=f"r{i}") for i in range(5)]
        + [ranking(9, run_id=f"s{i}") for i in range(5)],
        resamples=100,
    )
    checks = ShiftChecks(full=full, length_only=length)

    # full recall@3 = 100%, length-only = 50% -> a 50-point gap
    assert checks.length_gap_at_3 == pytest.approx(50.0)


def test_gap_is_none_when_a_model_is_missing() -> None:
    assert ShiftChecks().length_gap_at_3 is None


# --------------------------------------------------------------------------- S2


def test_relative_k_grid_matches_the_brief() -> None:
    assert RELATIVE_K_GRID == (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def test_relative_k_finds_the_smallest_fraction_reaching_coverage() -> None:
    """Labels at rank 2 of a 20-step run: r=0.10 gives k=2, which already covers them."""
    rankings = [ranking(2, n_steps=20, run_id=f"r{i}") for i in range(50)]

    result = find_relative_k(rankings)

    assert result.found
    assert result.fraction == 0.10
    assert result.recall == pytest.approx(1.0)


def test_relative_k_needs_a_wider_window_when_labels_sit_deeper() -> None:
    # rank 5 of a 20-step run: k must reach 5, i.e. ceil(r*20) >= 5 -> r >= 0.25
    rankings = [ranking(5, n_steps=20, run_id=f"r{i}") for i in range(50)]

    result = find_relative_k(rankings)

    assert result.fraction == 0.25
    assert result.per_fraction[0.20] < 0.90
    assert result.per_fraction[0.25] >= 0.90


def test_relative_k_reports_no_fraction_when_nothing_reaches_coverage() -> None:
    rankings = [ranking(19, n_steps=20, run_id=f"r{i}") for i in range(50)]

    result = find_relative_k(rankings)

    assert not result.found
    assert result.fraction is None
    assert all(recall < 0.90 for recall in result.per_fraction.values())


def test_k_for_never_goes_below_two() -> None:
    """`max(2, ceil(r x n))`: a short run still gets a window of 2."""
    result = RelativeK(fraction=0.10)

    assert result.k_for(4) == 2, "ceil(0.4) would be 1"
    assert result.k_for(20) == 2
    assert result.k_for(60) == 6
    assert RelativeK().k_for(100) == 2, "no fraction found falls back to 2"


def test_relative_k_on_empty_input() -> None:
    result = find_relative_k([])
    assert not result.found
    assert result.per_fraction == {}


# --------------------------------------------------------------------------- S3


def test_run_length_shape_statistics() -> None:
    shape = run_length_shape([5, 10, 10, 20, 100], "toy")

    assert shape.n_runs == 5
    assert shape.median == 10
    assert shape.maximum == 100
    assert shape.name == "toy"


def test_kept_share_falls_as_traces_get_longer() -> None:
    """The point of S3: a fixed k keeps less and less of a long trace."""
    short = run_length_shape([6] * 10, "short", fixed_k=2)
    long_runs = run_length_shape([60] * 10, "long", fixed_k=2)

    assert short.kept_fixed_k == pytest.approx(2 / 6)
    assert long_runs.kept_fixed_k == pytest.approx(2 / 60)
    assert long_runs.kept_fixed_k < short.kept_fixed_k


def test_relative_k_keeps_a_constant_share_of_long_traces() -> None:
    relative = RelativeK(fraction=0.20)
    long_runs = run_length_shape([60] * 10, "long", fixed_k=2, relative=relative)

    assert long_runs.kept_relative_k == pytest.approx(12 / 60)
    assert long_runs.kept_relative_k > long_runs.kept_fixed_k


def test_kept_share_never_exceeds_one() -> None:
    """A window wider than the trace keeps all of it, not more."""
    shape = run_length_shape([1, 2, 3], "tiny", fixed_k=5)
    assert shape.kept_fixed_k == pytest.approx(1.0)


def test_run_length_shape_on_empty_input() -> None:
    shape = run_length_shape([], "empty")
    assert shape.n_runs == 0
    assert shape.kept_fixed_k == 0.0


# --------------------------------------------------------------------------- the section


def test_shift_section_states_val_only_and_dec060() -> None:
    text = "\n".join(render_shift_section(ShiftChecks()))

    assert "Shift-risk checks" in text
    assert "DEC-060" in text
    assert "Validation only" in text


def test_shift_section_warns_when_length_features_explain_the_result() -> None:
    from agentdoctor.scorer.evaluate import evaluate_ranking

    full = evaluate_ranking([ranking(1, run_id=f"r{i}") for i in range(20)], resamples=100)
    nearly_as_good = evaluate_ranking(
        [ranking(2, run_id=f"r{i}") for i in range(20)], resamples=100
    )
    text = "\n".join(
        render_shift_section(ShiftChecks(full=full, length_only=nearly_as_good))
    )

    assert "warning sign" in text, "a small gap must be called out plainly"


def test_shift_section_says_so_when_length_features_do_not_explain_it() -> None:
    from agentdoctor.scorer.evaluate import evaluate_ranking

    full = evaluate_ranking([ranking(1, run_id=f"r{i}") for i in range(20)], resamples=100)
    much_worse = evaluate_ranking([ranking(9, run_id=f"r{i}") for i in range(20)], resamples=100)
    text = "\n".join(render_shift_section(ShiftChecks(full=full, length_only=much_worse)))

    assert "do not explain the result" in text


def test_shift_section_includes_the_run_length_table() -> None:
    checks = ShiftChecks(
        relative_k=RelativeK(fraction=0.20, recall=0.93, per_fraction={0.20: 0.93}),
        lengths={
            "Hand-Crafted": run_length_shape(
                [32] * 58, "Hand-Crafted", relative=RelativeK(fraction=0.20)
            )
        },
    )
    text = "\n".join(render_shift_section(checks))

    assert "Hand-Crafted" in text
    assert "kept at k=2" in text
    assert "no labels were touched" in text


# --------------------------------------------------------------------------- DEC-067 / DEC-068


def test_relative_k_is_the_decided_formula() -> None:
    """DEC-067: k = max(2, ceil(0.10 * n_steps))."""
    from agentdoctor.scorer.width import K_FLOOR, K_RATIO, relative_k

    assert (K_RATIO, K_FLOOR) == (0.10, 2)
    assert relative_k(6) == 2, "the floor keeps short traces identical to the old fixed width"
    assert relative_k(10) == 2
    assert relative_k(20) == 2
    assert relative_k(21) == 3
    assert relative_k(32) == 4, "Who&When Hand-Crafted median (S3)"
    assert relative_k(123) == 13, "Who&When Hand-Crafted p90 (S3)"
    assert relative_k(130) == 13


def test_relative_k_never_exceeds_the_trace() -> None:
    from agentdoctor.scorer.width import relative_k

    assert relative_k(1) == 1
    assert relative_k(2) == 2
    assert relative_k(0) == 0


def test_the_s2_search_and_the_production_width_cannot_drift() -> None:
    """`RelativeK.k_for` must delegate to the adopted width, not re-implement it."""
    from agentdoctor.scorer.evaluate import RelativeK
    from agentdoctor.scorer.width import K_RATIO, relative_k

    found = RelativeK(fraction=K_RATIO)
    for n_steps in (1, 6, 10, 32, 60, 123):
        assert found.k_for(n_steps) == relative_k(n_steps)

    # A search that found nothing falls back to the floor rather than inventing a width.
    assert RelativeK(fraction=None).k_for(123) == 2
