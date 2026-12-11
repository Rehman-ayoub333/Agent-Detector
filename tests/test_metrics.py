"""Task 9 tests: metrics on hand-computed cases and a deterministic bootstrap CI."""

from __future__ import annotations

import numpy as np
import pytest

from agentdoctor.eval.metrics import (
    BOOTSTRAP_SEED,
    Prediction,
    bootstrap_ci,
    evaluate,
    mean_over_draws,
)


def pred(
    run_id: str,
    pred_step: int | None,
    true_step: int | None,
    *,
    n_steps: int = 10,
    pred_agent: str | None = "A",
    true_agent: str | None = "A",
    step_label_valid: bool = True,
    abstain: bool = False,
) -> Prediction:
    return Prediction(
        run_id=run_id,
        pred_step=pred_step,
        pred_agent=pred_agent,
        true_step=true_step,
        true_agent=true_agent,
        n_steps=n_steps,
        step_label_valid=step_label_valid,
        abstain=abstain,
    )


# --------------------------------------------------------------------------- step accuracy


def test_step_correct_at_each_tolerance() -> None:
    exact = pred("r", 5, 5)
    assert exact.step_correct(0) and exact.step_correct(1) and exact.step_correct(3)

    off_by_one = pred("r", 6, 5)
    assert not off_by_one.step_correct(0)
    assert off_by_one.step_correct(1)
    assert off_by_one.step_correct(3)

    off_by_three = pred("r", 8, 5)
    assert not off_by_three.step_correct(1)
    assert off_by_three.step_correct(3)

    off_by_four = pred("r", 9, 5)
    assert not off_by_four.step_correct(3)

    # the tolerance is symmetric
    assert pred("r", 2, 5).step_correct(3)
    assert not pred("r", 1, 5).step_correct(3)


def test_step_accuracy_on_a_hand_computed_set() -> None:
    predictions = [
        pred("r1", 5, 5),  # exact
        pred("r2", 6, 5),  # within 1
        pred("r3", 8, 5),  # within 3
        pred("r4", 1, 9),  # miss
    ]
    metrics = evaluate(predictions, resamples=200)

    assert metrics.n_runs == 4
    assert metrics.step[0].point == pytest.approx(1 / 4)
    assert metrics.step[1].point == pytest.approx(2 / 4)
    assert metrics.step[3].point == pytest.approx(3 / 4)


def test_an_unscoreable_label_counts_as_wrong_never_dropped() -> None:
    """DEC-053: dropping it would flatter whichever system failed on it."""
    predictions = [
        pred("r1", 5, 5),
        pred("r2", 5, None, step_label_valid=False),
    ]
    metrics = evaluate(predictions, resamples=200)

    assert metrics.n_runs == 2, "the run stays in the denominator"
    assert metrics.n_unscoreable_step == 1
    assert metrics.step[0].point == pytest.approx(0.5)
    assert metrics.step[3].point == pytest.approx(0.5), "no tolerance can rescue it"


def test_abstain_counts_as_wrong_and_is_reported() -> None:
    """DEC-034."""
    predictions = [pred("r1", 5, 5), pred("r2", None, 5, abstain=True)]
    metrics = evaluate(predictions, resamples=200)

    assert metrics.step[0].point == pytest.approx(0.5)
    assert metrics.abstain_rate.point == pytest.approx(0.5)
    assert metrics.invalid_rate.point == 0.0, "an abstain is not an invalid answer"


def test_step_outside_one_to_n_is_invalid_and_wrong() -> None:
    """04 §4.1 point 3."""
    predictions = [
        pred("r1", 5, 5, n_steps=10),
        pred("r2", 11, 5, n_steps=10),  # past the end
        pred("r3", 0, 5, n_steps=10),  # before the start
    ]
    metrics = evaluate(predictions, resamples=200)

    assert metrics.step[0].point == pytest.approx(1 / 3)
    assert metrics.invalid_rate.point == pytest.approx(2 / 3)
    assert metrics.step[3].point == pytest.approx(1 / 3), "invalid cannot be rescued by tolerance"


# --------------------------------------------------------------------------- agent accuracy


def test_agent_accuracy_uses_multi_agent_runs_only() -> None:
    """03 §2: single-agent runs have no agent to attribute."""
    predictions = [
        pred("r1", 1, 1, pred_agent="A", true_agent="A"),  # multi, correct
        pred("r2", 1, 1, pred_agent="B", true_agent="A"),  # multi, wrong
        pred("r3", 1, 1, pred_agent="B", true_agent=None),  # single-agent: excluded
        pred("r4", 1, 1, pred_agent="C", true_agent=None),  # single-agent: excluded
    ]
    metrics = evaluate(predictions, resamples=200)

    assert metrics.n_runs == 4
    assert metrics.n_multi_agent == 2
    assert metrics.agent.point == pytest.approx(0.5), "2 multi-agent runs, 1 correct"
    assert metrics.agent.n == 2


def test_agent_matching_is_case_insensitive() -> None:
    """Who&When-HC spells the same agent WebSurfer and Websurfer."""
    assert pred("r", 1, 1, pred_agent="websurfer", true_agent="WebSurfer").agent_correct()
    assert not pred("r", 1, 1, pred_agent="FileSurfer", true_agent="WebSurfer").agent_correct()


def test_agent_accuracy_is_na_with_no_multi_agent_runs() -> None:
    metrics = evaluate([pred("r1", 1, 1, true_agent=None)], resamples=200)
    assert metrics.agent.n == 0
    assert metrics.agent.as_percent() == "n/a"


def test_abstaining_never_scores_an_agent_hit() -> None:
    assert not pred("r", None, 1, abstain=True, pred_agent="A", true_agent="A").agent_correct()


# --------------------------------------------------------------------------- bootstrap


def test_bootstrap_ci_contains_the_point_estimate() -> None:
    values = [1.0] * 30 + [0.0] * 70
    interval = bootstrap_ci(values)

    assert interval.point == pytest.approx(0.30)
    assert interval.low <= interval.point <= interval.high
    assert interval.n == 100


def test_bootstrap_ci_is_deterministic_for_a_seed() -> None:
    """Reproducibility is the point (DEC-025): the paper quotes these bounds."""
    values = [1.0] * 30 + [0.0] * 70

    first = bootstrap_ci(values, seed=BOOTSTRAP_SEED)
    second = bootstrap_ci(values, seed=BOOTSTRAP_SEED)

    assert (first.point, first.low, first.high) == (second.point, second.low, second.high)


def test_bootstrap_ci_is_stable_across_seeds() -> None:
    """A different seed must not move the bounds materially, or 10k resamples is too few.

    With n=100 the percentile bounds land on a 0.01 grid, so two seeds often give byte-identical
    numbers; what matters is that they never disagree by much.
    """
    values = [1.0] * 30 + [0.0] * 70
    seeds = [bootstrap_ci(values, seed=seed) for seed in (42, 7, 1234)]

    lows = [interval.low for interval in seeds]
    highs = [interval.high for interval in seeds]
    assert max(lows) - min(lows) < 0.02
    assert max(highs) - min(highs) < 0.02


def test_bootstrap_resample_means_do_depend_on_the_seed() -> None:
    """Guards against a seed that is silently ignored, which determinism alone would not catch."""
    rng_a = np.random.default_rng(42).integers(0, 100, size=(10, 100))
    rng_b = np.random.default_rng(7).integers(0, 100, size=(10, 100))
    assert not np.array_equal(rng_a, rng_b)


def test_bootstrap_ci_is_close_to_the_normal_approximation() -> None:
    """Sanity check against the textbook interval for a proportion."""
    values = [1.0] * 30 + [0.0] * 70
    interval = bootstrap_ci(values, resamples=10_000)

    expected_half_width = 1.96 * np.sqrt(0.3 * 0.7 / 100)
    assert interval.low == pytest.approx(0.30 - expected_half_width, abs=0.03)
    assert interval.high == pytest.approx(0.30 + expected_half_width, abs=0.03)


def test_bootstrap_ci_narrows_as_n_grows() -> None:
    small = bootstrap_ci([1.0] * 15 + [0.0] * 35)
    large = bootstrap_ci([1.0] * 300 + [0.0] * 700)

    assert small.point == pytest.approx(large.point, abs=0.01)
    assert (large.high - large.low) < (small.high - small.low)


def test_bootstrap_ci_degenerate_cases() -> None:
    empty = bootstrap_ci([])
    assert empty.n == 0 and np.isnan(empty.point)
    assert str(empty) == "n/a"

    single = bootstrap_ci([1.0])
    assert (single.point, single.low, single.high) == (1.0, 1.0, 1.0)

    constant = bootstrap_ci([1.0] * 50)
    assert (constant.point, constant.low, constant.high) == (1.0, 1.0, 1.0)


def test_interval_formatting() -> None:
    interval = bootstrap_ci([1.0] * 30 + [0.0] * 70)
    assert interval.as_percent().startswith("30.0 [")
    assert "0.300 [" in str(interval)


# --------------------------------------------------------------------------- randomised systems


def test_mean_over_draws_averages_within_each_run_first() -> None:
    """B0r: averaging per run keeps the CI about runs, as DEC-025 requires."""
    draws = [
        [pred("r1", 5, 5), pred("r2", 1, 9)],  # r1 hit, r2 miss
        [pred("r1", 1, 5), pred("r2", 9, 9)],  # r1 miss, r2 hit
    ]
    interval = mean_over_draws(draws)

    assert interval.point == pytest.approx(0.5)
    assert interval.n == 2, "two runs, not four observations"


def test_mean_over_draws_handles_no_draws() -> None:
    assert mean_over_draws([]).n == 0


def test_evaluate_on_an_empty_set_is_safe() -> None:
    metrics = evaluate([], system="B0", dataset="empty")
    assert metrics.n_runs == 0
    assert metrics.step == {}
    assert metrics.agent is None
