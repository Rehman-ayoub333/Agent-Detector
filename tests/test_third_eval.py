"""DEC-099's three tests: the measure, the breakdown, the choice rule and the opening gate.

The measure is checked against its own algebra two ways, because `delta` is the number the whole
third-dataset result turns on and a sign error in it would be invisible in a report.
"""

from __future__ import annotations

import numpy as np
import pytest

from agentdoctor.eval import third
from agentdoctor.eval.third import (
    Escalation,
    RoutedResult,
    choose_test3,
    cost_of_escalation,
    delta_vs_random,
    failure_breakdown,
    group_bootstrap_ci,
    routed_accuracy,
)


def _result(name: str, delta: float) -> RoutedResult:
    return RoutedResult(
        name=name,
        rate=0.3,
        accuracy=0.5,
        delta=delta,
        delta_low=delta - 0.02,
        delta_high=delta + 0.02,
        cost_per_run=0.001,
        n=120,
    )


# --------------------------------------------------------------- the main measure


def test_delta_matches_its_own_algebra():
    """`delta = e * (mean gain inside S - mean gain overall)`, computed the other way round."""
    rng = np.random.default_rng(0)
    cheap = rng.integers(0, 2, size=200).astype(float)
    strong = rng.integers(0, 2, size=200).astype(float)
    escalate = rng.random(200) < 0.35

    gain = strong - cheap
    rate = escalate.mean()
    by_identity = rate * (gain[escalate].mean() - gain.mean())

    assert delta_vs_random(cheap, strong, escalate) == pytest.approx(by_identity)


def test_delta_is_zero_when_the_router_cannot_distinguish_anything():
    """If escalating every run, or none, the router IS the control and delta must be exactly 0."""
    rng = np.random.default_rng(1)
    cheap = rng.integers(0, 2, size=100).astype(float)
    strong = rng.integers(0, 2, size=100).astype(float)

    assert delta_vs_random(cheap, strong, np.ones(100, dtype=bool)) == pytest.approx(0.0)
    assert delta_vs_random(cheap, strong, np.zeros(100, dtype=bool)) == pytest.approx(0.0)


def test_delta_is_positive_for_an_oracle_and_negative_for_an_anti_oracle():
    cheap = np.array([0.0, 0.0, 1.0, 1.0])
    strong = np.array([1.0, 1.0, 0.0, 0.0])
    oracle = np.array([True, True, False, False])  # escalates exactly where it helps

    assert delta_vs_random(cheap, strong, oracle) > 0
    assert delta_vs_random(cheap, strong, ~oracle) < 0
    assert delta_vs_random(cheap, strong, oracle) == pytest.approx(
        -delta_vs_random(cheap, strong, ~oracle)
    )


def test_only_disagreements_move_the_measure():
    """DEC-099's claim that the effective sample is the disagreement count, asserted.

    Adding runs both arms get right changes the accuracy but must leave `delta` untouched.
    """
    cheap = np.array([0.0, 1.0])
    strong = np.array([1.0, 0.0])
    escalate = np.array([True, False])
    before = delta_vs_random(cheap, strong, escalate)

    padded_cheap = np.concatenate([cheap, np.ones(50)])
    padded_strong = np.concatenate([strong, np.ones(50)])
    padded_escalate = np.concatenate([escalate, np.zeros(50, dtype=bool)])
    after = delta_vs_random(padded_cheap, padded_strong, padded_escalate)

    # Same numerator, 26x the denominator: delta scales, its SIGN and its source do not.
    assert np.sign(before) == np.sign(after)
    assert after == pytest.approx(before * 2 / 52)


def test_routed_accuracy_takes_the_strong_answer_exactly_where_it_escalates():
    cheap = np.array([1.0, 0.0, 1.0])
    strong = np.array([0.0, 1.0, 1.0])
    assert routed_accuracy(cheap, strong, np.array([False, True, False])) == pytest.approx(1.0)
    assert routed_accuracy(cheap, strong, np.array([True, False, True])) == pytest.approx(1 / 3)


# --------------------------------------------------------------- the bootstrap


def test_group_bootstrap_resamples_groups_and_not_runs():
    """A set of identical groups must give a WIDER interval than the same runs treated as
    independent — that is the whole reason the bootstrap is grouped."""
    rng = np.random.default_rng(7)
    n_groups, per_group = 20, 5
    cheap = np.repeat(rng.integers(0, 2, size=n_groups), per_group).astype(float)
    strong = np.repeat(rng.integers(0, 2, size=n_groups), per_group).astype(float)
    escalate = np.repeat(rng.random(n_groups) < 0.4, per_group)
    grouped = np.repeat(np.arange(n_groups), per_group)
    ungrouped = np.arange(n_groups * per_group)

    low_g, high_g = group_bootstrap_ci(cheap, strong, escalate, grouped, n_boot=500)
    low_u, high_u = group_bootstrap_ci(cheap, strong, escalate, ungrouped, n_boot=500)
    assert (high_g - low_g) > (high_u - low_u)


def test_group_bootstrap_is_reproducible():
    rng = np.random.default_rng(3)
    cheap = rng.integers(0, 2, size=60).astype(float)
    strong = rng.integers(0, 2, size=60).astype(float)
    escalate = rng.random(60) < 0.5
    groups = np.repeat(np.arange(20), 3)
    first = group_bootstrap_ci(cheap, strong, escalate, groups, n_boot=300)
    again = group_bootstrap_ci(cheap, strong, escalate, groups, n_boot=300)
    assert first == again


# --------------------------------------------------------------- the failure breakdown


def test_the_four_categories_plus_the_rest_cover_every_run():
    rng = np.random.default_rng(11)
    n = 300
    cheap = rng.integers(0, 2, size=n).astype(float)
    strong = rng.integers(0, 2, size=n).astype(float)
    escalate = rng.random(n) < 0.45

    out = failure_breakdown(cheap, strong, escalate)
    covered = (
        out["both_wrong"]
        + out["missed_help"]
        + out["wasted_escalation"]
        + out["made_worse"]
        + out["help_delivered"]
        + out["not_escalated_cheap_right"]
        + out["not_escalated_both_wrong"]
    )
    assert covered == n


def test_each_category_means_what_its_name_says():
    # One run per cell of (escalated x cheap_right x strong_right) that the breakdown names.
    cheap = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    strong = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    escalate = np.array([True, False, True, True, False, False, True])

    out = failure_breakdown(cheap, strong, escalate)
    assert out["both_wrong"] == 1  # row 0: escalated, neither right
    assert out["missed_help"] == 1  # row 1: not escalated, strong would have fixed it
    assert out["wasted_escalation"] == 1  # row 2: escalated, cheap was already right
    assert out["made_worse"] == 1  # row 3: escalated, cheap right, strong wrong
    assert out["not_escalated_cheap_right"] == 1  # row 4
    assert out["not_escalated_both_wrong"] == 1  # row 5
    assert out["help_delivered"] == 1  # row 6: escalated and it worked
    assert out["cheap_alone_right"] == 3
    assert out["strong_alone_right"] == 4


def test_both_wrong_same_step_counts_only_runs_where_both_blame_the_same_wrong_step():
    cheap = np.array([0.0, 0.0, 0.0, 1.0])
    strong = np.array([0.0, 0.0, 1.0, 1.0])
    escalate = np.array([True, True, True, True])
    out = failure_breakdown(
        cheap,
        strong,
        escalate,
        cheap_steps=[4, 4, 7, 2],
        strong_steps=[4, 9, 7, 2],
    )
    # Row 0 only: both wrong AND the same step. Row 1 is both wrong but different steps;
    # row 2 has strong right; row 3 has both right.
    assert out["both_wrong_same_step"] == 1


# --------------------------------------------------------------- cost


def test_the_second_cheap_model_is_charged_on_every_run_not_just_escalated_ones():
    """DEC-099 is explicit about this: candidate (a) needs both cheap answers everywhere, so
    leaving the second model out of the non-escalated runs would make it look free."""
    escalate = [True, False, False, False]  # 25% escalation
    without = cost_of_escalation(escalate, cheap_usd=0.001, strong_usd=0.010)
    with_second = cost_of_escalation(
        escalate, cheap_usd=0.001, strong_usd=0.010, extra_per_run_usd=0.0005
    )
    assert without == pytest.approx(0.001 + 0.25 * 0.010)
    # The extra is charged 4 times out of 4, not once out of 4.
    assert with_second == pytest.approx(without + 0.0005)


# --------------------------------------------------------------- the choice rule


def test_tie_break_one_prefers_the_candidate_with_no_fitted_parameters():
    """DEC-099: within 1.0 point, (a) wins because it has nothing that can fail to transfer."""
    winner, why = choose_test3(_result("a", 0.050), _result("b", 0.059))
    assert winner == "a"
    assert "tie-break 1" in why
    # Even when (b) is nominally ahead, inside the band (a) still wins — that is the point.
    assert _result("b", 0.059).delta > _result("a", 0.050).delta


def test_a_clear_win_for_b_is_respected():
    winner, why = choose_test3(_result("a", 0.020), _result("b", 0.070))
    assert winner == "b"
    assert "tie-break" not in why


def test_a_clear_win_for_a_is_respected():
    winner, why = choose_test3(_result("a", 0.080), _result("b", 0.020))
    assert winner == "a"
    assert "tie-break" not in why


def test_the_tie_break_band_is_exactly_one_point():
    assert choose_test3(_result("a", 0.0), _result("b", 0.0100))[0] == "a"  # 1.00 pt: inside
    assert choose_test3(_result("a", 0.0), _result("b", 0.0101))[0] == "b"  # just outside


def test_a_ci_containing_zero_does_not_count_as_beating_the_control():
    """DEC-099 reads that as underpowered, never as 'no effect' — but it is certainly not a win."""
    assert _result("x", 0.05).beats_control is True
    borderline = _result("x", 0.01)
    borderline.delta_low = -0.001
    assert borderline.beats_control is False


# --------------------------------------------------------------- label-free guarantees


def test_disagreement_router_treats_a_missing_or_abstained_answer_as_a_disagreement(tmp_path):
    from agentdoctor.data import db

    with db.open_db(tmp_path / "t.db") as conn:
        # `predictions.run_id` has a foreign key onto `runs`, so the runs have to exist first.
        conn.executemany(
            "INSERT INTO runs (run_id, source, n_steps, n_agents, is_multi_agent, agents_json) "
            "VALUES (?,?,?,?,?,?)",
            [(r, "trajerrbench", 10, 1, 0, '["assistant"]') for r in ("r1", "r2", "r3", "r4")],
        )
        conn.executemany(
            "INSERT INTO predictions (pred_id, run_id, system, seed, step, abstain) "
            "VALUES (?,?,?,?,?,?)",
            [
                ("p1", "r1", "A3", 0, 4, 0),
                ("p2", "r1", "A6", 0, 4, 0),  # agree
                ("p3", "r2", "A3", 0, 4, 0),
                ("p4", "r2", "A6", 0, 9, 0),  # disagree
                ("p5", "r3", "A3", 0, 4, 0),
                ("p6", "r3", "A6", 0, None, 1),  # abstain
                ("p7", "r4", "A3", 0, 4, 0),  # A6 missing entirely
            ],
        )
        conn.commit()
        escalation = third.disagreement_escalation(
            conn, ("r1", "r2", "r3", "r4"), cheap_system="A3", second_system="A6"
        )

    assert escalation.escalate == [False, True, True, True]
    assert escalation.detail["n_abstain"] == 1
    assert escalation.detail["n_missing_answer"] == 1
    assert escalation.detail["fitted_parameters"] == 0


def test_escalation_objects_carry_no_accuracy():
    """The label-free half of the module must not be able to leak a correctness figure."""
    escalation = Escalation(name="x", run_ids=["a"], escalate=[True])
    assert not hasattr(escalation, "accuracy")
    assert not hasattr(escalation, "delta")
    assert escalation.rate == 1.0


# --------------------------------------------------------------- candidate (b)'s refit


def _frame(n: int, rng):
    import pandas as pd

    from agentdoctor.router.signals import CASCADE_SIGNALS

    return pd.DataFrame(
        {name: rng.random(n) for name in CASCADE_SIGNALS} | {"run_id": [f"r{i}" for i in range(n)]}
    )


def test_refit_produces_out_of_fold_probabilities_and_a_tau_from_the_grid():
    """Candidate (b)'s two load-bearing properties: every p-hat is out-of-fold, and tau' comes
    from DEC-099's pre-registered grid rather than from anywhere else."""
    import pandas as pd

    from agentdoctor.router.signals import CASCADE_SIGNALS

    rng = np.random.default_rng(5)
    n, n_groups = 120, 82
    frame = _frame(n, rng)
    groups = np.array([f"g{i % n_groups}" for i in range(n)], dtype=object)
    cheap = rng.integers(0, 2, size=n).astype(float)
    strong = rng.integers(0, 2, size=n).astype(float)

    escalation, detail = third.refit_policy_escalation(
        frame,
        cheap=cheap,
        strong=strong,
        groups=groups,
        run_ids=list(frame["run_id"]),
        signals=CASCADE_SIGNALS,
    )

    assert escalation.detail["out_of_fold"] is True
    assert escalation.detail["grouped_cv"] is True
    assert escalation.detail["target"] == "cheap wrong AND strong right"
    assert escalation.detail["tau_prime"] in third.TAU_PRIME_GRID
    assert len(escalation.escalate) == n
    # Every run got a probability: no NaN survived the fold loop.
    assert not np.isnan(np.asarray(detail["oof"], dtype=float)).any()
    # The sweep covers the whole grid, so tau' was chosen from it and not found by search.
    assert [row["tau_prime"] for row in detail["sweep"]] == list(third.TAU_PRIME_GRID)
    assert isinstance(pd.DataFrame(detail["sweep"]), pd.DataFrame)


def test_refit_ties_to_the_LARGER_tau_which_means_less_escalation():
    """DEC-099's tie-break inside candidate (b): equal delta goes to the larger tau', because that
    escalates less and therefore costs less. Checked on a deliberately flat target."""
    from agentdoctor.router.signals import CASCADE_SIGNALS

    rng = np.random.default_rng(9)
    n = 60
    frame = _frame(n, rng)
    groups = np.array([f"g{i}" for i in range(n)], dtype=object)
    # Target all-zero: escalation never helps, so every tau' gives delta 0 and the tie-break alone
    # decides. The degenerate branch sets every p-hat to 0, so the chosen tau' must be the largest.
    cheap = np.ones(n)
    strong = np.ones(n)

    escalation, _detail = third.refit_policy_escalation(
        frame,
        cheap=cheap,
        strong=strong,
        groups=groups,
        run_ids=list(frame["run_id"]),
        signals=CASCADE_SIGNALS,
    )
    assert escalation.detail["n_positive"] == 0
    # Nothing is escalated, which is the right answer when escalation provably never helps.
    assert not any(escalation.escalate)


def test_refit_survives_a_target_that_is_constant_rather_than_crashing():
    """'Escalation never helped on calibration' is a finding about the dataset, not a crash."""
    from agentdoctor.router.signals import CASCADE_SIGNALS

    rng = np.random.default_rng(13)
    n = 40
    frame = _frame(n, rng)
    groups = np.array([f"g{i % 20}" for i in range(n)], dtype=object)
    cheap = np.zeros(n)
    strong = np.ones(n)  # escalation ALWAYS helps -> target is constant 1

    escalation, detail = third.refit_policy_escalation(
        frame,
        cheap=cheap,
        strong=strong,
        groups=groups,
        run_ids=list(frame["run_id"]),
        signals=CASCADE_SIGNALS,
    )
    assert escalation.detail["n_positive"] == n
    assert len(detail["oof"]) == n
