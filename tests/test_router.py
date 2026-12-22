"""Router unit tests on small fake data (04 §3.3-3.6). No database, no API, no real model.

The properties pinned here are the ones a wrong router would violate silently:

* the signal split between pre-router and cascade (a leak there makes the cost model a lie);
* the two cost models, which differ by exactly the cheap call on escalated runs;
* τ-sweep monotonicity and the grid spanning always-cheap to always-strong (06 §: explicitly a
  required unit test);
* the operating-point rule, including its documented fallback;
* oracle = cheap OR strong, and the random control being matched at the rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agentdoctor.router.escalation import (
    N_FOLDS,
    ROUTERS,
    NotEnoughDataError,
    fit_escalation_model,
)
from agentdoctor.router.references import (
    always_cheap,
    always_strong,
    headroom,
    oracle_router,
    random_router,
)
from agentdoctor.router.signals import (
    CASCADE_ONLY_SIGNALS,
    CASCADE_SIGNALS,
    PRE_ROUTER_SIGNALS,
    CheapAnswer,
    SignalTable,
    build_signal_table,
    scorer_signals,
    scorer_signals_for_run,
    softmax,
)
from agentdoctor.router.sweep import (
    TAU_GRID,
    CostAccuracyCurve,
    CostModel,
    choose_master_operating_point,
    choose_operating_point,
    cost_accuracy_curve,
    route,
    sweep_tau,
)

COST = CostModel(cheap_usd=0.001, strong_usd=0.008)


# --------------------------------------------------------------------------- signals


def test_pre_router_cannot_see_the_cheap_answer() -> None:
    """The whole point of two routers: the pre-router decides before paying for the cheap call."""
    for signal in CASCADE_ONLY_SIGNALS:
        assert signal not in PRE_ROUTER_SIGNALS, f"{signal} leaks the cheap answer"
    assert (*PRE_ROUTER_SIGNALS, *CASCADE_ONLY_SIGNALS) == CASCADE_SIGNALS
    assert len(PRE_ROUTER_SIGNALS) == 5 and len(CASCADE_SIGNALS) == 9


def test_softmax_sums_to_one_and_survives_large_scores() -> None:
    assert softmax(np.array([1.0, 2.0, 3.0])).sum() == pytest.approx(1.0)
    big = softmax(np.array([1000.0, 999.0]))
    assert np.isfinite(big).all() and big.sum() == pytest.approx(1.0)


def test_a_peaked_ranking_has_high_margin_and_low_entropy() -> None:
    peaked = scorer_signals_for_run("r", [1, 2, 3], np.array([9.0, 0.0, 0.0]), n_steps=3,
                                    n_agents=2)
    flat = scorer_signals_for_run("r", [1, 2, 3], np.array([1.0, 1.0, 1.0]), n_steps=3, n_agents=2)

    assert peaked.top1_step == 1
    assert peaked.margin > flat.margin
    assert peaked.entropy < flat.entropy
    assert flat.entropy == pytest.approx(np.log(3))


def test_a_single_step_run_is_maximally_confident() -> None:
    only = scorer_signals_for_run("r", [1], np.array([0.5]), n_steps=1, n_agents=1)
    assert only.top1_prob == pytest.approx(1.0)
    assert only.margin == pytest.approx(1.0)
    assert only.entropy == pytest.approx(0.0, abs=1e-9)


def _frame(run_id: str, scores: list[float], n_agents: int = 2) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": run_id,
            "idx": list(range(1, len(scores) + 1)),
            "n_steps_run": len(scores),
            "n_agents": float(n_agents),
        }
    )


def test_scorer_signals_are_computed_per_run() -> None:
    frame = pd.concat([_frame("a", [1.0, 0.0]), _frame("b", [0.0, 5.0])], ignore_index=True)
    signals = scorer_signals(frame, np.array([1.0, 0.0, 0.0, 5.0]))

    assert set(signals) == {"a", "b"}
    assert signals["a"].top1_step == 1
    assert signals["b"].top1_step == 2


def test_an_abstention_gets_the_largest_possible_step_distance() -> None:
    """Zero would read as perfect agreement with the scorer, which is the opposite of the truth."""
    frame = _frame("a", [1.0, 0.0, 0.0])
    signals = scorer_signals(frame, np.array([1.0, 0.0, 0.0]))
    table = build_signal_table(
        signals, {"a": CheapAnswer(run_id="a", step=None, abstained=True)}
    )

    row = table.frame.iloc[0]
    assert row["cheap_abstained"] == 1.0
    assert row["cheap_step_distance"] == 3.0  # the run's own length
    assert row["cheap_matches_scorer_top1"] == 0.0


def test_signal_table_reports_a_missing_signal_by_name() -> None:
    table = SignalTable(frame=pd.DataFrame({"run_id": ["a"], "scorer_top1_prob": [0.5]}))
    with pytest.raises(KeyError, match="scorer_margin"):
        table.matrix(PRE_ROUTER_SIGNALS)


# --------------------------------------------------------------------------- the decision rule


def test_tau_zero_escalates_nothing_and_tau_one_escalates_everything() -> None:
    probability = np.array([0.0, 0.5, 0.99])
    cheap = np.array([1, 0, 0])
    strong = np.array([0, 1, 1])

    at_zero = route(probability, 0.0, cheap_correct=cheap, strong_correct=strong, cost=COST,
                    cascade=False)
    at_one = route(probability, 1.0, cheap_correct=cheap, strong_correct=strong, cost=COST,
                   cascade=False)

    assert at_zero.escalation_rate == 0.0
    assert at_zero.cost_per_run == pytest.approx(COST.cheap_usd)
    assert at_one.escalation_rate == 1.0
    assert at_one.cost_per_run == pytest.approx(COST.strong_usd)


def test_the_tau_grid_spans_zero_to_one_in_hundredths() -> None:
    assert TAU_GRID[0] == 0.0 and TAU_GRID[-1] == 1.0
    assert len(TAU_GRID) == 101


def test_escalation_rate_is_monotone_in_tau() -> None:
    """06 §: required unit test. A non-monotone sweep means the rule was applied wrongly."""
    rng = np.random.default_rng(0)
    probability = rng.random(50)
    curve = sweep_tau(
        probability,
        cheap_correct=rng.integers(0, 2, 50),
        strong_correct=rng.integers(0, 2, 50),
        cost=COST,
        cascade=False,
    )
    rates = [point.escalation_rate for point in curve]
    assert rates == sorted(rates)


def test_the_two_cost_models_differ_by_exactly_the_cheap_call() -> None:
    probability = np.array([0.1, 0.9])
    kwargs = {
        "cheap_correct": np.array([1, 1]),
        "strong_correct": np.array([1, 1]),
        "cost": COST,
    }
    pre = route(probability, 0.5, cascade=False, **kwargs)
    cascade = route(probability, 0.5, cascade=True, **kwargs)

    # One of two runs escalates: pre pays strong once + cheap once; cascade pays cheap twice +
    # strong once. The difference is one cheap call over two runs.
    assert cascade.cost_per_run - pre.cost_per_run == pytest.approx(COST.cheap_usd / 2)
    assert cascade.accuracy == pre.accuracy


def test_cascade_never_costs_less_than_always_cheap() -> None:
    curve = sweep_tau(
        np.linspace(0, 1, 20),
        cheap_correct=np.ones(20),
        strong_correct=np.ones(20),
        cost=COST,
        cascade=True,
    )
    assert min(point.cost_per_run for point in curve) >= COST.cheap_usd


# --------------------------------------------------------------------------- operating point


def test_operating_point_picks_the_cheapest_tau_that_clears_the_bar() -> None:
    # p̂ = 0.2 on wrong-cheap runs, 0.8 on right-cheap ones: a perfectly separating signal.
    probability = np.array([0.2, 0.2, 0.8, 0.8, 0.8])
    cheap = np.array([0, 0, 1, 1, 1])
    strong = np.array([1, 1, 1, 1, 1])
    curve = cost_accuracy_curve(
        probability, cheap_correct=cheap, strong_correct=strong, cost=COST, cascade=False
    )

    chosen = choose_operating_point(curve.points, strong_accuracy=1.0)
    assert chosen.target_met and not chosen.fallback_used
    assert chosen.point.accuracy >= 0.9
    assert 0.2 < chosen.tau <= 0.8, "escalate the two wrong runs and nothing else"
    assert chosen.point.escalation_rate == pytest.approx(0.4)


def test_operating_point_says_so_when_the_target_cannot_be_met() -> None:
    """04 §3.5's fallback must be visibly a fallback, not quietly presented as the chosen tau."""
    probability = np.array([0.5, 0.5])
    curve = cost_accuracy_curve(
        probability,
        cheap_correct=np.array([0, 0]),
        strong_correct=np.array([0, 0]),
        cost=COST,
        cascade=False,
    )
    chosen = choose_operating_point(curve.points, strong_accuracy=1.0)

    assert not chosen.target_met
    assert chosen.fallback_used
    assert "TARGET MISSED" in chosen.note


def test_empty_curve_is_reported_not_crashed() -> None:
    chosen = choose_operating_point([], strong_accuracy=0.5)
    assert not chosen.found and chosen.note == "empty curve"


# --------------------------------------------------- DEC-082's operating point (08 §'s criterion)


def _curve_for_master() -> CostAccuracyCurve:
    """A perfectly separating signal: escalating the two wrong runs fixes both."""
    probability = np.array([0.2, 0.2, 0.8, 0.8, 0.8])
    return cost_accuracy_curve(
        probability,
        cheap_correct=np.array([0, 0, 1, 1, 1]),
        strong_correct=np.array([1, 1, 1, 1, 1]),
        cost=COST,
        cascade=False,
    )


def test_master_point_takes_the_most_accurate_tau_inside_the_cost_ceiling() -> None:
    """DEC-082 ranks on accuracy under 08 §'s cost ceiling, where 04 §3.5 ranks on cost."""
    curve = _curve_for_master()
    chosen = choose_master_operating_point(
        curve.points, strong_cost=COST.strong_usd, beats_control=lambda _point: True
    )

    assert chosen.found and chosen.beats_control
    assert chosen.point.accuracy == pytest.approx(1.0), "the ceiling is wide enough to fix both"
    assert chosen.point.cost_per_run <= chosen.cost_ceiling + 1e-12
    assert chosen.cost_share <= 0.5 + 1e-9
    assert "DEC-082" in chosen.note


def test_master_point_rejects_candidates_that_do_not_beat_their_control() -> None:
    """The control test is part of the rule, and what it rejected has to be visible."""
    curve = _curve_for_master()
    best = max(
        point.accuracy
        for point in curve.points
        if point.cost_per_run <= 0.5 * COST.strong_usd + 1e-12
    )
    chosen = choose_master_operating_point(
        curve.points,
        strong_cost=COST.strong_usd,
        # Refuse exactly the top of the ranking, as a control at that rate would.
        beats_control=lambda point: point.accuracy < best,
    )

    assert chosen.found
    assert chosen.point.accuracy < best
    assert chosen.rejected, "a rejected candidate must be recorded, not silently skipped"
    assert all(accuracy >= chosen.point.accuracy for _tau, accuracy in chosen.rejected)


def test_master_point_refuses_rather_than_falls_back() -> None:
    """DEC-082: if no tau qualifies, nothing is frozen and the artefact says why."""
    curve = _curve_for_master()
    chosen = choose_master_operating_point(
        curve.points, strong_cost=COST.strong_usd, beats_control=lambda _point: False
    )
    assert not chosen.found
    assert "NO QUALIFYING TAU" in chosen.note

    empty = choose_master_operating_point(
        [], strong_cost=COST.strong_usd, beats_control=lambda _point: True
    )
    assert not empty.found and empty.note == "empty curve"


def test_master_point_needs_a_cost_ceiling_it_can_compute() -> None:
    """With no strong-arm cost there is no 50% of it, which is a refusal rather than a guess."""
    chosen = choose_master_operating_point(
        _curve_for_master().points, strong_cost=0.0, beats_control=lambda _point: True
    )
    assert not chosen.found and "cost ceiling" in chosen.note


def test_pareto_frontier_drops_dominated_points() -> None:
    curve = cost_accuracy_curve(
        np.array([0.1, 0.4, 0.9]),
        cheap_correct=np.array([1, 0, 1]),
        strong_correct=np.array([1, 1, 1]),
        cost=COST,
        cascade=False,
    )
    frontier = curve.pareto()
    costs = [point.cost_per_run for point in frontier]
    accuracies = [point.accuracy for point in frontier]

    assert costs == sorted(costs)
    assert accuracies == sorted(accuracies)


def test_at_cost_fraction_respects_the_budget() -> None:
    curve = cost_accuracy_curve(
        np.linspace(0, 1, 11),
        cheap_correct=np.zeros(11),
        strong_correct=np.ones(11),
        cost=COST,
        cascade=False,
    )
    point = curve.at_cost_fraction(0.5, strong_cost=COST.strong_usd)
    assert point is not None
    assert point.cost_per_run <= 0.5 * COST.strong_usd


# --------------------------------------------------------------------------- reference routers


def test_oracle_is_cheap_or_strong() -> None:
    cheap = np.array([1, 0, 0, 1])
    strong = np.array([0, 1, 0, 1])
    oracle = oracle_router(cheap, strong, COST)

    # cheap OR strong = [1, 1, 0, 1] -> 75%
    assert oracle.accuracy.point == pytest.approx(0.75)
    assert oracle.escalation_rate == pytest.approx(0.5)


def test_oracle_can_beat_always_strong() -> None:
    """Not a bug: the cheap arm sometimes gets a run the strong arm misses."""
    cheap = np.array([1, 0])
    strong = np.array([0, 1])
    assert oracle_router(cheap, strong, COST).accuracy.point > always_strong(
        strong, COST
    ).accuracy.point


def test_always_cheap_and_always_strong_are_the_two_ends() -> None:
    cheap, strong = np.array([1, 0]), np.array([1, 1])
    assert always_cheap(cheap, COST).cost_per_run == COST.cheap_usd
    assert always_cheap(cheap, COST).escalation_rate == 0.0
    assert always_strong(strong, COST).cost_per_run == COST.strong_usd
    assert always_strong(strong, COST).escalation_rate == 1.0


def test_random_router_is_matched_at_the_rate_and_is_deterministic() -> None:
    cheap = np.array([1, 1, 0, 0, 0, 0, 1, 1, 0, 1])
    strong = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 0])

    first = random_router(cheap, strong, COST, rate=0.4, draws=200, seed=7)
    second = random_router(cheap, strong, COST, rate=0.4, draws=200, seed=7)

    assert first.escalation_rate == pytest.approx(0.4)
    assert first.accuracy.point == pytest.approx(second.accuracy.point), "seeded, so reproducible"
    # Expected accuracy at rate r is (1-r)*cheap + r*strong; 1,000 draws should be close.
    expected = 0.6 * cheap.mean() + 0.4 * strong.mean()
    assert first.accuracy.point == pytest.approx(expected, abs=0.05)


def test_random_router_at_rate_zero_is_always_cheap() -> None:
    cheap, strong = np.array([1, 0, 1]), np.array([0, 1, 0])
    at_zero = random_router(cheap, strong, COST, rate=0.0, draws=10)
    assert at_zero.accuracy.point == pytest.approx(cheap.mean())


def test_headroom_returns_the_four_references_in_order() -> None:
    cheap = np.array([1, 0, 1, 0, 1, 1, 0, 1, 1, 0])
    strong = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1])
    rows = headroom(cheap, strong, COST, resamples=200)

    assert [row.name for row in rows][:3] == ["always-cheap", "always-strong", "oracle policy"]
    assert rows[3].name.startswith("random policy")
    # The random control is matched to the oracle's rate when no router rate is given.
    assert rows[3].escalation_rate == pytest.approx(rows[2].escalation_rate, abs=0.05)


def test_cost_model_ratio() -> None:
    assert CostModel(cheap_usd=0.001, strong_usd=0.008).ratio == pytest.approx(8.0)


# --------------------------------------------------------------------------- escalation model


def _fake_table(n: int = 60, seed: int = 0) -> SignalTable:
    """A table where a high scorer margin really does predict a correct cheap answer."""
    rng = np.random.default_rng(seed)
    margin = rng.random(n)
    correct = (margin + rng.normal(0, 0.1, n) > 0.5).astype(int)
    return SignalTable(
        frame=pd.DataFrame(
            {
                "run_id": [f"r{i:03d}" for i in range(n)],
                "scorer_top1_prob": margin * 0.8 + 0.1,
                "scorer_margin": margin,
                "scorer_entropy": 1 - margin,
                "n_steps": rng.integers(3, 20, n).astype(float),
                "n_agents": rng.integers(1, 4, n).astype(float),
                "cheap_matches_scorer_top1": correct.astype(float),
                "cheap_step_distance": (1 - correct) * 3.0,
                "cheap_confidence": margin,
                "cheap_abstained": np.zeros(n),
                "cheap_correct": correct,
            }
        )
    )


@pytest.mark.parametrize("router", sorted(ROUTERS))
def test_cross_fitting_gives_every_run_an_out_of_fold_probability(router: str) -> None:
    table = _fake_table()
    model = fit_escalation_model(table, router)

    assert model.n_runs == len(table.frame)
    assert len(model.oof_probability) == model.n_runs
    assert ((model.oof_probability > 0) & (model.oof_probability < 1)).all()
    assert model.n_folds == N_FOLDS
    assert set(model.coefficients) == set(ROUTERS[router])


def test_the_model_learns_the_planted_signal() -> None:
    model = fit_escalation_model(_fake_table(), "pre")
    # A bigger margin means a more likely correct cheap answer, so the coefficient is positive.
    assert model.coefficients["scorer_margin"] > 0


def test_fitting_refuses_a_single_class() -> None:
    table = _fake_table()
    table.frame["cheap_correct"] = 1
    with pytest.raises(NotEnoughDataError, match="always"):
        fit_escalation_model(table, "pre")


def test_fitting_refuses_too_few_runs_for_five_folds() -> None:
    table = _fake_table(n=12)
    table.frame["cheap_correct"] = [1, 1, 0] + [1] * 9  # smaller class has 1 run
    with pytest.raises(NotEnoughDataError, match="below 5 folds"):
        fit_escalation_model(table, "pre")


def test_unknown_router_name_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown router"):
        fit_escalation_model(_fake_table(), "magic")


def test_predict_probability_needs_a_fitted_model() -> None:
    from agentdoctor.router.escalation import EscalationModel

    model = EscalationModel(router="pre", signals=PRE_ROUTER_SIGNALS)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_probability(np.zeros((1, 5)))


# --------------------------------------------------------------------------- the report


def test_report_labels_itself_exploratory_and_frozen_nothing() -> None:
    from agentdoctor.router.run_router import RouterRun, render_report

    cheap = np.array([1, 0, 1, 1])
    strong = np.array([1, 1, 1, 0])
    result = RouterRun(
        n_runs=4,
        cost=COST,
        cheap_correct=cheap,
        strong_correct=strong,
        references=headroom(cheap, strong, COST, resamples=200),
    )
    text = render_report(result)

    assert "exploratory, not frozen" in text
    assert "Nothing in this report is frozen" in text
    assert "always-cheap" in text and "oracle policy" in text and "random policy" in text
    assert "DEC-060" in text
