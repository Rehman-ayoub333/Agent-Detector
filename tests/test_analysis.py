"""The pre-registered M4 analysis (03 §8.1, 04 §6.6), on synthetic data only.

**No real prediction, no label, no test set.** Every fixture here is built by hand so the expected
answer is known in advance — which is the only way to test a statistic. The analysis plan was
written before the test results exist, and these tests are what make "written before" checkable.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentdoctor.data import db
from agentdoctor.eval.analysis import (
    AD_VARIANTS,
    BASELINE_SYSTEMS,
    MAX_COST_RATIO,
    MIN_ACCURACY_RATIO,
    NON_INFERIORITY_MARGIN_POINTS,
    RANDOM_ROUTER_DRAWS,
    TableInputs,
    beats_random,
    comparison_family,
    cost_accuracy_curve,
    curve_point,
    exact_mcnemar,
    holm,
    non_inferiority,
    oracle_escalation,
    paired_bootstrap_difference,
    pareto_front,
    random_router,
    render_tables,
    route,
    table_t4,
)
from agentdoctor.eval.analysis_inputs import REQUIRED, collect, describe
from agentdoctor.eval.metrics import Interval, Prediction
from agentdoctor.schema import Label, Meta, Run, Step, Task


def preds(correct: list[bool], *, prefix: str = "r") -> list[Prediction]:
    """One synthetic prediction per run: step 1 is right, step 2 is wrong."""
    return [
        Prediction(
            run_id=f"{prefix}{i}",
            pred_step=1 if ok else 2,
            pred_agent="node_0" if ok else "node_1",
            true_step=1,
            true_agent="node_0",
            n_steps=5,
        )
        for i, ok in enumerate(correct)
    ]


def _toy_run() -> Run:
    """One synthetic run, so a `predictions` row has something to point its foreign key at."""
    return Run(
        run_id="r1",
        source="who_when_pro",
        task=Task(question="q"),
        agents=["node_0", "node_1"],
        steps=[Step(idx=i + 1, agent="node_0", kind="message", content="x") for i in range(5)],
        label=Label(agent="node_0", step=1, mode="R.4", family="reasoning"),
        meta=Meta(framework="macnet", benchmark="humaneval", group_id="g"),
    )



# --------------------------------------------------------------------------- the frozen choices


def test_the_plan_matches_the_frozen_spec() -> None:
    """These constants are the analysis plan. A change here is a change to a frozen decision."""
    assert NON_INFERIORITY_MARGIN_POINTS == -5.0, "04 §3.7 / 03 §8.1"
    assert MIN_ACCURACY_RATIO == 0.90, "paper §1.2"
    assert MAX_COST_RATIO == 0.50, "paper §1.2"
    assert RANDOM_ROUTER_DRAWS == 1_000, "04 §3.6"
    assert BASELINE_SYSTEMS == ("B2b (A2)", "B2a (A1)"), "03 §8.1's declared family"
    assert AD_VARIANTS == ("AD-pre", "AD-cascade")


# --------------------------------------------------------------------------- McNemar


def test_mcnemar_counts_only_the_discordant_pairs() -> None:
    a = preds([True, True, True, False, False])
    b = preds([True, False, False, True, False])

    result = exact_mcnemar(a, b)

    assert (result.b, result.c) == (2, 1), "a right/b wrong = 2, a wrong/b right = 1"
    assert result.n_pairs == 5
    assert result.discordant == 3
    assert 0.0 < result.p_value <= 1.0


def test_mcnemar_on_two_identical_systems_is_p_one() -> None:
    a = preds([True, False, True, False])

    result = exact_mcnemar(a, preds([True, False, True, False]))

    assert (result.b, result.c) == (0, 0)
    assert result.p_value == 1.0, "total agreement is evidence of nothing either way"


def test_mcnemar_uses_only_the_runs_both_systems_answered() -> None:
    """An unanswered run is not a wrong answer, so it must leave the pairing rather than join it."""
    a = preds([True, True, True])
    b = preds([True, False, True])[:2]

    result = exact_mcnemar(a, b)

    assert result.n_pairs == 2


def test_mcnemar_is_two_sided() -> None:
    """A one-sided test would report half the p-value; the spec says two-sided."""
    a = preds([True] * 10 + [False] * 0)
    b = preds([False] * 10)

    assert exact_mcnemar(a, b).p_value == pytest.approx(2 * 0.5**10)


# --------------------------------------------------------------------------- paired bootstrap


def test_paired_bootstrap_difference_is_zero_for_identical_systems() -> None:
    rows = preds([True, False, True, True, False, True])

    interval = paired_bootstrap_difference(rows, preds([True, False, True, True, False, True]))

    assert interval.point == 0.0
    assert (interval.low, interval.high) == (0.0, 0.0), "paired resampling cancels exactly"


def test_paired_bootstrap_is_tighter_than_an_unpaired_comparison() -> None:
    """The pairing is the point: it removes the run-to-run variance both systems share."""
    from agentdoctor.eval.metrics import bootstrap_ci

    a = preds([True] * 15 + [False] * 5)
    b = preds([True] * 10 + [False] * 10)

    paired = paired_bootstrap_difference(a, b)
    unpaired_width = (
        bootstrap_ci([1.0] * 15 + [0.0] * 5).high - bootstrap_ci([1.0] * 15 + [0.0] * 5).low
    ) + (bootstrap_ci([1.0] * 10 + [0.0] * 10).high - bootstrap_ci([1.0] * 10 + [0.0] * 10).low)

    assert paired.point == pytest.approx(0.25)
    assert (paired.high - paired.low) < unpaired_width


def test_paired_bootstrap_is_deterministic() -> None:
    a, b = preds([True, False] * 10), preds([False, True] * 10)

    assert paired_bootstrap_difference(a, b) == paired_bootstrap_difference(a, b)


# --------------------------------------------------------------------------- Holm


def test_holm_adjusts_step_down_and_preserves_order() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_is_monotone_and_capped_at_one() -> None:
    adjusted = holm([0.2, 0.5, 0.9])

    assert adjusted == sorted(adjusted), "a step-down adjustment never decreases with rank"
    assert max(adjusted) <= 1.0


def test_holm_of_nothing_is_nothing() -> None:
    assert holm([]) == []


def test_the_comparison_family_is_every_variant_against_every_baseline() -> None:
    variants = {"AD-pre": preds([True, True, False]), "AD-cascade": preds([True, False, False])}
    baselines = {"B2b (A2)": preds([True, True, True]), "B2a (A1)": preds([False, False, False])}

    family = comparison_family(variants, baselines)

    assert len(family) == 4, "2 variants x 2 baselines, declared before any p-value"
    assert {(v, b) for v, b, _, _ in family} == {
        (v, b) for v in variants for b in baselines
    }
    assert all(0.0 <= p <= 1.0 for _, _, _, p in family)


# --------------------------------------------------------------------------- non-inferiority


def test_non_inferiority_reads_the_ci_lower_bound_not_the_p_value() -> None:
    """03 §8.1: "no significant difference is not the same as equal"."""
    router = preds([True] * 40 + [False] * 10)
    strong = preds([True] * 42 + [False] * 8)

    result = non_inferiority(
        router,
        strong,
        system_cost=[0.001] * 50,
        reference_cost=[0.006] * 50,
        name="AD-cascade",
    )

    assert result.difference_points == pytest.approx(-4.0)
    assert result.lower_bound_points <= result.difference_points
    assert result.cost_ratio == pytest.approx(1 / 6)
    assert result.accuracy_ratio == pytest.approx(0.80 / 0.84)


def test_a_big_loss_fails_non_inferiority_even_when_cheap() -> None:
    router = preds([True] * 20 + [False] * 30)
    strong = preds([True] * 45 + [False] * 5)

    result = non_inferiority(
        router, strong, system_cost=[0.0001] * 50, reference_cost=[0.006] * 50
    )

    assert result.lower_bound_points < NON_INFERIORITY_MARGIN_POINTS
    assert result.non_inferior is False
    assert result.meets_success_criterion is False
    assert result.verdict() == "FAIL"


def test_the_success_criterion_needs_cost_as_well_as_accuracy() -> None:
    """Equal accuracy at 90% of the cost is non-inferior but still fails §1.2's criterion."""
    same = [True] * 45 + [False] * 5
    result = non_inferiority(
        preds(same), preds(same), system_cost=[0.0054] * 50, reference_cost=[0.006] * 50
    )

    assert result.non_inferior is True
    assert result.accuracy_ratio == pytest.approx(1.0)
    assert result.cost_ratio == pytest.approx(0.9)
    assert result.meets_success_criterion is False
    assert result.verdict() == "FAIL (non-inferior)"


def test_the_criterion_passes_when_both_halves_are_met() -> None:
    """200 runs, 2 points behind, a third of the cost: the shape the paper is aiming at."""
    router = preds([True] * 176 + [False] * 24)
    strong = preds([True] * 180 + [False] * 20)

    result = non_inferiority(
        router, strong, system_cost=[0.002] * 200, reference_cost=[0.006] * 200
    )

    assert result.difference_points == pytest.approx(-2.0)
    assert result.lower_bound_points == pytest.approx(-4.0), "clears the -5 point margin"
    assert result.meets_success_criterion is True
    assert result.verdict() == "PASS"


def test_a_small_loss_on_a_small_set_cannot_clear_the_margin() -> None:
    """The same 2-point loss on 50 runs fails: 03 §8.1 says we cannot detect gaps this small."""
    result = non_inferiority(
        preds([True] * 44 + [False] * 6),
        preds([True] * 45 + [False] * 5),
        system_cost=[0.002] * 50,
        reference_cost=[0.006] * 50,
    )

    assert result.difference_points == pytest.approx(-2.0)
    assert result.lower_bound_points < NON_INFERIORITY_MARGIN_POINTS
    assert result.meets_success_criterion is False


# --------------------------------------------------------------------------- routers


def test_the_oracle_escalates_exactly_when_the_cheap_arm_is_wrong() -> None:
    cheap = preds([True, False, True, False, False])

    assert oracle_escalation(cheap) == [False, True, False, True, True]


def test_an_escalated_run_pays_for_both_arms() -> None:
    cheap = preds([False, True])
    strong = preds([True, True])

    outcome = route(
        cheap,
        strong,
        [True, False],
        cheap_cost=[0.001, 0.001],
        strong_cost=[0.006, 0.006],
        name="half",
    )

    assert outcome.escalation_rate == pytest.approx(0.5)
    assert outcome.accuracy.point == pytest.approx(1.0), "the escalated run is fixed"
    assert outcome.cost_per_run.point == pytest.approx((0.007 + 0.001) / 2)


def test_the_oracle_is_the_upper_bound_and_costs_less_than_always_strong() -> None:
    cheap = preds([True] * 7 + [False] * 3)
    strong = preds([True] * 9 + [False] * 1)
    costs_cheap, costs_strong = [0.001] * 10, [0.006] * 10

    oracle = route(
        cheap,
        strong,
        oracle_escalation(cheap),
        cheap_cost=costs_cheap,
        strong_cost=costs_strong,
        name="oracle",
    )
    always_strong = route(
        cheap,
        strong,
        [True] * 10,
        cheap_cost=costs_cheap,
        strong_cost=costs_strong,
        name="always-strong",
    )

    assert oracle.accuracy.point >= always_strong.accuracy.point
    assert oracle.cost_per_run.point < always_strong.cost_per_run.point
    assert oracle.escalation_rate == pytest.approx(0.3)


def test_the_random_control_matches_the_rate_and_averages_over_draws() -> None:
    cheap = preds([True] * 5 + [False] * 5)
    strong = preds([True] * 10)

    control = random_router(
        cheap,
        strong,
        rate=0.4,
        cheap_cost=[0.001] * 10,
        strong_cost=[0.006] * 10,
        draws=200,
    )

    assert control.escalation_rate == pytest.approx(0.4)
    assert control.accuracy.n == 200, "the CI is over draws, not runs"
    assert 0.5 <= control.accuracy.point <= 0.9
    assert control.cost_per_run.point == pytest.approx(0.001 + 0.4 * 0.006, abs=1e-9)


def test_a_router_that_only_matches_chance_does_not_beat_it() -> None:
    cheap = preds([True] * 5 + [False] * 5)
    strong = preds([True] * 10)
    control = random_router(
        cheap,
        strong,
        rate=0.4,
        cheap_cost=[0.001] * 10,
        strong_cost=[0.006] * 10,
        draws=200,
    )
    chance_like = route(
        cheap,
        strong,
        [True, False, True, False, False, True, False, False, False, True][:10],
        cheap_cost=[0.001] * 10,
        strong_cost=[0.006] * 10,
        name="guesser",
    )
    oracle = route(
        cheap,
        strong,
        oracle_escalation(cheap),
        cheap_cost=[0.001] * 10,
        strong_cost=[0.006] * 10,
        name="oracle",
    )

    assert beats_random(chance_like, control) is False
    assert beats_random(oracle, control) is True


# --------------------------------------------------------------------------- the curve


def test_the_curve_is_ordered_by_cost_and_marks_the_pareto_front() -> None:
    cheap = curve_point(preds([True] * 6 + [False] * 4), [0.001] * 10, system="A1")
    strong = curve_point(preds([True] * 9 + [False]), [0.006] * 10, system="A2")
    waste = curve_point(preds([True] * 5 + [False] * 5), [0.009] * 10, system="bad")

    ordered = cost_accuracy_curve([strong, waste, cheap])

    assert [p.system for p in ordered] == ["A1", "A2", "bad"]
    assert pareto_front(ordered) == ["A1", "A2"], "`bad` costs more and scores less"
    assert "$0.001000" in cheap.row()


# --------------------------------------------------------------------------- tables


def test_every_table_renders_a_placeholder_when_its_input_is_missing() -> None:
    text = render_tables(TableInputs())

    for name in ("T1", "T2", "T3", "T4", "T5", "T6"):
        assert f"### {name}" in text
        assert f"**{name}: PLACEHOLDER**" in text


def test_t4_prints_the_headline_verdict() -> None:
    result = non_inferiority(
        preds([True] * 176 + [False] * 24),
        preds([True] * 180 + [False] * 20),
        system_cost=[0.002] * 200,
        reference_cost=[0.006] * 200,
        name="AD-cascade",
    )

    lines = table_t4(TableInputs(headline=[result]))

    assert any("AD-cascade" in line and "33.3%" in line for line in lines)
    assert any("PASS" in line for line in lines)


def test_t1_and_t6_fill_from_plain_inputs() -> None:
    inputs = TableInputs(
        datasets={"Who&When": {"#runs": 184, "multi-agent %": 100, "median steps": 9}},
        shift={"scorer R@3 on Who&When": Interval(point=0.5, low=0.4, high=0.6, n=184)},
    )

    text = render_tables(inputs)

    assert "| Who&When | 184 | 100 | 9 |" in text
    assert "50.0 [40.0, 60.0]" in text


# --------------------------------------------------------------------------- the dry run


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    yield connection
    connection.close()


def test_the_dry_run_reports_every_required_input_as_missing_on_an_empty_db(
    tmp_path: Path,
) -> None:
    connection = db.connect(tmp_path / "empty.db")
    connection.close()

    statuses = collect(tmp_path / "empty.db")
    text = describe(statuses)

    assert len(statuses) == len(REQUIRED)
    assert all(status.state == "missing" for status in statuses)
    assert "No label read, no metric computed" in text
    assert "A3/A4 have not run" in text


def test_the_dry_run_separates_partial_from_ready(tmp_path: Path) -> None:
    """A set with some predictions stored is `partial`, which is not `ready` and not `missing`."""
    path = tmp_path / "part.db"
    connection = db.connect(path)
    db.write_runs(connection, [_toy_run()])
    for seed in (0,):
        connection.execute(
            "INSERT INTO predictions (pred_id, run_id, system, seed, step, abstain, config_hash) "
            "VALUES (?,?,?,?,?,?,?)",
            (f"p{seed}", "r1", "A4", seed, 1, 0, "testB:abc"),
        )
    connection.commit()
    connection.close()

    statuses = {(s.system, s.dataset): s for s in collect(path)}

    assert statuses[("A4", "testB")].state == "partial"
    assert statuses[("A4", "testB")].n_stored == 1
    assert statuses[("A4", "testA")].state == "missing"
