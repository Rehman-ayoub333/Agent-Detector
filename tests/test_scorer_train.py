"""E2-E4 tests: the grid, ranking metrics, the DEC-060 guard, and the 04 §2.6 gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agentdoctor.scorer.build import FEATURE_NAMES, trainable
from agentdoctor.scorer.evaluate import (
    RunRanking,
    SplitLeakageError,
    check_good_enough,
    evaluate_ranking,
    guard_against_test_sets,
    rank_runs,
    recall_at_every_k,
)
from agentdoctor.scorer.train import (
    GRID_LEARNING_RATE,
    GRID_MIN_CHILD_SAMPLES,
    GRID_NUM_LEAVES,
    MAX_ESTIMATORS,
    NDCG_AT,
    SEED,
    grid,
    save_scorer,
    train_logreg,
    train_ranker,
)


def toy_frame(
    n_runs: int = 40, n_steps: int = 6, split: str = "train", seed: int = 0
) -> pd.DataFrame:
    """A frame where `rel_pos` carries the signal, so a model can actually learn something."""
    rng = np.random.default_rng(seed)
    rows = []
    for run in range(n_runs):
        label_step = int(rng.integers(1, n_steps + 1))
        for idx in range(1, n_steps + 1):
            row = {
                "run_id": f"{split}_{run:04d}",
                "idx": idx,
                "split": split,
                "benchmark": "toy",
                "framework": "toy",
                "step_agent": f"agent{idx % 2}",
                "y": int(idx == label_step),
                "label_step": label_step,
                "label_agent": f"agent{label_step % 2}",
                "step_valid": 1,
                "is_multi_agent": 1,
                "n_steps_run": n_steps,
            }
            for name in FEATURE_NAMES:
                row[name] = float(rng.normal())
            # the learnable signal: the labelled step's rel_pos is distinctive
            row["rel_pos"] = idx / n_steps
            row["n_hedging"] = 5.0 if idx == label_step else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- E2 grid


def test_grid_is_eight_points_within_the_allowed_twelve() -> None:
    points = grid()

    assert len(points) == 8, "2 x 2 x 2, inside the 12-setting limit"
    assert len({point.label() for point in points}) == 8
    assert {p.num_leaves for p in points} == set(GRID_NUM_LEAVES)
    assert {p.learning_rate for p in points} == set(GRID_LEARNING_RATE)
    assert {p.min_child_samples for p in points} == set(GRID_MIN_CHILD_SAMPLES)


def test_grid_constants_match_the_specification() -> None:
    assert GRID_NUM_LEAVES == (15, 31)
    assert GRID_LEARNING_RATE == (0.05, 0.1)
    assert GRID_MIN_CHILD_SAMPLES == (10, 30)
    assert MAX_ESTIMATORS == 500
    assert NDCG_AT == 3
    assert SEED == 42


def test_logreg_trains_and_scores(tmp_path: Path) -> None:
    from sklearn.preprocessing import StandardScaler

    train = toy_frame(split="train")
    scaler = StandardScaler().fit(train[list(FEATURE_NAMES)].to_numpy())

    scorer = train_logreg(train, scaler)

    assert scorer.kind == "logreg"
    assert scorer.n_train_runs == 40
    assert scorer.n_train_rows == 240
    assert scorer.train_seconds > 0

    scores = scorer.predict(train, scaler=scaler)
    assert scores.shape == (240,)
    assert np.all((scores >= 0) & (scores <= 1)), "predict_proba output"

    assert len(scorer.importances(top=5)) == 5
    path = save_scorer(scorer, directory=tmp_path)
    assert path.is_file()
    assert (tmp_path / f"{path.stem}.json").is_file()


def test_logreg_needs_the_scaler_to_predict() -> None:
    from sklearn.preprocessing import StandardScaler

    train = toy_frame()
    scaler = StandardScaler().fit(train[list(FEATURE_NAMES)].to_numpy())
    scorer = train_logreg(train, scaler)

    with pytest.raises(ValueError, match="scaler"):
        scorer.predict(train)


def test_ranker_trains_with_early_stopping_on_val_ndcg(tmp_path: Path) -> None:
    train = toy_frame(n_runs=60, split="train", seed=1)
    val = toy_frame(n_runs=30, split="val", seed=2)

    scorer = train_ranker(train, val, grid()[0])

    assert scorer.kind == "lgbm"
    assert scorer.val_ndcg is not None and 0.0 <= scorer.val_ndcg <= 1.0
    assert scorer.best_iteration is not None
    assert scorer.best_iteration <= MAX_ESTIMATORS
    assert scorer.params["objective"] == "lambdarank"

    scores = scorer.predict(val)
    assert scores.shape == (len(val),)

    path = save_scorer(scorer, directory=tmp_path)
    assert path.suffix == ".txt", "LightGBM saves a text booster"


def test_ranker_group_sizes_cover_every_row() -> None:
    from agentdoctor.scorer.train import _group_sizes

    frame = toy_frame(n_runs=5, n_steps=4)
    groups = _group_sizes(frame)

    assert groups.tolist() == [4, 4, 4, 4, 4]
    assert groups.sum() == len(frame)


def test_training_excludes_unscoreable_runs_and_counts_them() -> None:
    """DEC-053."""
    from sklearn.preprocessing import StandardScaler

    train = toy_frame(n_runs=10)
    train.loc[train["run_id"] == "train_0000", "step_valid"] = 0
    scaler = StandardScaler().fit(train[list(FEATURE_NAMES)].to_numpy())

    scorer = train_logreg(train, scaler)

    assert scorer.n_train_runs == 9, "the unscoreable run is not trained on"
    assert scorer.n_excluded_unscoreable == 6, "its 6 step rows are counted"


def test_trainable_drops_runs_without_a_positive() -> None:
    frame = toy_frame(n_runs=4)
    frame.loc[frame["run_id"] == "train_0001", "y"] = 0

    kept = trainable(frame)
    assert "train_0001" not in set(kept["run_id"])
    assert len(set(kept["run_id"])) == 3


# --------------------------------------------------------------------------- E3 metrics


def ranking(label_rank: int, n_steps: int = 10, run_id: str = "r") -> RunRanking:
    """A ranking where the labelled step sits at position `label_rank`."""
    steps = list(range(1, n_steps + 1))
    label_step = steps.pop(label_rank - 1)
    return RunRanking(
        run_id=run_id,
        n_steps=n_steps,
        label_step=label_step,
        ranked_steps=[label_step, *steps][:0] + _place(label_step, steps, label_rank),
    )


def _place(label_step: int, others: list[int], rank: int) -> list[int]:
    ordered = list(others)
    ordered.insert(rank - 1, label_step)
    return ordered


def test_recall_at_k_is_a_hit_rate_for_one_positive() -> None:
    rankings = [ranking(1), ranking(3), ranking(5), ranking(9)]
    metrics = evaluate_ranking(rankings, resamples=200)

    assert metrics.recall[1].point == pytest.approx(1 / 4)
    assert metrics.recall[3].point == pytest.approx(2 / 4)
    assert metrics.recall[5].point == pytest.approx(3 / 4)


def test_mrr_is_the_mean_reciprocal_rank() -> None:
    metrics = evaluate_ranking([ranking(1), ranking(2), ranking(4)], resamples=200)
    assert metrics.mrr.point == pytest.approx((1 + 0.5 + 0.25) / 3)


def test_rank_of_label_and_hits() -> None:
    first = ranking(1)
    assert first.rank_of_label == 1
    assert first.hit_at(1) and first.hit_at(3)

    fifth = ranking(5)
    assert fifth.rank_of_label == 5
    assert not fifth.hit_at(3)
    assert fifth.hit_at(5)
    assert fifth.reciprocal_rank() == pytest.approx(0.2)


def test_a_label_missing_from_the_ranking_scores_zero() -> None:
    orphan = RunRanking(run_id="r", n_steps=5, label_step=99, ranked_steps=[1, 2, 3, 4, 5])
    assert orphan.rank_of_label is None
    assert not orphan.hit_at(5)
    assert orphan.reciprocal_rank() == 0.0


def test_recall_at_fraction_uses_each_run_own_length() -> None:
    short = ranking(2, n_steps=5)  # ceil(0.2*5) = 1 -> miss at rank 2
    long_run = ranking(2, n_steps=20)  # ceil(0.2*20) = 4 -> hit at rank 2

    assert short.k_for_fraction(0.2) == 1
    assert long_run.k_for_fraction(0.2) == 4

    metrics = evaluate_ranking([short, long_run], fraction=0.2, resamples=200)
    assert metrics.recall_at_fraction.point == pytest.approx(0.5)


def test_k_for_fraction_is_at_least_one() -> None:
    assert ranking(1, n_steps=2).k_for_fraction(0.2) == 1
    assert ranking(1, n_steps=1).k_for_fraction(0.2) == 1


def test_agent_recall_at_1_uses_multi_agent_runs_only() -> None:
    hit = RunRanking(
        run_id="a", n_steps=3, label_step=2, ranked_steps=[2, 1, 3],
        label_agent="Solver", ranked_agents=["Solver", "Planner", "Checker"],
    )
    miss = RunRanking(
        run_id="b", n_steps=3, label_step=2, ranked_steps=[1, 2, 3],
        label_agent="Solver", ranked_agents=["Planner", "Solver", "Checker"],
    )
    single = RunRanking(
        run_id="c", n_steps=3, label_step=1, ranked_steps=[1, 2, 3],
        label_agent=None, ranked_agents=["", "", ""],
    )

    metrics = evaluate_ranking([hit, miss, single], resamples=200)

    assert metrics.n_runs == 3
    assert metrics.n_multi_agent == 2
    assert metrics.agent_recall_at_1.point == pytest.approx(0.5)


def test_agent_matching_is_case_insensitive() -> None:
    run = RunRanking(
        run_id="a", n_steps=2, label_step=1, ranked_steps=[1, 2],
        label_agent="websurfer", ranked_agents=["WebSurfer", "Orchestrator"],
    )
    assert run.agent_hit_at_1()


def test_empty_rankings_are_safe() -> None:
    metrics = evaluate_ranking([], resamples=100)
    assert metrics.n_runs == 0
    assert metrics.recall == {}
    assert recall_at_every_k([]) == {}


# --------------------------------------------------------------------------- ranking from scores


def test_rank_runs_orders_by_score_descending() -> None:
    frame = toy_frame(n_runs=1, n_steps=4)
    # highest score on step 3
    scores = np.array([0.1, 0.2, 0.9, 0.3])

    rankings = rank_runs(frame, scores)

    assert len(rankings) == 1
    assert rankings[0].ranked_steps == [3, 4, 2, 1]


def test_rank_runs_breaks_ties_towards_the_earlier_step() -> None:
    """"The earliest decisive step" is the benchmarks' convention."""
    frame = toy_frame(n_runs=1, n_steps=4)
    rankings = rank_runs(frame, np.array([0.5, 0.5, 0.5, 0.5]))

    assert rankings[0].ranked_steps == [1, 2, 3, 4]


def test_rank_runs_skips_unscoreable_labels() -> None:
    frame = toy_frame(n_runs=2, n_steps=4)
    frame.loc[frame["run_id"] == "train_0000", "label_step"] = -1

    rankings = rank_runs(frame, np.zeros(len(frame)))
    assert [r.run_id for r in rankings] == ["train_0001"]


def test_rank_runs_carries_agents_through() -> None:
    frame = toy_frame(n_runs=1, n_steps=4)
    rankings = rank_runs(frame, np.array([0.1, 0.9, 0.2, 0.3]))

    assert rankings[0].ranked_agents[0] == frame.loc[1, "step_agent"]


# --------------------------------------------------------------------------- DEC-060 guard


@pytest.mark.parametrize("split", ["test", "testA", "testB"])
def test_scoring_a_test_split_is_refused(split: str) -> None:
    """DEC-060: no test-set scorer numbers until after the router freeze."""
    with pytest.raises(SplitLeakageError, match="DEC-060"):
        guard_against_test_sets(toy_frame(split=split))


def test_val_and_train_are_allowed() -> None:
    guard_against_test_sets(toy_frame(split="val"))
    guard_against_test_sets(toy_frame(split="train"))


def test_the_guard_can_be_opened_explicitly_after_the_freeze() -> None:
    guard_against_test_sets(toy_frame(split="testA"), allow=True)


def test_the_guard_catches_a_mixed_frame() -> None:
    mixed = pd.concat([toy_frame(n_runs=2, split="val"), toy_frame(n_runs=2, split="testB")])
    with pytest.raises(SplitLeakageError, match="testB"):
        guard_against_test_sets(mixed)


# --------------------------------------------------------------------------- E4 the gate


def rankings_with_recall(at_rank: int, n_runs: int, n_steps: int = 10) -> list[RunRanking]:
    return [ranking(at_rank, n_steps=n_steps, run_id=f"r{i}") for i in range(n_runs)]


def test_gate_passes_when_both_conditions_hold() -> None:
    # every run's label is at rank 1, so recall@3 = 100% and recall@1 already clears 90%
    check = check_good_enough(rankings_with_recall(1, 50), b0_recall_at_3=0.30)

    assert check.recall_at_3 == pytest.approx(1.0)
    assert check.margin_passed is True
    assert check.chosen_k == 1
    assert check.coverage_passed is True
    assert check.passed is True
    assert "PASS" in check.summary()


def test_gate_fails_when_the_margin_is_too_small() -> None:
    """recall@3 only 5 points above B0 is not the required 10."""
    runs = rankings_with_recall(1, 35) + rankings_with_recall(9, 65)
    check = check_good_enough(runs, b0_recall_at_3=0.30)

    assert check.recall_at_3 == pytest.approx(0.35)
    assert check.recall_margin == pytest.approx(5.0)
    assert check.margin_passed is False
    assert check.passed is False
    assert "FAIL" in check.summary()


def test_gate_margin_boundary_is_inclusive() -> None:
    runs = rankings_with_recall(1, 40) + rankings_with_recall(9, 60)
    exactly_ten = check_good_enough(runs, b0_recall_at_3=0.30)
    assert exactly_ten.recall_at_3 == pytest.approx(0.40)
    assert exactly_ten.margin_passed is True, "+10 points exactly must pass"


def test_gate_fails_when_no_small_k_reaches_the_coverage() -> None:
    """Labels spread to rank 9 of a 10-step run: k would have to exceed 40% of the length."""
    runs = rankings_with_recall(9, 100, n_steps=10)
    check = check_good_enough(runs, b0_recall_at_3=0.05)

    assert check.median_run_length == pytest.approx(10.0)
    assert check.k_budget == pytest.approx(4.0)
    assert check.chosen_k == 9
    assert check.coverage_passed is False
    assert check.passed is False


def test_gate_reports_the_chosen_k_and_budget() -> None:
    runs = rankings_with_recall(1, 95, n_steps=20) + rankings_with_recall(3, 5, n_steps=20)
    check = check_good_enough(runs, b0_recall_at_3=0.20)

    assert check.chosen_k == 1, "recall@1 is already 95%"
    assert check.k_budget == pytest.approx(8.0), "40% of a 20-step median"
    assert check.coverage_passed is True
    assert str(check.chosen_k) in check.summary()


def test_gate_on_empty_input_fails_closed() -> None:
    check = check_good_enough([], b0_recall_at_3=0.3)
    assert check.passed is False
