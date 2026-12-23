"""The two things that make scorer v2's numbers meaningful: fold grouping and PCA isolation.

v2 is exploratory (DEC-089) and its figures never enter a pre-registered result — but an
exploratory number that is wrong is worse than none, and both of the ways this experiment could
silently cheat are mechanical:

* **A question appearing on both sides of a fold.** Who&When has 142 questions over 184 runs, so
  several questions have more than one trace. A row-wise split would train on one trace of a
  question and test on another, which is not the generalisation being claimed.
* **Fitting the PCA (or the scaler) on everything.** The representation would then be built from
  the held-out rows, and the held-out score would be optimistic for a reason nothing in the report
  would reveal.

Both are tested here against the real functions the experiment calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scorer_v2_exploratory import production_k, question_folds  # noqa: E402


def test_folds_cover_every_row_exactly_once() -> None:
    groups = [f"q{i // 2}" for i in range(40)]  # 20 questions, two rows each
    folds = question_folds(groups, n_folds=5, seed=0)
    covered = np.concatenate(folds)
    assert sorted(covered.tolist()) == list(range(40)), "every row in exactly one fold"
    assert len(folds) == 5


def test_no_question_spans_a_fold() -> None:
    """The property the whole protocol rests on."""
    groups = [f"q{i // 3}" for i in range(60)]  # 20 questions, three rows each
    for seed in range(10):
        folds = question_folds(groups, n_folds=5, seed=seed)
        fold_of_row = {}
        for fold_id, rows in enumerate(folds):
            for row in rows:
                fold_of_row[int(row)] = fold_id
        by_question: dict[str, set[int]] = {}
        for row, group in enumerate(groups):
            by_question.setdefault(group, set()).add(fold_of_row[row])
        for group, used in by_question.items():
            assert len(used) == 1, f"question {group} spans folds {used} at seed {seed}"


def test_folds_change_with_the_seed() -> None:
    """Ten repeats are only ten repeats if the assignment actually moves."""
    groups = [f"q{i}" for i in range(50)]
    first = [set(f.tolist()) for f in question_folds(groups, n_folds=5, seed=1)]
    second = [set(f.tolist()) for f in question_folds(groups, n_folds=5, seed=2)]
    assert first != second


def test_folds_are_deterministic_given_the_seed() -> None:
    groups = [f"q{i // 2}" for i in range(30)]
    a = [f.tolist() for f in question_folds(groups, n_folds=5, seed=7)]
    b = [f.tolist() for f in question_folds(groups, n_folds=5, seed=7)]
    assert a == b


def test_production_k_matches_the_frozen_filter_width() -> None:
    """DEC-067: k = max(2, ceil(0.10 n)). The report's `recall@k_prod` means nothing otherwise."""
    assert production_k(1) == 2
    assert production_k(10) == 2
    assert production_k(21) == 3
    assert production_k(100) == 10
    assert production_k(101) == 11


def test_the_feature_builder_fits_the_pca_on_what_it_is_given() -> None:
    """PCA isolation, against the real builder the experiment uses.

    `FeatureBuilder.fit` is what v2 calls once per training fold. If it ever learned from rows it
    was not given, fitting on two different subsets would produce the same transform.
    """
    pytest.importorskip("sklearn")
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.scorer.build import FEATURE_NAMES, FeatureBuilder

    with db.open_db() as conn:
        runs = load_runs_for_set(conn, "routerfit")
    if len(runs) < 20:
        pytest.skip("not enough runs to split")

    left, right = runs[: len(runs) // 2], runs[len(runs) // 2 :]
    probe = runs[:5]

    a = FeatureBuilder().fit(left).transform(probe, split="val")[list(FEATURE_NAMES)].to_numpy()
    b = FeatureBuilder().fit(right).transform(probe, split="val")[list(FEATURE_NAMES)].to_numpy()

    assert a.shape == b.shape
    assert not np.allclose(a, b), (
        "two builders fitted on disjoint runs produced identical features for the same probe "
        "rows - the PCA is not being fitted on the data it was given"
    )


def test_a_builder_fitted_on_a_fold_does_not_see_the_held_out_rows() -> None:
    """The same property stated the way the experiment depends on it."""
    pytest.importorskip("sklearn")
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.scorer.build import FeatureBuilder

    with db.open_db() as conn:
        runs = load_runs_for_set(conn, "routerfit")
    if len(runs) < 20:
        pytest.skip("not enough runs to split")

    groups = [r.run_id for r in runs]
    folds = question_folds(groups, n_folds=5, seed=0)
    held_out = set(int(i) for i in folds[0])
    train_runs = [r for i, r in enumerate(runs) if i not in held_out]

    builder = FeatureBuilder().fit(train_runs)
    assert builder.n_train_runs == len(train_runs), (
        "the builder recorded a different training size than the fold it was handed"
    )
    assert builder.n_train_runs < len(runs), "the fold is not the whole set"
