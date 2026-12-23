"""The M4 driver: that it applies the frozen policy rather than refitting it, and refuses loudly.

These tests are about the *contract*, not about the numbers. The statistics themselves are tested
in `test_analysis.py` on synthetic data, where they were written before any test label existed.
What can still go wrong here is the wiring: reading a τ that is not the frozen one, reordering the
signal columns, pricing several seeds as one run, or quietly fitting a model.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from agentdoctor.eval import m4
from agentdoctor.router.signals import CASCADE_SIGNALS


def test_the_frozen_policy_is_read_from_the_freeze_and_matches_the_artefact() -> None:
    policy = m4.load_frozen_policy(policy="cascade")
    assert policy.tau == pytest.approx(0.80)
    assert policy.cascade is True
    assert policy.signals == CASCADE_SIGNALS
    assert sorted(policy.coefficients) == sorted(CASCADE_SIGNALS)
    assert policy.fit_seed == 42


def test_probability_is_the_logistic_of_the_frozen_coefficients() -> None:
    """`p̂` must be reproducible by hand, because that is the claim the paper makes."""
    policy = m4.load_frozen_policy(policy="cascade")
    row = np.arange(len(policy.signals), dtype=np.float64).reshape(1, -1)
    weights = np.array([policy.coefficients[name] for name in policy.signals])
    expected = 1.0 / (1.0 + np.exp(-(row[0] @ weights + policy.intercept)))
    assert policy.probability(row)[0] == pytest.approx(expected)


def test_the_rule_is_strictly_below_tau() -> None:
    policy = m4.load_frozen_policy(policy="cascade")
    # A row whose p̂ sits exactly at τ must NOT escalate: the rule is `p̂ < τ`, not `<=`.
    at_tau = np.zeros((1, len(policy.signals)))
    assert policy.escalate(at_tau) == [bool(policy.probability(at_tau)[0] < policy.tau)]


def test_a_zero_tau_policy_escalates_nothing_and_needs_no_coefficients() -> None:
    """04 §3.5's superseded rule selected τ = 0.00, which is always-cheap by construction."""
    policy = m4.load_frozen_policy(policy="pre")
    assert policy.tau == 0.0
    assert policy.coefficients == {}
    assert policy.escalate(np.zeros((7, 0))) == [False] * 7


def test_a_nonzero_tau_without_coefficients_is_refused_not_refitted(tmp_path, monkeypatch) -> None:
    """The one failure mode that must never degrade into a refit."""
    artefact = json.loads(m4.THRESHOLDS_PATH.read_text(encoding="utf-8"))
    artefact["policies"]["pre"]["tau"] = 0.5  # non-zero, and `pre` carries no coefficients
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(artefact), encoding="utf-8")
    monkeypatch.setattr(m4, "THRESHOLDS_PATH", path)

    with pytest.raises(m4.AnalysisRefused, match="cannot be applied without refitting"):
        m4.load_frozen_policy(policy="pre")


def test_disagreement_between_the_two_frozen_files_is_refused(tmp_path, monkeypatch) -> None:
    artefact = json.loads(m4.THRESHOLDS_PATH.read_text(encoding="utf-8"))
    artefact["tau"] = 0.42
    artefact["policies"]["cascade"]["tau"] = 0.42
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(artefact), encoding="utf-8")
    monkeypatch.setattr(m4, "THRESHOLDS_PATH", path)

    with pytest.raises(m4.AnalysisRefused, match="but the artefact says"):
        m4.load_frozen_policy(policy="cascade")


def test_the_signal_matrix_is_ordered_by_the_frozen_signal_list() -> None:
    """A reordered design matrix would silently apply each coefficient to the wrong signal."""
    import pandas as pd

    from agentdoctor.router.signals import SignalTable

    policy = m4.load_frozen_policy(policy="cascade")
    reversed_columns = list(reversed(policy.signals))
    frame = pd.DataFrame([dict(zip(reversed_columns, range(len(reversed_columns)), strict=True))])
    matrix = SignalTable(frame=frame).matrix(policy.signals)
    assert list(matrix[0]) == [float(frame.iloc[0][name]) for name in policy.signals]


def test_cost_is_priced_per_seed_not_across_seeds() -> None:
    """DEC-078's bug one level down: three seeds of cheap calls are not one run's cost."""
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE llm_calls (arm TEXT, seed INT, run_id TEXT, list_price_usd REAL, "
        "status TEXT, purpose TEXT)"
    )
    rows = [
        ("A3", seed, f"r{i}", 0.001, "ok", "test_arms")
        for seed in (0, 1, 2)
        for i in range(10)
    ] + [("A4", 0, f"r{i}", 0.005, "ok", "test_arms") for i in range(10)]
    conn.executemany("INSERT INTO llm_calls VALUES (?,?,?,?,?,?)", rows)

    run_ids = tuple(f"r{i}" for i in range(10))
    costs = m4.arm_cost_per_run(conn, run_ids, arms=("A3", "A4"), seed=0)
    assert costs["A3"] == pytest.approx(0.001), "one seed's cheap call, not all three"
    assert costs["A4"] == pytest.approx(0.005)

    # The strong arm stored only seed 0; asking for seed 2 must still price it, because DEC-033
    # gives three seeds to the cheap arm only.
    at_seed_2 = m4.arm_cost_per_run(conn, run_ids, arms=("A3", "A4"), seed=2)
    assert at_seed_2["A4"] == pytest.approx(0.005)
    assert at_seed_2["A3"] == pytest.approx(0.001)


def test_an_unpriced_arm_is_refused() -> None:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE llm_calls (arm TEXT, seed INT, run_id TEXT, list_price_usd REAL, "
        "status TEXT, purpose TEXT)"
    )
    conn.execute("INSERT INTO llm_calls VALUES ('A3',0,'r0',0.001,'ok','test_arms')")
    with pytest.raises(m4.AnalysisRefused, match="cannot be priced"):
        m4.arm_cost_per_run(conn, ("r0",), arms=("A3", "A4"), seed=0)
