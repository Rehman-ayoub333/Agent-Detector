"""The frozen calibration procedure (`agentdoctor router fit`) on synthetic data.

The procedure's job is to produce the one number the whole escalation claim rests on, so the tests
here are mostly about what it **refuses** to do. A τ fitted on a test set, on a half-finished arm,
or on an arm that abstained its way past DEC-034's ceiling is not a provisional τ that can be
corrected later — it is a confident τ that gets published and then defended.

What is pinned:

* it refuses any set that is not the calibration set, and any `run_id` that is also in a test split
  (DEC-060 withholds test labels until after the freeze, and the fit reads a label on every run);
* it refuses incomplete inputs — either arm short of 100/100 — naming which arm and by how much;
* it refuses an abstention rate above DEC-034's 5% ceiling, because an abstention is a stored
  prediction and an arm can be 100/100 and still unusable;
* it is deterministic given the seed, byte for byte in the proposal file;
* the artefact it writes satisfies `policy_freeze.load_thresholds`, which is the contract
  `policy freeze` consumes — a proposal the freeze would reject is worse than no proposal;
* costs come from the ledger grouped by **arm** (DEC-078): A2 and A4 share a model, and a fit that
  priced by model would quietly charge A2's calls to A4.

No API call, no real scorer: `compute_scorer_signals` is stubbed, because what is under test is the
procedure, not the booster the scorer freeze already pins.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from agentdoctor.policy_freeze import (
    CALIBRATION_N,
    CALIBRATION_SEED,
    CALIBRATION_SET,
    load_thresholds,
)
from agentdoctor.router import run_fit
from agentdoctor.router.run_fit import (
    CHEAP_ARM,
    STRONG_ARM,
    CalibrationRefused,
    fit_calibration,
    main_router_fit,
    render_report,
    select_policy,
    thresholds_payload,
)
from agentdoctor.router.signals import ScorerSignals
from agentdoctor.router.sweep import CurvePoint, MasterPoint, OperatingPoint

from agentdoctor.data import db  # isort: skip
from helpers import seed_runs, toy_frame  # isort: skip

PROMPT_HASH = "71f39b0e3c38"
N_STEPS = 6


# --------------------------------------------------------------------------- the synthetic world


def _run_ids(n: int = CALIBRATION_N) -> list[str]:
    return [f"{CALIBRATION_SET}_{i:04d}" for i in range(n)]


@pytest.fixture
def splits(tmp_path: Path) -> Path:
    """A splits directory where calibration and the two test sets are disjoint, as built."""
    directory = tmp_path / "splits"
    directory.mkdir()
    (directory / f"{CALIBRATION_SET}.txt").write_text("\n".join(_run_ids()), encoding="utf-8")
    (directory / "testA.txt").write_text("\n".join(f"testA_{i:04d}" for i in range(5)), "utf-8")
    (directory / "testB.txt").write_text("\n".join(f"testB_{i:04d}" for i in range(5)), "utf-8")
    return directory


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    seed_runs(connection, toy_frame(n_runs=CALIBRATION_N, n_steps=N_STEPS, split=CALIBRATION_SET))
    # `seed_runs` writes `runs` only, and DEC-053 refuses a label pointing past the last step, so
    # the steps have to exist before the label does.
    connection.executemany(
        "INSERT INTO steps (run_id, idx, agent, kind, content) VALUES (?, ?, ?, 'message', 's')",
        [
            (run_id, idx, f"agent{idx % 2}")
            for run_id in _run_ids()
            for idx in range(1, N_STEPS + 1)
        ],
    )
    connection.executemany(
        "INSERT INTO labels (run_id, agent, step, mode, family, step_valid) "
        "VALUES (?, ?, ?, ?, ?, 1)",
        [(run_id, "agent0", 3, "text", "reasoning") for run_id in _run_ids()],
    )
    connection.commit()
    yield connection
    connection.close()


def _store_answers(
    conn: sqlite3.Connection,
    arm: str,
    *,
    n: int = CALIBRATION_N,
    correct_every: int = 2,
    abstain: int = 0,
) -> None:
    """Store one prediction per run: right on every `correct_every`-th run, else wrong.

    A deterministic pattern rather than random answers, so a test that asserts an accuracy is
    asserting arithmetic and not a seed.
    """
    rows = []
    for index, run_id in enumerate(_run_ids(n)):
        abstained = index < abstain
        step = 3 if (index % correct_every == 0 and not abstained) else 5
        rows.append(
            (
                f"{arm}:{run_id}",
                run_id,
                arm,
                CALIBRATION_SEED,
                "agent0",
                None if abstained else step,
                0.7,
                1 if abstained else 0,
                f"{CALIBRATION_SET}:{PROMPT_HASH}",
            )
        )
    conn.executemany(
        "INSERT OR REPLACE INTO predictions (pred_id, run_id, system, seed, agent, step, "
        "confidence, abstain, config_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()


def _store_calls(
    conn: sqlite3.Connection, arm: str, price: float, *, n: int = CALIBRATION_N
) -> None:
    conn.executemany(
        "INSERT INTO llm_calls (call_id, cache_key, provider, model, purpose, run_id, status, "
        "input_tokens, output_tokens, list_price_usd, billed_usd, arm) "
        "VALUES (?, ?, 'p', 'm', 'routerfit_arms', ?, 'ok', 10, 10, ?, ?, ?)",
        [
            (f"{arm}:{run_id}", f"{arm}:{run_id}", run_id, price, price, arm)
            for run_id in _run_ids(n)
        ],
    )
    conn.commit()


@pytest.fixture
def complete(conn: sqlite3.Connection, monkeypatch) -> sqlite3.Connection:
    """Both arms complete and priced: the state in which a fit is legal.

    A3 is right on every second run and A4 on every run, so the strong arm is strictly better and
    there is something for the policy to learn — which is the real situation, not a convenience.
    """
    _store_answers(conn, CHEAP_ARM, correct_every=2)
    _store_answers(conn, STRONG_ARM, correct_every=1)
    _store_calls(conn, CHEAP_ARM, 0.0008)
    _store_calls(conn, STRONG_ARM, 0.0060)

    def _signals(runs, **_kwargs) -> dict[str, ScorerSignals]:
        """Scorer signals that carry real information: confident when A3 is right.

        **Graded, not two-valued.** Two confidence levels would give the sweep only two escalation
        rates — 0% and 50% — and a 50% rate can never fit inside 08 §'s ceiling of half the strong
        arm's cost, because the policy still pays the cheap call. The real curve has ~100 distinct
        rates (`reports/escalation_calibration.md`), so the toy has a spread too: within each of
        the two groups confidence falls with the run index, which makes p̂ a continuum and lets the
        sweep reach the intermediate rates both selection rules are defined over.
        """
        out = {}
        for index, run_id in enumerate(_run_ids()):
            confident = index % 2 == 0
            rank = index // 2  # 0 .. 49 within each group
            drift = rank / 200  # up to 0.245, so the groups stay ordered and never cross
            out[run_id] = ScorerSignals(
                run_id=run_id,
                top1_step=3 if confident else 5,
                top1_prob=(0.80 - drift) if confident else (0.30 - drift),
                margin=(0.60 - drift) if confident else (0.05 + drift / 10),
                entropy=(0.40 + drift) if confident else (1.50 + drift),
                n_steps=N_STEPS,
                n_agents=2,
            )
        return out

    monkeypatch.setattr(run_fit, "compute_scorer_signals", _signals)
    return conn


def _fit(tmp_path: Path, splits: Path, **kwargs):
    return fit_calibration(
        db_path=tmp_path / "t.db", splits_dir=splits, prompt_hash=PROMPT_HASH, **kwargs
    )


# --------------------------------------------------------------------------- the refusals


def test_a_test_set_is_refused_by_name(tmp_path: Path, splits: Path, complete) -> None:
    """`--set testA` is one typo away from legal and would read 184 test labels."""
    for name in ("testA", "testB", "val", "train"):
        with pytest.raises(CalibrationRefused, match="DEC-060|calibration set"):
            _fit(tmp_path, splits, set_name=name)


def test_a_test_run_id_inside_the_calibration_split_is_refused(
    tmp_path: Path, splits: Path, complete
) -> None:
    """The case where every command still says `routerfit` and the protocol has broken anyway."""
    leaked = "testB_0002"
    path = splits / f"{CALIBRATION_SET}.txt"
    path.write_text(path.read_text(encoding="utf-8") + f"\n{leaked}\n", encoding="utf-8")

    with pytest.raises(CalibrationRefused) as error:
        _fit(tmp_path, splits)
    assert leaked in str(error.value)
    assert "testB" in str(error.value)


def test_an_empty_calibration_split_is_refused(tmp_path: Path, splits: Path, complete) -> None:
    (splits / f"{CALIBRATION_SET}.txt").write_text("", encoding="utf-8")
    with pytest.raises(CalibrationRefused, match="empty"):
        _fit(tmp_path, splits)


@pytest.mark.parametrize("arm", [CHEAP_ARM, STRONG_ARM])
def test_an_incomplete_arm_is_refused_and_named(
    tmp_path: Path, splits: Path, complete, arm: str
) -> None:
    """47/100 does not give a provisional τ; it gives a confident τ for a set nobody will use."""
    complete.execute(
        "DELETE FROM predictions WHERE system = ? AND run_id IN (?, ?, ?)",
        (arm, *_run_ids(3)),
    )
    complete.commit()

    with pytest.raises(CalibrationRefused) as error:
        _fit(tmp_path, splits)
    assert f"{arm} 97/{CALIBRATION_N}" in str(error.value)
    assert "incomplete" in str(error.value)


def test_an_abstention_rate_over_the_ceiling_is_refused(
    tmp_path: Path, splits: Path, complete
) -> None:
    """DEC-034's 5% ceiling, on the arm the policy routes *from*. 6 in 100 is over it."""
    _store_answers(complete, CHEAP_ARM, correct_every=2, abstain=6)
    with pytest.raises(CalibrationRefused) as error:
        _fit(tmp_path, splits)
    assert "6.0%" in str(error.value)
    assert "DEC-034" in str(error.value)


def test_the_ceiling_itself_is_allowed(tmp_path: Path, splits: Path, complete) -> None:
    """Exactly 5% is inside the ceiling, not over it: the rule is `>`, not `>=`."""
    _store_answers(complete, CHEAP_ARM, correct_every=2, abstain=5)
    result = _fit(tmp_path, splits)
    assert result.n_cheap_abstain == 5


def test_a_missing_arm_cost_is_refused(tmp_path: Path, splits: Path, complete) -> None:
    """Without the strong arm's ledger rows there is no cost model, so there is no curve."""
    complete.execute("DELETE FROM llm_calls WHERE arm = ?", (STRONG_ARM,))
    complete.commit()
    with pytest.raises(RuntimeError, match=f"no {STRONG_ARM} routerfit cost"):
        _fit(tmp_path, splits)


def test_the_cost_model_is_grouped_by_arm_not_by_model(
    tmp_path: Path, splits: Path, complete
) -> None:
    """DEC-078: A2 shares `claude-sonnet-5-5` with A4 over the same runs.

    If the fit priced by model, A2's 100 calls would land in A4's mean and the strong arm would be
    reported at nearly twice its cost — into a table the paper quotes.
    """
    _store_calls(complete, "A2", 0.0060)
    result = _fit(tmp_path, splits)
    assert result.cost is not None
    assert result.cost.strong_usd == pytest.approx(0.0060)
    assert result.cost.cheap_usd == pytest.approx(0.0008)


# --------------------------------------------------------------------------- the procedure


def test_the_fit_uses_both_policies_and_out_of_fold_probabilities(
    tmp_path: Path, splits: Path, complete
) -> None:
    result = _fit(tmp_path, splits)

    assert result.n_runs == CALIBRATION_N
    assert set(result.policies) == {"pre", "cascade"}
    for name, fit in result.policies.items():
        assert fit.fitted, f"{name} was not fitted: {fit.skipped}"
        assert fit.model is not None and fit.model.n_folds == 5
        assert len(fit.curve.points) == 101
        # The cascade sees the cheap answer; the pre-call policy must not.
        assert ("cheap_confidence" in fit.model.signals) == (name == "cascade")


def test_the_cascade_always_pays_the_cheap_call(tmp_path: Path, splits: Path, complete) -> None:
    """The two cost models of 04 §3.4 differ by exactly the cheap call on escalated runs."""
    result = _fit(tmp_path, splits)
    cost = result.cost
    assert cost is not None

    cascade = result.policies["cascade"].curve
    pre = result.policies["pre"].curve
    # At τ = 1.0 both escalate everything (every p̂ < 1 bar an exact 1.0).
    assert cascade.points[-1].cost_per_run >= pre.points[-1].cost_per_run
    # At τ = 0 neither escalates, so both pay exactly the cheap arm.
    assert cascade.points[0].cost_per_run == pytest.approx(cost.cheap_usd)
    assert pre.points[0].cost_per_run == pytest.approx(cost.cheap_usd)


def test_every_fitted_policy_carries_a_random_control_at_its_own_rate(
    tmp_path: Path, splits: Path, complete
) -> None:
    """04 §3.6's control, matched to the proposed rate — not to an arbitrary one."""
    result = _fit(tmp_path, splits)
    for fit in result.policies.values():
        assert fit.control is not None
        assert fit.operating.point is not None
        assert fit.control.escalation_rate == pytest.approx(
            fit.operating.point.escalation_rate, abs=0.01
        )


def test_each_policy_reports_its_own_accuracy_with_a_ci(
    tmp_path: Path, splits: Path, complete
) -> None:
    """The control comparison has to be interval against interval, not point against point."""
    result = _fit(tmp_path, splits)
    for fit in result.policies.values():
        assert fit.accuracy is not None, f"{fit.router} has no CI"
        assert fit.accuracy.low <= fit.accuracy.point <= fit.accuracy.high
        assert fit.accuracy.n == CALIBRATION_N
        # The CI is over the *routed* answers, so it must match the curve's own point estimate.
        assert fit.accuracy.point == pytest.approx(fit.operating.point.accuracy)
        assert fit.intervals_overlap in (True, False)


def test_the_report_states_the_control_verdict_in_words(
    tmp_path: Path, splits: Path, complete
) -> None:
    """Part 2's requirement: say plainly whether each policy beats the control, with CIs."""
    text = render_report(_fit(tmp_path, splits))
    assert text.count("random-escalation control (04 §3.6)") == 2  # once per policy
    assert "BEATS" in text or "does **NOT** beat" in text
    assert "random escalation at the same rate" in text
    # An overlap claim must never be presented as a significance test.
    assert "not a test of no difference" in text or "do not overlap" in text


def test_a_degenerate_operating_point_is_reported_as_failing_the_success_criterion(
    tmp_path: Path, splits: Path, complete
) -> None:
    """04 §3.5's rule and 08 §'s success criterion are different bars and can disagree.

    Pinned because they *did* disagree on the real calibration set on 21 Dec 2026: the cheap arm
    at 75.0% cleared the 73.8% floor, so the rule chose τ = 0.00 — escalating nothing — while Δ
    against always-strong was −7.0 [−16.0, +2.0], far below the −5 point margin. A report that
    printed the proposal without that verdict would read as a basis for freezing.
    """
    # Cheap at 92%, strong at 100%: the cheap arm clears the 90% floor on its own, as it really
    # does, while still being wrong often enough for there to be something to learn.
    _store_answers(complete, CHEAP_ARM, correct_every=1)
    _store_answers(complete, STRONG_ARM, correct_every=1)
    complete.executemany(
        "UPDATE predictions SET step = 5 WHERE system = ? AND run_id = ?",
        [(CHEAP_ARM, run_id) for run_id in _run_ids(8)],
    )
    complete.commit()
    result = _fit(tmp_path, splits)

    proposal = result.proposal
    assert proposal is not None
    assert proposal.operating.tau == pytest.approx(0.0)
    assert proposal.operating.point.escalation_rate == pytest.approx(0.0)
    assert proposal.operating.target_met is True  # the rule's own bar is cleared
    assert proposal.delta_vs_strong is not None

    text = render_report(result)
    assert "success criterion" in text
    assert "different bar" in text


def test_the_report_names_the_best_point_under_the_projects_own_criterion(
    tmp_path: Path, splits: Path, complete
) -> None:
    """08 §'s criterion is computed with `at_cost_fraction`, which exists in sweep.py for it."""
    result = _fit(tmp_path, splits)
    for fit in result.policies.values():
        if fit.success_point is None:
            continue
        assert fit.success_point.cost_per_run <= 0.5 * result.cost.strong_usd + 1e-12
        assert fit.success_delta is not None
    assert "DEC-082's τ (≤ 50% cost)" in render_report(result)


def test_a_passing_point_is_searched_for_across_both_policies(
    tmp_path: Path, splits: Path, complete
) -> None:
    """The first version of §5 cited the proposal's own best point as proof the grid had a passing
    one — and on the real data that point failed while the other policy's passed. A claim about
    the grid is checked against the grid."""
    result = _fit(tmp_path, splits)
    passing = run_fit._best_passing_point(result)
    if passing is None:
        for fit in result.policies.values():
            assert fit.success_delta is None or (
                fit.success_delta.low * 100 <= run_fit.NON_INFERIORITY_MARGIN_POINTS
            )
    else:
        name, fit = passing
        assert name in result.policies
        assert fit.success_delta.low * 100 > run_fit.NON_INFERIORITY_MARGIN_POINTS


def test_the_fit_is_deterministic_given_the_seed(tmp_path: Path, splits: Path, complete) -> None:
    """Same database, same seed, same proposal — byte for byte apart from the timestamp."""
    first = thresholds_payload(_fit(tmp_path, splits))
    second = thresholds_payload(_fit(tmp_path, splits))
    for payload in (first, second):
        payload.pop("generated_at")
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_a_different_seed_is_allowed_to_differ_but_stays_a_probability(
    tmp_path: Path, splits: Path, complete
) -> None:
    """Determinism is a property of the seed, not of the code ignoring it."""
    result = _fit(tmp_path, splits, seed=7)
    assert result.proposal is not None
    assert 0.0 <= float(result.proposal.operating.tau or 0.0) <= 1.0


def test_abstentions_count_as_wrong(tmp_path: Path, splits: Path, complete) -> None:
    """Conservative by decision: an abstention is not a free pass on the accuracy column."""
    _store_answers(complete, CHEAP_ARM, correct_every=1, abstain=4)
    result = _fit(tmp_path, splits)
    assert result.n_cheap_abstain == 4
    assert result.cheap_accuracy == pytest.approx(0.96)


# --------------------------------------------------------------------------- the artefacts


def test_the_proposal_satisfies_the_contract_the_freeze_consumes(
    tmp_path: Path, splits: Path, complete
) -> None:
    """A proposal `policy freeze` would reject is worse than no proposal at all."""
    result = _fit(tmp_path, splits)
    path = tmp_path / "escalation_thresholds.json"
    run_fit.write_thresholds(result, path)

    data = load_thresholds(path)  # raises PolicyFreezeRefused if the contract is broken
    assert data["fitted_on"] == CALIBRATION_SET
    assert data["seed"] == CALIBRATION_SEED
    assert data["arms"] == {"cheap": CHEAP_ARM, "strong": STRONG_ARM}
    assert 0.0 <= data["tau"] <= 1.0
    assert data["control"]["random_escalation"]["draws"] == 1000
    assert data["status"] == "PROPOSED"


def test_the_proposal_carries_the_coefficients_not_just_tau(
    tmp_path: Path, splits: Path, complete
) -> None:
    """τ alone names an operating point nobody could reapply: p̂ comes from the model."""
    payload = thresholds_payload(_fit(tmp_path, splits))
    policy = payload["policy"]
    assert policy["signals"], "no signal order recorded"
    assert set(policy["coefficients"]) == set(policy["signals"])
    assert isinstance(policy["intercept"], float)
    assert payload["policies"]["pre"]["tau"] is not None
    assert payload["policies"]["cascade"]["tau"] is not None


def test_the_report_says_proposed_and_never_frozen(tmp_path: Path, splits: Path, complete) -> None:
    text = render_report(_fit(tmp_path, splits))
    assert "PROPOSED, NOT FROZEN" in text
    assert "Nothing in this file is frozen" in text
    assert "DEC-060" in text and "DEC-078" in text
    # The control has to be visible to a reader, not only in the JSON.
    assert "random escalation at the same" in text


def test_main_writes_both_artefacts(tmp_path: Path, splits: Path, complete) -> None:
    report = tmp_path / "escalation_calibration.md"
    thresholds = tmp_path / "escalation_thresholds.json"
    result = main_router_fit(
        db_path=tmp_path / "t.db",
        splits_dir=splits,
        report_path=report,
        thresholds_path=thresholds,
    )
    assert report.is_file() and thresholds.is_file()
    assert result.selected in {"pre", "cascade"}
    assert "PROPOSED" in report.read_text(encoding="utf-8")


def test_nothing_is_written_when_the_fit_is_refused(tmp_path: Path, splits: Path, complete) -> None:
    """A refusal must leave the reports directory as it found it."""
    report = tmp_path / "escalation_calibration.md"
    thresholds = tmp_path / "escalation_thresholds.json"
    with pytest.raises(CalibrationRefused):
        main_router_fit(
            db_path=tmp_path / "t.db",
            splits_dir=splits,
            set_name="testA",
            report_path=report,
            thresholds_path=thresholds,
        )
    assert not report.exists() and not thresholds.exists()


# --------------------------------------------------------------------------- the selection rule


def _policy(router: str, *, tau: float, cost: float, accuracy: float, met: bool):
    point = CurvePoint(tau=tau, escalation_rate=0.3, accuracy=accuracy, cost_per_run=cost)
    fit = run_fit.PolicyFit(router=router)
    fit.model = object()  # only `fitted` is consulted
    fit.curve = object()
    fit.operating = OperatingPoint(tau=tau, point=point, target_met=met)
    return fit


def test_the_cheaper_policy_meeting_the_target_is_proposed() -> None:
    policies = {
        "pre": _policy("pre", tau=0.4, cost=0.004, accuracy=0.60, met=True),
        "cascade": _policy("cascade", tau=0.5, cost=0.003, accuracy=0.62, met=True),
    }
    name, reason = select_policy(policies)
    assert name == "cascade"
    assert "lower cost" in reason


def test_a_policy_missing_the_target_loses_to_one_that_meets_it() -> None:
    policies = {
        "pre": _policy("pre", tau=0.1, cost=0.001, accuracy=0.30, met=False),
        "cascade": _policy("cascade", tau=0.6, cost=0.005, accuracy=0.62, met=True),
    }
    name, reason = select_policy(policies)
    assert name == "cascade"
    assert "only policy" in reason


def test_when_neither_meets_the_target_the_artefact_says_so() -> None:
    policies = {
        "pre": _policy("pre", tau=0.1, cost=0.002, accuracy=0.30, met=False),
        "cascade": _policy("cascade", tau=0.6, cost=0.008, accuracy=0.40, met=False),
    }
    name, reason = select_policy(policies)
    assert name == "pre"  # better accuracy per dollar
    assert "TARGET MISSED" in reason


def test_every_refusal_is_printable_on_a_windows_console(
    tmp_path: Path, splits: Path, complete
) -> None:
    """cp1252 cannot encode a tau, and the CLI prints the refusal.

    Found the hard way on 20 Dec 2026: the incomplete-inputs refusal carried a literal tau, so the
    command died inside its own error handler with a `UnicodeEncodeError` and the user saw a
    traceback instead of the reason. The report file is UTF-8 and may keep its symbols; anything
    that reaches a console may not.
    """
    complete.execute("DELETE FROM predictions WHERE system = ? AND run_id = ?",
                     (CHEAP_ARM, _run_ids(1)[0]))
    complete.commit()

    messages = []
    for kwargs in ({"set_name": "testA"}, {}):
        with pytest.raises(CalibrationRefused) as error:
            _fit(tmp_path, splits, **kwargs)
        messages.append(str(error.value))

    for message in messages:
        message.encode("cp1252")  # raises UnicodeEncodeError if a symbol slipped back in


def test_no_fitted_policy_means_no_proposal() -> None:
    assert select_policy({}) == ("", "no policy could be fitted")
    assert run_fit.select_pinned_policy({}) == ("", "no policy could be fitted")
    with pytest.raises(CalibrationRefused, match="nothing to freeze"):
        thresholds_payload(run_fit.CalibrationFit())


# ------------------------------------------------------------------ DEC-082: which rule governs


def _master(router: str, *, tau: float, accuracy: float, cost: float, beats: bool):
    """A PolicyFit carrying only what `select_pinned_policy` consults."""
    point = CurvePoint(tau=tau, escalation_rate=0.3, accuracy=accuracy, cost_per_run=cost)
    fit = run_fit.PolicyFit(router=router)
    fit.model = object()
    fit.curve = object()
    fit.master = MasterPoint(tau=tau, point=point, beats_control=beats, strong_cost=0.006)
    return fit


def test_dec082_pins_the_most_accurate_qualifying_point_across_both_policies() -> None:
    """08 § judges accuracy under a cost ceiling, so the rule ranks on accuracy, not on cost.

    This is the whole substance of DEC-082: DEC-081 would have taken the cheaper point (`pre`
    here), and on the real calibration data that was the point escalating nothing.
    """
    policies = {
        "pre": _master("pre", tau=0.80, accuracy=0.80, cost=0.00268, beats=True),
        "cascade": _master("cascade", tau=0.80, accuracy=0.87, cost=0.00246, beats=True),
    }
    name, reason = run_fit.select_pinned_policy(policies)
    assert name == "cascade"
    assert "DEC-082" in reason


def test_dec082_ignores_a_policy_that_cannot_beat_its_own_control() -> None:
    """A more accurate point that does not beat chance at its own rate is not an operating point."""
    policies = {
        "pre": _master("pre", tau=0.10, accuracy=0.95, cost=0.00100, beats=False),
        "cascade": _master("cascade", tau=0.80, accuracy=0.70, cost=0.00246, beats=True),
    }
    name, _ = run_fit.select_pinned_policy(policies)
    assert name == "cascade"


def test_dec082_pins_nothing_when_no_point_qualifies() -> None:
    """DEC-082's failure mode is a refusal, not a fallback: nothing is frozen, and it says why."""
    policies = {
        "pre": _master("pre", tau=0.10, accuracy=0.95, cost=0.00100, beats=False),
        "cascade": _master("cascade", tau=0.20, accuracy=0.90, cost=0.00200, beats=False),
    }
    name, reason = run_fit.select_pinned_policy(policies)
    assert name == ""
    assert "NO QUALIFYING OPERATING POINT" in reason

    result = run_fit.CalibrationFit(policies=policies, pinned_router=name, pinned_note=reason)
    with pytest.raises(CalibrationRefused, match="nothing to freeze"):
        thresholds_payload(result)


def test_the_pinned_point_obeys_08s_cost_ceiling_and_beats_its_control(
    tmp_path: Path, splits: Path, complete
) -> None:
    """The two constraints DEC-082's rule is made of, checked on a real fit rather than a stub."""
    result = _fit(tmp_path, splits)
    pinned = result.pinned
    assert pinned is not None and pinned.master.point is not None, result.pinned_note

    ceiling = run_fit.SUCCESS_COST_FRACTION * result.cost.strong_usd
    assert pinned.master.point.cost_per_run <= ceiling + 1e-12
    assert pinned.master.cost_share <= run_fit.SUCCESS_COST_FRACTION + 1e-9
    assert pinned.master.beats_control
    assert pinned.master_control is not None
    assert pinned.master.point.accuracy > pinned.master_control.accuracy.point
    # And the accuracy interval is over the *routed* answers at DEC-082's τ, not at 04 §3.5's.
    assert pinned.master_accuracy is not None
    assert pinned.master_accuracy.point == pytest.approx(pinned.master.point.accuracy)
    assert pinned.master_delta is not None


def test_both_rules_and_both_policies_are_disclosed(
    tmp_path: Path, splits: Path, complete
) -> None:
    """DEC-082 made disclosure part of the decision: the superseded rule cannot be dropped."""
    result = _fit(tmp_path, splits)
    payload = thresholds_payload(result)

    rules = payload["rules"]
    assert rules["governing"] == "DEC-082"
    assert rules["master_08"]["selected_policy"] == result.pinned_router
    assert rules["superseded_04_3_5"]["decision"] == "DEC-081"
    assert rules["superseded_04_3_5"]["selected_policy"] == result.selected
    # 04 §3.7: both policies reported under the rule that now governs, not only under the old one.
    for name in ("pre", "cascade"):
        assert payload["policies"][name]["master_08"]["tau"] is not None
    # The top-level block `policy freeze` consumes is DEC-082's point, not 04 §3.5's.
    assert payload["tau"] == pytest.approx(float(result.pinned.master.tau))
    assert payload["cascade"] is result.pinned.cascade

    text = render_report(result)
    assert "DEC-082" in text and "04 §3.5" in text
    assert "The operating point the freeze pins" in text


def test_the_conflict_is_only_claimed_when_the_rules_actually_disagree(
    tmp_path: Path, splits: Path, complete
) -> None:
    """`rules_disagree` is computed, so the report cannot assert a conflict that did not happen."""
    result = _fit(tmp_path, splits)
    if result.rules_disagree:
        assert "### 4.1 The rule conflict, disclosed" in render_report(result)
    else:
        assert "both rules select the same operating point" in render_report(result)
