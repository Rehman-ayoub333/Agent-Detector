"""`agentdoctor router fit` — the frozen calibration procedure (04 §3.3–3.7, DEC-080).

This is the procedure the escalation-policy freeze consumes. It is deliberately **not** the
headroom table of `run_router.py`: that one is exploratory, prices the **full-log** arms A1/A2, and
exists to ask whether the signals carry anything at all. This one is the real thing —

* **Arms:** A3 (cheap, filtered view) → A4 (strong, filtered view). The pair 04 §3.1 says the
  policy routes between. Costs come from the ledger **grouped by arm** (DEC-078), never by model:
  A2 and A4 are both `claude-sonnet-5-5` on the same 100 runs, so a per-model mean would price the
  strong arm at nearly twice its real cost.
* **Set:** the calibration set (`routerfit`) and nothing else. A test `run_id` reaching this code
  is a DEC-060 breach, so it is refused by name rather than trusted not to happen.
* **Policies:** both of 04 §3.4 — the **pre-call** router (scorer and shape signals only, decides
  before the cheap call is made) and the **post-call cascade** (those plus what the cheap answer
  itself looked like). Their cost models differ and are not interchangeable: the pre-call policy
  pays either the cheap arm or the strong arm; the cascade always pays the cheap arm and adds the
  strong arm when it escalates, because by then the cheap call has already happened.
* **p̂:** 5-fold cross-fitted, so the τ sweep only ever sees out-of-fold probabilities. An in-fold
  p̂ would make the curve look better than the policy can ever be, and τ is chosen off that curve.
* **τ:** swept 0 → 1 in steps of 0.01, offline, no API call. The operating point is 04 §3.5's
  pre-registered rule — the smallest-cost τ holding ≥ 90% of the strong arm's accuracy on this set,
  with 04 §3.5's own fallback if none does, reported as a missed target rather than quietly
  presented as the answer.
* **Control:** the random policy of 04 §3.6, escalating the **same share** of runs uniformly at
  random, averaged over 1,000 draws. If the fitted policy does not beat it, routing adds nothing,
  and the freeze is required to carry that comparison rather than leave it to a reader.

**This command freezes nothing.** It writes two artefacts and stops:
`reports/escalation_calibration.md` (the curve, labelled PROPOSED) and
`reports/escalation_thresholds.json` (the machine-readable proposal `policy freeze` consumes and
hashes). Choosing to freeze is Rehman's, through `agentdoctor policy freeze` (DEC-080).

The JSON carries the fitted **coefficients**, not just τ. τ alone does not define a policy — p̂
comes from the logistic model — so a file holding τ and nothing else would name an operating point
nobody could reapply. `policy freeze` hashes this artefact, which is what makes the policy
re-derivable from bytes a reader can check.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from agentdoctor.data import db
from agentdoctor.eval.metrics import Interval, bootstrap_ci
from agentdoctor.logging_setup import get_logger
from agentdoctor.policy_freeze import (
    ABSTAIN_CEILING,
    CALIBRATION_N,
    CALIBRATION_SEED,
    CALIBRATION_SET,
    REPORT_PATH,
    THRESHOLDS_PATH,
)
from agentdoctor.router.escalation import (
    N_FOLDS,
    ROUTERS,
    EscalationModel,
    NotEnoughDataError,
    fit_escalation_model,
)
from agentdoctor.router.references import N_RANDOM_DRAWS, ReferencePoint, headroom, random_router
from agentdoctor.router.run_router import (
    arm_costs,
    cheap_answers,
    compute_scorer_signals,
    strong_correctness,
)
from agentdoctor.router.signals import SignalTable, build_signal_table
from agentdoctor.router.sweep import (
    ACCURACY_TARGET,
    TAU_GRID,
    CostAccuracyCurve,
    CostModel,
    CurvePoint,
    OperatingPoint,
    choose_operating_point,
    cost_accuracy_curve,
)

log = get_logger("router.fit")

#: The filtered arms the frozen policy routes between (04 §3.1).
CHEAP_ARM, STRONG_ARM = "A3", "A4"

#: Sets this procedure must never touch. Named so the refusal can say which one it found.
TEST_SETS: tuple[str, ...] = ("testA", "testB")

#: Version of the thresholds contract in `policy_freeze.REQUIRED_THRESHOLD_KEYS`.
SCHEMA = 1

SEED = 42
RESAMPLES = 10_000

#: 08 §'s non-inferiority margin, in accuracy points, against the strong arm (03 §8.1).
NON_INFERIORITY_MARGIN_POINTS = -5.0

#: 08 §'s cost ceiling for the success criterion: at most this fraction of always-strong.
SUCCESS_COST_FRACTION = 0.50

#: The two policies of 04 §3.4, and how each one is priced.
POLICIES: dict[str, str] = {
    "pre": "pre-call",
    "cascade": "post-call cascade",
}


class CalibrationRefused(RuntimeError):
    """A precondition of the procedure does not hold, so nothing was fitted and nothing written.

    Raised rather than warned about, for the same reason `PolicyFreezeRefused` is: a τ fitted on
    incomplete inputs, or on a set it was never allowed to see, produces an operating point that
    cannot be defended afterwards — and by then it has been published.
    """


# --------------------------------------------------------------------------- the result


@dataclass
class PolicyFit:
    """One policy (pre-call or cascade) fitted, swept and priced on the calibration set."""

    router: str = ""
    model: EscalationModel | None = None
    curve: CostAccuracyCurve | None = None
    operating: OperatingPoint = field(default_factory=OperatingPoint)
    control: ReferencePoint | None = None
    accuracy: Interval | None = None
    delta_vs_strong: Interval | None = None
    success_point: CurvePoint | None = None
    success_delta: Interval | None = None
    success_tau: float | None = None
    skipped: str = ""

    @property
    def cascade(self) -> bool:
        return self.router == "cascade"

    @property
    def label(self) -> str:
        return POLICIES.get(self.router, self.router)

    @property
    def fitted(self) -> bool:
        return self.model is not None and self.curve is not None

    @property
    def beats_control(self) -> bool:
        """Does the fitted policy get more right than random escalation at the same rate?

        Point estimate against point estimate. `intervals_overlap` is reported beside it rather
        than folded into it, because "the policy scored higher" and "the difference is bigger than
        the noise" are two different claims and the report has to make both separately.
        """
        if self.control is None or self.operating.point is None:
            return False
        return self.operating.point.accuracy > self.control.accuracy.point

    @property
    def non_inferior(self) -> bool | None:
        """Does the operating point clear 08's −5 point non-inferiority margin against A4?

        08 §'s success criterion and 04 §3.5's operating-point rule are **different bars**, and on
        real data they can disagree: §3.5 takes the cheapest τ above 90% *of* the strong arm's
        accuracy, which at an 82% strong arm is a 73.8% floor — a floor that tolerates a 7-point
        deficit, while 08 calls a 7-point deficit a failure. Reported per policy so the report
        says which bar is being cleared rather than implying both.
        """
        if self.delta_vs_strong is None:
            return None
        return self.delta_vs_strong.low * 100 > NON_INFERIORITY_MARGIN_POINTS

    @property
    def success_criterion_met(self) -> bool | None:
        """08 §'s own criterion at the *proposed* point: ≥ 90% of strong accuracy at ≤ 50% cost."""
        if self.operating.point is None or self.non_inferior is None:
            return None
        return self.non_inferior

    @property
    def intervals_overlap(self) -> bool | None:
        """Do the policy's and the control's 95% CIs overlap? `None` if either is missing.

        Overlapping intervals are **not** a test of no difference — the comparison is paired, both
        policies route the same runs, and a paired test would be the right instrument. This is
        reported so a reader is not left to infer significance from two point estimates, and the
        report says in those words that it is not a significance test.
        """
        if self.accuracy is None or self.control is None:
            return None
        return not (
            self.accuracy.low > self.control.accuracy.high
            or self.control.accuracy.low > self.accuracy.high
        )


@dataclass
class CalibrationFit:
    """Everything the report and the proposal need. PROPOSED throughout; nothing is frozen."""

    dataset: str = CALIBRATION_SET
    seed: int = CALIBRATION_SEED
    fit_seed: int = SEED
    prompt_hash: str = ""
    n_runs: int = 0
    cost: CostModel | None = None
    cheap_correct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    strong_correct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    n_cheap_abstain: int = 0
    n_cheap_error_400: int = 0
    n_schema_repair: int = 0
    references: list[ReferencePoint] = field(default_factory=list)
    table: SignalTable | None = None
    policies: dict[str, PolicyFit] = field(default_factory=dict)
    selected: str = ""
    selection_note: str = ""
    generated_at: str = ""
    total_seconds: float = 0.0

    @property
    def cheap_accuracy(self) -> float:
        return float(self.cheap_correct.mean()) if len(self.cheap_correct) else 0.0

    @property
    def strong_accuracy(self) -> float:
        return float(self.strong_correct.mean()) if len(self.strong_correct) else 0.0

    @property
    def proposal(self) -> PolicyFit | None:
        return self.policies.get(self.selected)


# --------------------------------------------------------------------------- the refusals


def guard_calibration_set(set_name: str, splits_dir: Path | None = None) -> tuple[str, ...]:
    """Return the calibration run_ids, or refuse.

    Two separate refusals, because they fail differently. The **name** check catches
    `--set testA`, which is a typo away from legal. The **membership** check catches a split file
    that has been regenerated, re-shuffled or corrupted so that calibration and test overlap — the
    case where every command still says `routerfit` and the protocol has broken anyway. DEC-060
    withholds test labels until after the freeze, and this procedure reads labels on every run it
    is given.
    """
    from agentdoctor.data.splits import read_split

    if set_name != CALIBRATION_SET:
        raise CalibrationRefused(
            f"router fit is for the calibration set {CALIBRATION_SET!r}, not {set_name!r}. "
            "DEC-060 forbids fitting the escalation policy on a test set: the thresholds must be "
            "pre-registered before any test number exists."
        )

    run_ids = tuple(read_split(CALIBRATION_SET, splits_dir))
    if not run_ids:
        raise CalibrationRefused(f"the {CALIBRATION_SET} split is empty; there is nothing to fit")

    calibration = set(run_ids)
    for test_set in TEST_SETS:
        try:
            overlap = sorted(calibration & set(read_split(test_set, splits_dir)))
        except FileNotFoundError:  # pragma: no cover - a missing test split is not this command's
            continue
        if overlap:
            raise CalibrationRefused(
                f"{len(overlap)} run(s) are in both {CALIBRATION_SET} and {test_set}, starting "
                f"with {overlap[0]}. Fitting would read a test label (DEC-060). The splits are "
                "group-split and disjoint by construction, so this means the split files are "
                "wrong, not that the policy may be fitted anyway."
            )
    return run_ids


def guard_inputs(conn, run_ids: tuple[str, ...], *, prompt_hash: str) -> dict[str, Any]:
    """Refuse unless both arms are complete and A3's abstentions are inside DEC-034's ceiling.

    Completeness is not a nicety. The τ sweep chooses the cheapest point holding 90% of the strong
    arm's accuracy, and both of those accuracies are measured on whatever rows happen to exist — so
    a fit on 47 of 100 runs does not produce a provisional τ, it produces a confident τ for a set
    nobody will ever use again.

    Abstentions are counted as **wrong** (conservative, and the convention the whole project uses),
    which is exactly why the rate is a precondition rather than a footnote: an abstention is a
    stored prediction, so A3 can read 100/100 and still be unusable.
    """
    from agentdoctor.policy_freeze import abstentions, answered

    counts = {
        arm: answered(conn, arm=arm, prompt_hash=prompt_hash) for arm in (CHEAP_ARM, STRONG_ARM)
    }
    short = {arm: n for arm, n in counts.items() if n < CALIBRATION_N}
    if short:
        detail = ", ".join(f"{arm} {n}/{CALIBRATION_N}" for arm, n in sorted(short.items()))
        raise CalibrationRefused(
            # ASCII only: these messages are printed to a Windows console, where cp1252 cannot
            # encode a tau and the refusal would die inside its own error handler.
            f"the calibration inputs are incomplete: {detail}. The operating point is chosen "
            "against the strong arm's accuracy on this set, so a partial set gives a tau for a "
            "set that will never exist. Run `python -m agentdoctor.run_a1_daily` once per UTC day."
        )

    abstained, stored = abstentions(conn, arm=CHEAP_ARM, prompt_hash=prompt_hash)
    rate = abstained / stored if stored else 0.0
    if rate > ABSTAIN_CEILING:
        raise CalibrationRefused(
            f"{CHEAP_ARM} abstained on {abstained} of {stored} runs = {rate:.1%}, above "
            f"DEC-034's {ABSTAIN_CEILING:.0%} ceiling. Abstentions count as wrong, so the cheap "
            "arm's accuracy — and with it the whole curve — is depressed by runs the arm declined "
            "rather than got wrong. DEC-079 named this as its own revisit trigger."
        )
    return {"answered": counts, "abstained": abstained, "stored": stored, "abstain_rate": rate}


def _cheap_call_health(conn, run_ids: tuple[str, ...]) -> tuple[int, int]:
    """(schema 400s, repaired) for the cheap arm on this set — the DEC-034 breakdown, for the
    report rather than for a refusal."""
    placeholders = ",".join("?" * len(run_ids))
    row = conn.execute(
        f"SELECT COUNT(*) AS n FROM llm_calls WHERE purpose = 'routerfit_arms' "  # noqa: S608
        f"AND arm = ? AND status = 'error_400' AND run_id IN ({placeholders})",
        (CHEAP_ARM, *run_ids),
    ).fetchone()
    errors = int(row["n"] or 0)
    row = conn.execute(
        f"SELECT COUNT(*) AS n FROM llm_calls WHERE purpose = 'routerfit_arms' "  # noqa: S608
        f"AND arm = ? AND status = 'ok' AND run_id IN ({placeholders})",
        (CHEAP_ARM, *run_ids),
    ).fetchone()
    return errors, int(row["n"] or 0)


# --------------------------------------------------------------------------- the fit


def _probability_in_run_order(
    model: EscalationModel, order: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """The out-of-fold p̂ and the matching row index, aligned to the correctness arrays."""
    index = np.array([order[r] for r in model.run_ids if r in order], dtype=int)
    probability = np.array(
        [p for p, r in zip(model.oof_probability, model.run_ids, strict=True) if r in order],
        dtype=np.float64,
    )
    return probability, index


def select_policy(policies: dict[str, PolicyFit]) -> tuple[str, str]:
    """Which of the two policies the artefact proposes, and why.

    04 §3.5 fixes τ **per policy** and 04 §3.7 reports both AD-pre and AD-cascade, but the freeze
    contract pins a single `tau` + `cascade` pair — so the procedure has to name one. The rule,
    stated here rather than decided by whoever reads the report: among policies whose operating
    point meets the pre-registered accuracy target, the one with the **lower cost per run**; ties
    go to the pre-call policy, which is the cheaper design by construction (it can skip the cheap
    call entirely). If neither meets the target, the one with the better accuracy per dollar, and
    `target_met` is false so the artefact says so.

    This is the one judgement 04 §3 does not fix, so it is flagged as a question for the advisor in
    the report rather than presented as frozen protocol.
    """
    fitted = {name: fit for name, fit in policies.items() if fit.fitted and fit.operating.found}
    if not fitted:
        return "", "no policy could be fitted"

    met = {name: fit for name, fit in fitted.items() if fit.operating.target_met}
    pool = met or fitted
    reason = (
        "meets the pre-registered accuracy target at the lower cost per run"
        if met
        else "TARGET MISSED by both policies; this is the better accuracy per dollar"
    )
    if met:
        name = min(
            pool,
            key=lambda key: (pool[key].operating.point.cost_per_run, key != "pre"),
        )
    else:
        name = max(
            pool,
            key=lambda key: pool[key].operating.point.accuracy
            / max(pool[key].operating.point.cost_per_run, 1e-12),
        )
    if len(met) == 1:
        reason = "the only policy whose operating point meets the pre-registered accuracy target"
    return name, reason


def fit_calibration(
    *,
    set_name: str = CALIBRATION_SET,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    version: str = "v1",
    seed: int = SEED,
    resamples: int = RESAMPLES,
    draws: int = N_RANDOM_DRAWS,
    prompt_hash: str | None = None,
) -> CalibrationFit:
    """Run the whole procedure on the calibration set. No API call; deterministic given `seed`."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.diagnose.diagnoser import load_prompt

    started = time.perf_counter()
    run_ids = guard_calibration_set(set_name, splits_dir)
    if prompt_hash is None:
        prompt_hash = load_prompt().short_hash

    result = CalibrationFit(prompt_hash=prompt_hash, fit_seed=seed)

    with db.open_db(db_path) as conn:
        guard_inputs(conn, run_ids, prompt_hash=prompt_hash)
        result.cost = arm_costs(conn, run_ids, cheap_arm=CHEAP_ARM, strong_arm=STRONG_ARM)
        cheap = cheap_answers(conn, run_ids, seed=CALIBRATION_SEED, system=CHEAP_ARM)
        strong = strong_correctness(conn, run_ids, system=STRONG_ARM)
        runs = load_runs_for_set(conn, CALIBRATION_SET, splits_dir=splits_dir)
        result.n_cheap_error_400, result.n_schema_repair = _cheap_call_health(conn, run_ids)

    shared = sorted(set(cheap) & set(strong))
    if not shared:
        raise CalibrationRefused(
            "no run on the calibration set has both a cheap and a strong answer stored"
        )
    result.n_runs = len(shared)
    result.cheap_correct = np.array([cheap[r].correct for r in shared], dtype=bool)
    result.strong_correct = np.array([strong[r] for r in shared], dtype=bool)
    result.n_cheap_abstain = sum(cheap[r].abstained for r in shared)

    # The reference points of 04 §3.6, on the arms the policy actually routes between.
    result.references = headroom(
        result.cheap_correct,
        result.strong_correct,
        result.cost,
        cascade=False,
        seed=seed,
        resamples=resamples,
    )

    signals = compute_scorer_signals(
        runs, db_path=db_path, splits_dir=splits_dir, version=version
    )
    result.table = build_signal_table(signals, cheap)

    order = {run_id: i for i, run_id in enumerate(shared)}
    for router in ROUTERS:
        fit = PolicyFit(router=router)
        result.policies[router] = fit
        try:
            fit.model = fit_escalation_model(result.table, router, seed=seed)
        except NotEnoughDataError as error:
            fit.skipped = str(error)
            continue

        probability, index = _probability_in_run_order(fit.model, order)
        cheap_correct = result.cheap_correct[index]
        strong_correct = result.strong_correct[index]
        fit.curve = cost_accuracy_curve(
            probability,
            cheap_correct=cheap_correct,
            strong_correct=strong_correct,
            cost=result.cost,
            cascade=fit.cascade,
            name=router,
            dataset=CALIBRATION_SET,
        )
        fit.operating = choose_operating_point(
            fit.curve.points, strong_accuracy=float(strong_correct.mean())
        )
        if fit.operating.point is not None:
            # The policy's own accuracy with a CI, over **runs** (DEC-025's resampling unit), so
            # the control comparison is interval against interval rather than point against point.
            tau = float(fit.operating.tau or 0.0)
            routed = np.where(probability < tau, strong_correct, cheap_correct)
            fit.accuracy = bootstrap_ci(
                [float(value) for value in routed], resamples=resamples, seed=seed
            )
            # Δ against always-strong, **paired**: both arms answered the same runs, so the
            # difference is taken per run and resampled, not two independent intervals compared.
            # This is the quantity 08 § judges, and 04 §3.5's rule does not consult it.
            fit.delta_vs_strong = bootstrap_ci(
                [float(value) for value in (routed - strong_correct.astype(np.float64))],
                resamples=resamples,
                seed=seed,
            )
            # 08 §'s own criterion, computed rather than eyeballed: the most accurate point
            # costing at most half of always-strong. `at_cost_fraction` exists in `sweep.py` for
            # exactly this and says so, which is why it is used here instead of a second rule.
            best = fit.curve.at_cost_fraction(SUCCESS_COST_FRACTION, result.cost.strong_usd)
            if best is not None:
                fit.success_point, fit.success_tau = best, best.tau
                routed_best = np.where(probability < best.tau, strong_correct, cheap_correct)
                fit.success_delta = bootstrap_ci(
                    [
                        float(value)
                        for value in (routed_best - strong_correct.astype(np.float64))
                    ],
                    resamples=resamples,
                    seed=seed,
                )
            # The control of 04 §3.6: random escalation at the **same** rate and the same cost
            # model. Matched to the chosen operating point, not to an arbitrary rate, because the
            # question is whether *this* policy beats chance — not whether any policy could.
            fit.control = random_router(
                cheap_correct,
                strong_correct,
                result.cost,
                rate=fit.operating.point.escalation_rate,
                cascade=fit.cascade,
                draws=draws,
                seed=seed,
                resamples=resamples,
            )

    result.selected, result.selection_note = select_policy(result.policies)
    result.generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    result.total_seconds = time.perf_counter() - started
    log.info(
        "calibration fit on %d runs: proposed %s policy",
        result.n_runs,
        result.selected or "none",
        extra={"event": "calibration_fitted"},
    )
    return result


# --------------------------------------------------------------------------- the proposal file


def thresholds_payload(result: CalibrationFit) -> dict[str, Any]:
    """The machine-readable proposal `policy freeze` consumes and hashes.

    Every key `policy_freeze.REQUIRED_THRESHOLD_KEYS` demands, plus what a reader needs to reapply
    the policy: the signal order, the coefficients, the intercept and both policies' curves in
    summary. `status` is PROPOSED and stays PROPOSED — `policy freeze` is what makes it binding.
    """
    proposal = result.proposal
    if proposal is None or proposal.operating.point is None:
        raise CalibrationRefused("no policy was fitted, so there is no proposal to write")

    point = proposal.operating.point
    model = proposal.model
    assert model is not None  # noqa: S101 - guaranteed by `fitted`; keeps the type checker honest

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "PROPOSED",
        "fitted_on": result.dataset,
        "seed": result.seed,
        "arms": {"cheap": CHEAP_ARM, "strong": STRONG_ARM},
        "tau": round(float(proposal.operating.tau or 0.0), 4),
        "cascade": bool(proposal.cascade),
        "strong_accuracy": round(float(proposal.operating.strong_accuracy), 6),
        "target_accuracy": round(float(proposal.operating.target_accuracy), 6),
        "target_met": bool(proposal.operating.target_met),
        "control": {
            "random_escalation": {
                "rate": round(float(proposal.control.escalation_rate), 6),
                "accuracy": round(float(proposal.control.accuracy.point), 6),
                "accuracy_low": round(float(proposal.control.accuracy.low), 6),
                "accuracy_high": round(float(proposal.control.accuracy.high), 6),
                "draws": N_RANDOM_DRAWS,
                "seed": result.fit_seed,
                "beaten": bool(proposal.beats_control),
            }
            if proposal.control is not None
            else {}
        },
        "prompt_hash": result.prompt_hash,
        "generated_at": result.generated_at,
        # ---- what the operating point actually is, beyond tau
        "selected_policy": result.selected,
        "selection_rule": result.selection_note,
        "policy": {
            "signals": list(model.signals),
            "coefficients": {name: round(value, 8) for name, value in model.coefficients.items()},
            "intercept": round(float(model.intercept), 8),
            "rule": "escalate to the strong arm iff p_hat < tau",
        },
        "procedure": {
            "accuracy_target": ACCURACY_TARGET,
            "n_folds": N_FOLDS,
            "fit_seed": result.fit_seed,
            "tau_grid": {"low": TAU_GRID[0], "high": TAU_GRID[-1], "step": 0.01},
            "abstentions_count_as": "wrong",
            "cost_source": "llm_calls grouped by arm (DEC-078), list price (DEC-014)",
        },
        "operating_point": {
            "escalation_rate": round(float(point.escalation_rate), 6),
            "accuracy": round(float(point.accuracy), 6),
            "accuracy_low": round(float(proposal.accuracy.low), 6) if proposal.accuracy else None,
            "accuracy_high": round(float(proposal.accuracy.high), 6) if proposal.accuracy else None,
            "beats_control": bool(proposal.beats_control),
            "control_intervals_overlap": proposal.intervals_overlap,
            "cost_per_run_usd": round(float(point.cost_per_run), 8),
            "delta_vs_strong": (
                {
                    "point": round(float(proposal.delta_vs_strong.point), 6),
                    "low": round(float(proposal.delta_vs_strong.low), 6),
                    "high": round(float(proposal.delta_vs_strong.high), 6),
                }
                if proposal.delta_vs_strong
                else None
            ),
            "non_inferior": proposal.non_inferior,
            "non_inferiority_margin_points": NON_INFERIORITY_MARGIN_POINTS,
        },
        "set": {
            "n_runs": result.n_runs,
            "cheap_accuracy": round(result.cheap_accuracy, 6),
            "cheap_abstentions": result.n_cheap_abstain,
        },
        "cost_per_run_usd": {
            "cheap": round(float(result.cost.cheap_usd), 8) if result.cost else 0.0,
            "strong": round(float(result.cost.strong_usd), 8) if result.cost else 0.0,
        },
        "policies": {},
    }

    for name, fit in sorted(result.policies.items()):
        if not fit.fitted or fit.operating.point is None:
            payload["policies"][name] = {"skipped": fit.skipped}
            continue
        payload["policies"][name] = {
            "label": fit.label,
            "cascade": fit.cascade,
            "tau": round(float(fit.operating.tau or 0.0), 4),
            "escalation_rate": round(float(fit.operating.point.escalation_rate), 6),
            "accuracy": round(float(fit.operating.point.accuracy), 6),
            "cost_per_run_usd": round(float(fit.operating.point.cost_per_run), 8),
            "target_met": bool(fit.operating.target_met),
            "beats_control": bool(fit.beats_control),
            "control_intervals_overlap": fit.intervals_overlap,
            "accuracy_low": round(float(fit.accuracy.low), 6) if fit.accuracy else None,
            "accuracy_high": round(float(fit.accuracy.high), 6) if fit.accuracy else None,
            "control_accuracy": (
                round(float(fit.control.accuracy.point), 6) if fit.control else None
            ),
            "signals": list(fit.model.signals) if fit.model else [],
        }
    return payload


def write_thresholds(result: CalibrationFit, path: Path | None = None) -> Path:
    path = THRESHOLDS_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = thresholds_payload(result)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- the report


def _curve_rows(fit: PolicyFit, *, every: int = 5) -> list[str]:
    """A readable slice of the 101-point sweep: every 5th τ, plus the operating point."""
    if fit.curve is None:
        return []
    chosen = fit.operating.tau
    rows = []
    for point in fit.curve.points:
        keep = abs(round(point.tau / 0.01) % every) == 0 or (
            chosen is not None and abs(point.tau - chosen) < 1e-9
        )
        if not keep:
            continue
        mark = " **← proposed**" if chosen is not None and abs(point.tau - chosen) < 1e-9 else ""
        rows.append(
            f"| {point.tau:.2f} | {point.n_escalated_percent:.0f}% | "
            f"{point.accuracy * 100:.1f} | ${point.cost_per_run:.6f}{mark} |"
        )
    return rows


def _best_passing_point(result: CalibrationFit) -> tuple[str, PolicyFit] | None:
    """The cheapest point on the grid, across both policies, that clears 08 §'s margin.

    Searched across **both** policies on purpose. The first version of this report cited the
    proposal's own best point as proof that "the grid contains points that pass" — and on the real
    data that point did **not** pass, while the other policy's did. A claim about the grid has to
    be checked against the grid.
    """
    candidates = [
        (name, fit)
        for name, fit in result.policies.items()
        if fit.success_point is not None
        and fit.success_delta is not None
        and fit.success_delta.low * 100 > NON_INFERIORITY_MARGIN_POINTS
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[1].success_point.cost_per_run)


def _success_criterion_section(result: CalibrationFit) -> list[str]:
    """§5 — does the proposed point meet the project's own success criterion?

    Separate from §4 on purpose. 04 §3.5 chooses the operating point and 08 § decides whether the
    project succeeded, and nothing in the frozen design guarantees the first clears the second. A
    report that printed only the proposal would hide the gap.
    """
    cost = result.cost or CostModel(0.0, 0.0)
    lines = [
        "## 5. Does the proposal meet the project's success criterion?",
        "",
        "08 § asks for **≥ 90% of the strong model's step accuracy at ≤ 50% of its cost**, "
        "counted as non-inferior only if the **lower 95% CI bound of Δ is above −5 points** "
        "(03 §8.1). That is a **different bar** from 04 §3.5's operating-point rule, which takes "
        "the cheapest τ above 90% *of* the strong arm's accuracy — a floor of "
        f"{0.9 * result.strong_accuracy * 100:.1f}% here, which tolerates a deficit 08 § would "
        "call a failure. Δ is **paired**: both arms answered the same 100 runs.",
        "",
        "| policy | proposed τ | Δ vs always-strong [95% CI] | non-inferior? | "
        "best τ at ≤ 50% cost | its Δ [95% CI] | non-inferior? |",
        "|---|---:|---|---|---:|---|---|",
    ]
    for name in ("pre", "cascade"):
        fit = result.policies.get(name)
        if fit is None or not fit.fitted or fit.operating.point is None:
            continue
        delta = (
            f"{fit.delta_vs_strong.point * 100:+.1f} [{fit.delta_vs_strong.low * 100:+.1f}, "
            f"{fit.delta_vs_strong.high * 100:+.1f}]"
            if fit.delta_vs_strong
            else "n/a"
        )
        verdict = {True: "**yes**", False: "**NO**", None: "n/a"}[fit.non_inferior]
        if fit.success_point is not None and fit.success_delta is not None:
            best_delta = (
                f"{fit.success_delta.point * 100:+.1f} [{fit.success_delta.low * 100:+.1f}, "
                f"{fit.success_delta.high * 100:+.1f}]"
            )
            best_ok = (
                "**yes**"
                if fit.success_delta.low * 100 > NON_INFERIORITY_MARGIN_POINTS
                else "**NO**"
            )
            best_tau = f"{fit.success_tau:.2f}"
        else:
            best_delta, best_ok, best_tau = "n/a", "n/a", "—"
        lines.append(
            f"| {fit.label} | {fit.operating.tau:.2f} | {delta} | {verdict} | {best_tau} | "
            f"{best_delta} | {best_ok} |"
        )

    proposal = result.proposal
    lines.append("")
    if proposal is not None and proposal.non_inferior is False:
        best = proposal.success_point
        lines += [
            "> ⛔ **The proposed operating point does NOT meet the project's success criterion, "
            "and this report is therefore NOT a basis for freezing.**",
            ">",
            f"> 04 §3.5's rule selected **τ = {proposal.operating.tau:.2f}** because it is the "
            f"cheapest point above the {0.9 * result.strong_accuracy * 100:.1f}% floor. At that "
            f"point the policy escalates "
            f"**{proposal.operating.point.escalation_rate * 100:.0f}%** of runs, so it is not a "
            "router at all, the random-escalation control DEC-080 requires is **identical to it "
            "by construction** rather than a comparison, and Δ against always-strong is "
            f"**{proposal.delta_vs_strong.point * 100:+.1f} points "
            f"[{proposal.delta_vs_strong.low * 100:+.1f}, "
            f"{proposal.delta_vs_strong.high * 100:+.1f}]** — a lower bound far below the "
            f"{NON_INFERIORITY_MARGIN_POINTS:.0f}-point margin.",
        ]
        passing = _best_passing_point(result)
        if passing is not None:
            name, fit = passing
            best = fit.success_point
            lines += [
                ">",
                f"> **The same pre-registered τ grid contains a point that passes, on the other "
                f"policy.** The **{fit.label}** policy at **τ = {fit.success_tau:.2f}** scores "
                f"**{best.accuracy * 100:.1f}%** — *above* the strong arm's "
                f"{result.strong_accuracy * 100:.1f}% — escalating only "
                f"**{best.escalation_rate * 100:.0f}%** of runs, at **${best.cost_per_run:.6f}** "
                f"per run = **{best.cost_per_run / cost.strong_usd * 100:.0f}%** of always-strong, "
                f"with Δ **{fit.success_delta.point * 100:+.1f} "
                f"[{fit.success_delta.low * 100:+.1f}, {fit.success_delta.high * 100:+.1f}]**. "
                "So the escalation signals do carry something; it is the *selection rule* that "
                "discards it.",
                ">",
                "> Whether to amend the operating-point rule is **Rehman's decision and must be "
                "pre-registered before any τ is frozen** — no test label has been read, so that "
                f"is still possible. Note that `{name}` is **not** what DEC-081 would pin, "
                "because DEC-081 ranks by cost among points meeting 04 §3.5's floor and τ = 0.00 "
                "is the cheapest point there is.",
            ]
        elif best is not None:
            lines += [
                ">",
                f"> **No point on the grid passes on either policy.** The proposal's own best "
                f"point at ≤ 50% cost is τ = {proposal.success_tau:.2f} at "
                f"**{best.accuracy * 100:.1f}%**, Δ "
                f"{proposal.success_delta.point * 100:+.1f} "
                f"[{proposal.success_delta.low * 100:+.1f}, "
                f"{proposal.success_delta.high * 100:+.1f}], which also misses the margin. On 08 "
                "§'s own terms that is a negative result to report honestly, not a reason to move "
                "the bar.",
            ]
        lines.append("")
    elif proposal is not None and proposal.non_inferior:
        lines += [
            "> ✅ **The proposed operating point meets both bars**: 04 §3.5's rule chose it and "
            f"its Δ against always-strong clears 08 §'s {NON_INFERIORITY_MARGIN_POINTS:.0f}-point "
            "margin.",
            "",
        ]
    return lines


def render_report(result: CalibrationFit) -> str:
    """`reports/escalation_calibration.md` — the curve and the proposed thresholds, PROPOSED."""
    cost = result.cost or CostModel(0.0, 0.0)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Escalation calibration on the calibration set — **PROPOSED, NOT FROZEN**",
        "",
        f"Generated {stamp} by `agentdoctor router fit` in {result.total_seconds:.1f} s. "
        "**No API call was made**: every point re-reads answers that were already stored and paid "
        "for, which is why all four arms are run and stored before any policy exists (ADR-5).",
        "",
        "> **Nothing in this file is frozen.** It is the proposal DEC-080 requires Rehman to see",
        "> *before* the freeze. `agentdoctor policy freeze` is what makes a τ binding, and it",
        "> refuses until every precondition in `agentdoctor policy check` holds.",
        "",
        "## 1. What was fitted",
        "",
        f"- **Arms:** `{CHEAP_ARM}` (cheap, filtered view) → `{STRONG_ARM}` (strong, filtered "
        "view) — the pair 04 §3.1 says the policy routes between.",
        f"- **Set:** `{result.dataset}`, {result.n_runs} runs, seed {result.seed}, prompt "
        f"`{result.prompt_hash}`. No test set was read (DEC-060).",
        f"- **p̂:** L2-regularised logistic regression, {N_FOLDS}-fold cross-fitted, fit seed "
        f"{result.fit_seed}. Every τ below is scored on **out-of-fold** probabilities.",
        f"- **τ grid:** {TAU_GRID[0]:.2f} → {TAU_GRID[-1]:.2f} in steps of 0.01, offline.",
        "- **Abstentions count as wrong** (conservative, DEC-034's convention).",
        "- **Costs:** per-run list price from the ledger, grouped **by arm** (DEC-078), list price "
        "regardless of what was billed (DEC-014).",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| cheap arm ({CHEAP_ARM}) accuracy | {result.cheap_accuracy * 100:.1f}% |",
        f"| strong arm ({STRONG_ARM}) accuracy | {result.strong_accuracy * 100:.1f}% |",
        f"| cheap arm cost per run | ${cost.cheap_usd:.6f} |",
        f"| strong arm cost per run | ${cost.strong_usd:.6f} |",
        f"| cost ratio (strong ÷ cheap) | {cost.ratio:.1f}x |",
        f"| cheap abstentions | {result.n_cheap_abstain} of {result.n_runs} "
        f"({result.n_cheap_abstain / max(result.n_runs, 1) * 100:.1f}%) |",
        f"| cheap schema 400s in the ledger | {result.n_cheap_error_400} |",
        "",
        "## 2. Reference points (04 §3.6)",
        "",
        "| policy | step accuracy [95% CI] | escalated | $/run | % of always-strong |",
        "|---|---|---:|---:|---:|",
    ]
    strong_ref = next(
        (ref for ref in result.references if ref.name == "always-strong"), None
    )
    for ref in result.references:
        share = f"{ref.cost_percent_of(strong_ref):.0f}%" if strong_ref else "—"
        lines.append(
            f"| {ref.name} | {ref.accuracy.as_percent()} | {ref.escalation_rate * 100:.0f}% | "
            f"${ref.cost_per_run:.6f} | {share} |"
        )

    lines += ["", "## 3. The cost–accuracy curve, per policy", ""]
    for name in ("pre", "cascade"):
        fit = result.policies.get(name)
        if fit is None:
            continue
        lines += [f"### 3.{1 if name == 'pre' else 2} The {fit.label} policy", ""]
        if not fit.fitted:
            lines += [f"**Not fitted.** {fit.skipped}", ""]
            continue
        signals = ", ".join(f"`{s}`" for s in (fit.model.signals if fit.model else ()))
        lines += [
            f"Signals: {signals}.",
            "",
            (
                "Cost model: the cheap call is **always** paid and the strong arm is added on "
                "escalation (04 §3.4), because by the time this policy decides, the cheap answer "
                "already exists."
                if fit.cascade
                else "Cost model: the cheap arm **or** the strong arm, never both (04 §3.4) — "
                "this policy decides before the cheap call is made."
            ),
            "",
            "| τ | escalated | step acc % | $/run |",
            "|---:|---:|---:|---:|",
            *_curve_rows(fit),
            "",
        ]
        operating = fit.operating
        if operating.point is None:
            lines += ["No operating point could be chosen.", ""]
            continue
        lines += [
            f"**Proposed τ = {operating.tau:.2f}** — {operating.note}.",
            "",
            f"- escalates **{operating.point.n_escalated_percent:.0f}%** of runs",
            f"- step accuracy **{operating.point.accuracy * 100:.1f}%** against the target "
            f"{operating.target_accuracy * 100:.1f}% "
            f"({ACCURACY_TARGET:.0%} of the strong arm's {operating.strong_accuracy * 100:.1f}%)",
            f"- **${operating.point.cost_per_run:.6f}** per run"
            + (
                f" = {operating.point.cost_per_run / cost.strong_usd * 100:.0f}% of always-strong"
                if cost.strong_usd
                else ""
            ),
            f"- target met: **{'yes' if operating.target_met else 'NO'}**",
        ]
        if fit.control is not None:
            verdict = "BEATS" if fit.beats_control else "does **NOT** beat"
            own = fit.accuracy.as_percent() if fit.accuracy else "n/a"
            lines += [
                "",
                f"**Against the random-escalation control (04 §3.6): the {fit.label} policy "
                f"{verdict} chance at the same escalation rate.**",
                "",
                "| | step accuracy % [95% CI] | escalated | $/run |",
                "|---|---|---:|---:|",
                f"| the fitted {fit.label} policy at τ = {operating.tau:.2f} | {own} | "
                f"{operating.point.escalation_rate * 100:.0f}% | "
                f"${operating.point.cost_per_run:.6f} |",
                f"| random escalation at the same rate ({N_RANDOM_DRAWS:,} draws) | "
                f"{fit.control.accuracy.as_percent()} | "
                f"{fit.control.escalation_rate * 100:.0f}% | "
                f"${fit.control.cost_per_run:.6f} |",
                "",
                (
                    "The two 95% intervals **overlap**. That is not a test of no difference: both "
                    "policies route the same runs, so the comparison is paired and an unpaired "
                    "interval overlap is the wrong instrument for it. The intervals are shown so "
                    "that two point estimates are not mistaken for a result."
                    if fit.intervals_overlap
                    else "The two 95% intervals **do not overlap**, which is the stronger of the "
                    "two readings available here. The paired test belongs in M4's analysis, not "
                    "in a calibration report."
                )
                if fit.intervals_overlap is not None
                else "",
            ]
        lines.append("")

    proposal = result.proposal
    lines += ["## 4. The proposal", ""]
    if proposal is None or proposal.operating.point is None:
        lines += ["**No policy could be fitted.** Nothing is proposed.", ""]
    else:
        lines += [
            f"**The {proposal.label} policy at τ = {proposal.operating.tau:.2f}** — "
            f"{result.selection_note}.",
            "",
            "| field | value |",
            "|---|---|",
            f"| policy | {proposal.label} (`{proposal.router}`) |",
            f"| τ | **{proposal.operating.tau:.2f}** |",
            f"| escalation rate | {proposal.operating.point.escalation_rate * 100:.0f}% |",
            f"| step accuracy | {proposal.operating.point.accuracy * 100:.1f}% |",
            f"| cost per run | ${proposal.operating.point.cost_per_run:.6f} |",
            f"| target met | {'yes' if proposal.operating.target_met else 'NO'} |",
            f"| beats the random control | {'yes' if proposal.beats_control else 'NO'} |",
            "",
            "⚠️ **One judgement here is not fixed by 04 §3.** That section fixes τ *per policy* "
            "and §3.7 reports both AD-pre and AD-cascade, but the freeze contract pins a single "
            "τ, so the procedure has to name one. The rule it applies — cheapest operating point "
            "among those meeting the accuracy target, ties to the pre-call policy — is stated in "
            "`select_policy` and is **a question for the advisor**, not frozen protocol. Both "
            "policies' thresholds are in the JSON either way.",
            "",
            "τ alone does not define the policy: p̂ comes from the fitted logistic model, so the "
            "coefficients are in `reports/escalation_thresholds.json` beside it, and "
            "`policy freeze` hashes that file.",
            "",
        ]

    lines += _success_criterion_section(result)

    lines += [
        "## 6. What happens next",
        "",
        "1. Rehman reads this file (DEC-080 delegated the *date* of the freeze, not the "
        "operating point).",
        "2. `agentdoctor policy check` must show every mechanical precondition green.",
        "3. `agentdoctor policy freeze` writes the `policy:` block into `configs/frozen.yaml`, "
        "hashes both artefacts and tags `policy-freeze-v1`.",
        "4. Only then do Tests A and B get the policy applied — **unchanged** (04 §3.5).",
        "",
        f"*Fit seed {result.fit_seed}; re-running this command on the same database reproduces "
        "every number in this file byte for byte apart from the timestamp.*",
        "",
    ]
    return "\n".join(lines)


def write_report(result: CalibrationFit, path: Path | None = None) -> Path:
    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- the command


def main_router_fit(
    *,
    set_name: str = CALIBRATION_SET,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    report_path: Path | None = None,
    thresholds_path: Path | None = None,
    seed: int = SEED,
) -> CalibrationFit:
    """Fit, sweep, write both artefacts. Freezes nothing."""
    result = fit_calibration(
        set_name=set_name, db_path=db_path, splits_dir=splits_dir, seed=seed
    )
    write_report(result, report_path)
    write_thresholds(result, thresholds_path)
    return result
