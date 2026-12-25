"""The three tests of DEC-099, on the third dataset.

The module is split along one line and it is the important one:

* **Everything above `--- correctness ---` is LABEL-FREE.** Escalation decisions, the Test 3
  candidates and the cost model are all computed from predictions, signals and prices. None of it
  reads a label, so all of it can run on `third_test` while the labels are still sealed.
* **Everything below needs a correctness vector**, which on `third_test` exists only after
  `agentdoctor third open` has been run once.

That is not tidiness. DEC-060 was breached on 17 Dec by a query scoped wider than the writer beside
it, and the fix that lasts is not care — it is a module where the label-reading functions are the
ones you have to go and fetch.

**Test 1** applies `policy-freeze-v1` through the same `FrozenPolicy` object the M4 analysis uses,
so it is the same code path that produced the Test A and Test B numbers, not a re-implementation.
**Test 2** is DEC-093 §(h)'s early-warning rule at its two fixed limits. **Test 3** is DEC-099's
two candidates and its choice rule.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np

from agentdoctor.logging_setup import get_logger

log = get_logger("eval.third")

#: DEC-093 §(h). Fixed before this dataset existed and not re-chosen here.
EARLY_WARNING_HALF_COST = 0.370
EARLY_WARNING_BREAK_EVEN = 0.870

#: DEC-099's grid for candidate (b). Pre-registered; the code may not look outside it.
TAU_PRIME_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(21))

#: DEC-099's tie-break 1: within this many percentage points, candidate (a) wins.
TIE_BREAK_POINTS = 1.0

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42
CV_FOLDS = 5


# --------------------------------------------------------------- label-free: escalation


@dataclass
class Escalation:
    """One router's decision on every run of a set. Carries no accuracy and reads no label."""

    name: str
    run_ids: list[str]
    escalate: list[bool]
    detail: dict[str, object] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return float(np.mean(self.escalate)) if self.escalate else 0.0


def frozen_policy_escalation(data, *, policy_name: str = "cascade") -> Escalation:
    """Test 1: the frozen policy, applied and never refitted.

    Reuses `eval.m4.load_frozen_policy`, so `tau`, `cascade` and every coefficient come from the
    same two cross-checked files that produced Test A and Test B — `configs/frozen.yaml`'s
    `policy:` block and `reports/escalation_thresholds.json`.
    """
    from agentdoctor.eval.m4 import load_frozen_policy

    policy = load_frozen_policy(policy=policy_name)
    frame = data.signal_frame
    matrix = frame[list(policy.signals)].to_numpy(dtype=float) if policy.signals else None
    escalate = policy.escalate(matrix)
    return Escalation(
        name=f"Test 1: frozen policy ({policy_name}, tau={policy.tau:.2f})",
        run_ids=list(data.run_ids),
        escalate=list(escalate),
        detail={
            "tau": policy.tau,
            "cascade": policy.cascade,
            "signals": list(policy.signals),
            "refitted": False,
        },
    )


def disagreement_escalation(
    conn: sqlite3.Connection, run_ids: tuple[str, ...], *, cheap_system: str, second_system: str
) -> Escalation:
    """Test 3 candidate (a): escalate iff the two cheap models name a different step.

    Zero fitted parameters, which is the whole reason DEC-099's tie-break prefers it. An abstention
    on either side counts as a disagreement: a router that cannot get a second opinion has no
    grounds to trust the first, and treating a missing answer as agreement would be the one reading
    that quietly saves money.
    """
    placeholders = ",".join("?" * len(run_ids))
    answers: dict[str, dict[str, object]] = {}
    for system in (cheap_system, second_system):
        rows = conn.execute(
            f"SELECT run_id, step, abstain FROM predictions "  # noqa: S608
            f"WHERE system = ? AND COALESCE(seed, 0) = 0 AND run_id IN ({placeholders})",
            (system, *run_ids),
        ).fetchall()
        answers[system] = {
            str(r["run_id"]): (None if r["abstain"] else r["step"]) for r in rows
        }

    escalate, n_missing, n_abstain = [], 0, 0
    for run_id in run_ids:
        first = answers[cheap_system].get(run_id, "__missing__")
        second = answers[second_system].get(run_id, "__missing__")
        if first == "__missing__" or second == "__missing__":
            n_missing += 1
            escalate.append(True)
            continue
        if first is None or second is None:
            n_abstain += 1
            escalate.append(True)
            continue
        escalate.append(first != second)
    return Escalation(
        name=f"Test 3 (a): escalate iff {cheap_system} and {second_system} disagree",
        run_ids=list(run_ids),
        escalate=escalate,
        detail={
            "fitted_parameters": 0,
            "n_missing_answer": n_missing,
            "n_abstain": n_abstain,
            "second_system": second_system,
        },
    )


# --------------------------------------------------------------- label-free: cost


def cost_of_escalation(
    escalate: list[bool],
    *,
    cheap_usd: float,
    strong_usd: float,
    extra_per_run_usd: float = 0.0,
) -> float:
    """Mean cost per run of a routing decision.

    `extra_per_run_usd` is charged on **every** run, escalated or not. DEC-099 requires it for
    candidate (a): a disagreement needs both cheap answers, so the second model is paid for
    everywhere, and leaving it out of the cost column would make the candidate with an extra model
    call look like the cheap one.
    """
    if not escalate:
        return 0.0
    n = len(escalate)
    escalated = sum(1 for e in escalate if e)
    return (n * cheap_usd + escalated * strong_usd + n * extra_per_run_usd) / n


# --------------------------------------------------------------- correctness ---
#
# Nothing below this line runs on `third_test` until `agentdoctor third open` has been called once.


@dataclass
class RoutedResult:
    """A router scored against a correctness vector."""

    name: str
    rate: float
    accuracy: float
    delta: float
    delta_low: float
    delta_high: float
    cost_per_run: float
    n: int
    breakdown: dict[str, int] = field(default_factory=dict)
    detail: dict[str, object] = field(default_factory=dict)

    @property
    def beats_control(self) -> bool:
        """DEC-099 reads a CI containing zero as *underpowered*, never as "no effect"."""
        return self.delta_low > 0.0


def routed_accuracy(cheap: np.ndarray, strong: np.ndarray, escalate: np.ndarray) -> float:
    return float(np.where(escalate, strong, cheap).mean())


def delta_vs_random(cheap: np.ndarray, strong: np.ndarray, escalate: np.ndarray) -> float:
    """Router accuracy minus the EXPECTED accuracy of random escalation at the same rate.

    `= e * (mean gain inside the escalated set - mean gain overall)`, which is the identity
    DEC-099 records: the measure is exactly "does this router escalate the runs where escalation
    helps". The control's expectation is used rather than one sampled draw, so the comparison
    carries no simulation noise of its own.
    """
    if len(cheap) == 0:
        return 0.0
    rate = float(escalate.mean())
    gain = strong.astype(float) - cheap.astype(float)
    router = float(cheap.mean()) + float(gain[escalate].sum()) / len(cheap)
    control = float(cheap.mean()) + rate * float(gain.mean())
    return router - control


def group_bootstrap_ci(
    cheap: np.ndarray,
    strong: np.ndarray,
    escalate: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95% percentile CI for `delta`, resampling whole TASK GROUPS with replacement.

    Groups and not runs: two runs of the same tau2-bench scenario are not independent draws, and
    a run-level bootstrap would report an interval narrower than the data supports.
    """
    unique = np.unique(groups)
    members = [np.nonzero(groups == g)[0] for g in unique]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.integers(0, len(unique), size=len(unique))
        index = np.concatenate([members[p] for p in picked])
        draws[b] = delta_vs_random(cheap[index], strong[index], escalate[index])
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def failure_breakdown(
    cheap: np.ndarray,
    strong: np.ndarray,
    escalate: np.ndarray,
    *,
    cheap_steps: list[int | None] | None = None,
    strong_steps: list[int | None] | None = None,
) -> dict[str, int]:
    """DEC-099's four categories, plus the two extra figures it asks for.

    The four are mutually exclusive and cover every run, which is asserted rather than assumed -
    a breakdown whose parts do not sum to the whole is how a category quietly goes missing.
    """
    cheap_right = cheap.astype(bool)
    strong_right = strong.astype(bool)
    esc = escalate.astype(bool)

    out = {
        # --- DEC-099's four failure categories ------------------------------------------
        # Escalated and it did not help, because neither arm had it.
        "both_wrong": int((esc & ~cheap_right & ~strong_right).sum()),
        # Not escalated, and escalating would have fixed it. The expensive mistake.
        "missed_help": int((~esc & ~cheap_right & strong_right).sum()),
        # Escalated a run the cheap arm already had right, and the strong arm kept it right.
        "wasted_escalation": int((esc & cheap_right & strong_right).sum()),
        # Escalated a run the cheap arm had right and the strong arm got wrong.
        "made_worse": int((esc & cheap_right & ~strong_right).sum()),
        # --- and the cells that are not failures, named so the four above are visibly not
        # --- the whole table.
        #
        # `help_delivered` is the one the router exists for: escalated, cheap was wrong, strong
        # was right. It was missing from the first version of this function and a test caught it
        # (the categories covered 265 of 300 runs). Reporting only the four failure modes would
        # have been a breakdown with no success row in it - which reads as a worse router than
        # the data shows, and is just as wrong as the flattering direction.
        "help_delivered": int((esc & ~cheap_right & strong_right).sum()),
        "not_escalated_cheap_right": int((~esc & cheap_right).sum()),
        "not_escalated_both_wrong": int((~esc & ~cheap_right & ~strong_right).sum()),
        # --- the two extra figures DEC-099 asks for --------------------------------------
        "cheap_alone_right": int(cheap_right.sum()),
        "strong_alone_right": int(strong_right.sum()),
    }
    covered = (
        out["both_wrong"]
        + out["missed_help"]
        + out["wasted_escalation"]
        + out["made_worse"]
        + out["help_delivered"]
        + out["not_escalated_cheap_right"]
        + out["not_escalated_both_wrong"]
    )
    assert covered == len(cheap), f"breakdown covers {covered} of {len(cheap)} runs"

    if cheap_steps is not None and strong_steps is not None:
        both_wrong_same_step = sum(
            1
            for i in range(len(cheap))
            if not cheap_right[i]
            and not strong_right[i]
            and cheap_steps[i] is not None
            and cheap_steps[i] == strong_steps[i]
        )
        out["both_wrong_same_step"] = both_wrong_same_step
    return out


def score_escalation(
    escalation: Escalation,
    *,
    cheap: np.ndarray,
    strong: np.ndarray,
    groups: np.ndarray,
    cheap_usd: float,
    strong_usd: float,
    extra_per_run_usd: float = 0.0,
    cheap_steps: list[int | None] | None = None,
    strong_steps: list[int | None] | None = None,
) -> RoutedResult:
    """Score one router against a correctness vector. Needs labels; see the divider above."""
    esc = np.asarray(escalation.escalate, dtype=bool)
    delta = delta_vs_random(cheap, strong, esc)
    low, high = group_bootstrap_ci(cheap, strong, esc, groups)
    return RoutedResult(
        name=escalation.name,
        rate=float(esc.mean()),
        accuracy=routed_accuracy(cheap, strong, esc),
        delta=delta,
        delta_low=low,
        delta_high=high,
        cost_per_run=cost_of_escalation(
            escalation.escalate,
            cheap_usd=cheap_usd,
            strong_usd=strong_usd,
            extra_per_run_usd=extra_per_run_usd,
        ),
        n=len(cheap),
        breakdown=failure_breakdown(
            cheap, strong, esc, cheap_steps=cheap_steps, strong_steps=strong_steps
        ),
        detail=dict(escalation.detail),
    )


# --------------------------------------------------------------- Test 3 candidate (b)


def refit_policy_escalation(
    frame,
    *,
    cheap: np.ndarray,
    strong: np.ndarray,
    groups: np.ndarray,
    run_ids: list[str],
    signals: tuple[str, ...],
    folds: int = CV_FOLDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[Escalation, dict[str, object]]:
    """Test 3 candidate (b): a policy refitted on calibration, grouped cross-validation.

    **Target:** `y = 1 iff (cheap wrong AND strong right)` — "escalation actually helps". That is
    not the frozen policy's target of `P(cheap correct)`, and the difference is the point of the
    candidate: the frozen policy asks whether to trust the cheap answer, this one asks whether the
    strong answer would be better.

    **Grouped 5-fold cross-validation over task groups**, so no fold is scored by a model that saw
    another run of the same scenario. Every `p-hat` is out-of-fold, which is what makes the chosen
    `tau'` an honest operating point rather than a fitted one.

    This function may only be called on the CALIBRATION set: it reads labels in order to fit.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    target = ((cheap == 0) & (strong == 1)).astype(int)
    matrix = frame[list(signals)].to_numpy(dtype=float)

    oof = np.full(len(target), np.nan)
    if target.sum() == 0 or target.sum() == len(target):
        # Degenerate: nothing to learn. Reported rather than crashed on, because "escalation never
        # helped on calibration" is itself a finding about this dataset.
        log.warning(
            "candidate (b): the target is constant (%d of %d positive); no model can be fitted",
            int(target.sum()),
            len(target),
            extra={"event": "third_b_degenerate"},
        )
        oof = np.zeros(len(target))
    else:
        splitter = GroupKFold(n_splits=min(folds, len(np.unique(groups))))
        for train_index, test_index in splitter.split(matrix, target, groups=groups):
            if len(np.unique(target[train_index])) < 2:
                oof[test_index] = float(target[train_index].mean())
                continue
            model = LogisticRegression(max_iter=1000, random_state=seed)
            model.fit(matrix[train_index], target[train_index])
            oof[test_index] = model.predict_proba(matrix[test_index])[:, 1]

    # tau' from the pre-registered grid: maximise out-of-fold delta, ties to the LARGER tau'
    # (less escalation, lower cost). Both halves of that rule are DEC-099's, fixed in advance.
    best: tuple[float, float] | None = None
    sweep: list[dict[str, float]] = []
    for tau_prime in TAU_PRIME_GRID:
        esc = oof > tau_prime
        delta = delta_vs_random(cheap, strong, esc)
        sweep.append({"tau_prime": tau_prime, "rate": float(esc.mean()), "delta": delta})
        if best is None or delta > best[1] or (delta == best[1] and tau_prime > best[0]):
            best = (tau_prime, delta)
    assert best is not None
    chosen_tau, _ = best

    escalation = Escalation(
        name=f"Test 3 (b): policy refitted on calibration (tau' = {chosen_tau:.2f})",
        run_ids=list(run_ids),
        escalate=[bool(p > chosen_tau) for p in oof],
        detail={
            "tau_prime": chosen_tau,
            "target": "cheap wrong AND strong right",
            "folds": int(min(folds, len(np.unique(groups)))),
            "grouped_cv": True,
            "out_of_fold": True,
            "n_positive": int(target.sum()),
            "signals": list(signals),
        },
    )
    return escalation, {"sweep": sweep, "oof": oof.tolist()}


def choose_test3(candidate_a: RoutedResult, candidate_b: RoutedResult) -> tuple[str, str]:
    """DEC-099's choice rule and both tie-breaks, applied mechanically.

    Returns `(winner, why)`. The rule was written before any of these numbers existed, which is
    the only reason it is worth anything.
    """
    gap_points = 100 * (candidate_a.delta - candidate_b.delta)
    if abs(gap_points) <= TIE_BREAK_POINTS:
        return (
            "a",
            f"tie-break 1: the two point estimates are {abs(gap_points):.2f} points apart, "
            f"within DEC-099's {TIE_BREAK_POINTS:.1f}-point band, so candidate (a) wins because "
            "it has zero fitted parameters and therefore nothing that can fail to transfer",
        )
    if candidate_a.delta > candidate_b.delta:
        return (
            "a",
            f"candidate (a) has the larger point estimate, by {gap_points:.2f} points",
        )
    return (
        "b",
        f"candidate (b) has the larger point estimate, by {-gap_points:.2f} points",
    )
