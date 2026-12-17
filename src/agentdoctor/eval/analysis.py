"""The pre-registered analysis plan: 03 §8.1 statistics and 04 §6.6 tables T1–T6.

**Written before the test results exist, which is the whole point.** Every choice here — the
resample count, the seed, the test, the correction, the non-inferiority margin, the comparison
family — is copied from a spec that was frozen before any test-set answer was stored, so the
analysis cannot be tuned to the numbers it produces.

What is fixed, and where it comes from:

* **Accuracy and cost CIs** — 95% percentile bootstrap, 10,000 resamples of **runs** (03 §8.1,
  DEC-025). `eval.metrics.bootstrap_ci` already does this and is reused unchanged.
* **Paired comparisons** — exact McNemar on step-exact correctness **plus** a bootstrap CI of the
  accuracy difference (03 §8.1). Paired means the two systems are resampled with the *same* run
  indices; resampling them independently would inflate the interval and is the usual way this is
  got wrong.
* **Many comparisons** — Holm across the pre-declared family: each AgentDoctor variant against
  **B2b (A2, strong-only)** and against **B2a (A1, cheap-only)** (03 §8.1). The family is declared
  by `comparison_family`, not chosen after seeing p-values.
* **Non-inferiority** — margin **−5 points** on step-exact accuracy (04 §3.7). The verdict is read
  off the **lower bound** of the 95% CI of (router − strong), never off a large p-value: 03 §8.1
  states in as many words that "no significant difference is not the same as equal".
* **Success criterion** (§1.2 of the paper draft, fixed before the test data): ≥ 90% of the strong
  model's step accuracy at ≤ 50% of its cost, with the CI lower bound above −5 points.
* **Reference routers** — oracle escalates exactly when the cheap arm is wrong; the random control
  escalates a random share matched to the router's own rate, averaged over **1,000 draws**
  (04 §3.6). A router that does not beat random-at-the-same-rate has added nothing.

Nothing in this module reads a label from a test set on its own: it takes `Prediction` rows the
caller supplies. `agentdoctor analysis --dry` reports which inputs exist without computing
anything, so M4 can be rehearsed while DEC-060 still holds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from agentdoctor.eval.metrics import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    Interval,
    Prediction,
    bootstrap_ci,
)
from agentdoctor.logging_setup import get_logger

log = get_logger("eval.analysis")

#: 04 §3.7 / 03 §8.1. In accuracy *points*, i.e. −0.05 on a 0–1 scale.
NON_INFERIORITY_MARGIN_POINTS = -5.0

#: Paper §1.2, fixed before the test data was seen.
MIN_ACCURACY_RATIO = 0.90
MAX_COST_RATIO = 0.50

#: 04 §3.6: the random control is averaged over this many draws.
RANDOM_ROUTER_DRAWS = 1_000

#: 03 §8.1: the pre-declared comparison family. Every AgentDoctor variant against strong-only and
#: against cheap-only — declared here, before any p-value exists.
BASELINE_SYSTEMS = ("B2b (A2)", "B2a (A1)")
AD_VARIANTS = ("AD-pre", "AD-cascade")


# --------------------------------------------------------------------------- paired comparisons


def _correct_vector(predictions: Sequence[Prediction], tolerance: int = 0) -> np.ndarray:
    return np.asarray(
        [1.0 if p.step_correct(tolerance) else 0.0 for p in predictions], dtype=np.float64
    )


def _aligned(
    a: Sequence[Prediction], b: Sequence[Prediction]
) -> tuple[list[Prediction], list[Prediction]]:
    """The two systems' rows for the runs they have in common, in one order.

    A paired test on rows that are not actually paired is the failure this prevents. Runs only one
    system answered are dropped and counted, never silently treated as wrong: an unanswered run and
    a wrong answer are different things.
    """
    by_run_b = {p.run_id: p for p in b}
    shared = [p for p in a if p.run_id in by_run_b]
    return shared, [by_run_b[p.run_id] for p in shared]


@dataclass(frozen=True)
class McNemarResult:
    """Exact McNemar on step-exact correctness (03 §8.1)."""

    n_pairs: int
    b: int  # a right, b wrong
    c: int  # a wrong, b right
    p_value: float

    @property
    def discordant(self) -> int:
        return self.b + self.c

    def __str__(self) -> str:
        return f"b={self.b} c={self.c} p={self.p_value:.4f} (n={self.n_pairs})"


def exact_mcnemar(
    a: Sequence[Prediction], b: Sequence[Prediction], *, tolerance: int = 0
) -> McNemarResult:
    """Exact (binomial) McNemar test, two-sided, via statsmodels (06 §2).

    With no discordant pairs the p-value is 1.0 by definition — the two systems agreed on every
    run, which is evidence of nothing either way.
    """
    from statsmodels.stats.contingency_tables import mcnemar

    rows_a, rows_b = _aligned(a, b)
    ca, cb = _correct_vector(rows_a, tolerance), _correct_vector(rows_b, tolerance)
    n_b = int(np.sum((ca == 1) & (cb == 0)))
    n_c = int(np.sum((ca == 0) & (cb == 1)))
    if n_b + n_c == 0:
        return McNemarResult(n_pairs=len(rows_a), b=0, c=0, p_value=1.0)
    table = [
        [int(np.sum((ca == 1) & (cb == 1))), n_b],
        [n_c, int(np.sum((ca == 0) & (cb == 0)))],
    ]
    result = mcnemar(table, exact=True)
    return McNemarResult(
        n_pairs=len(rows_a), b=n_b, c=n_c, p_value=float(result.pvalue)
    )


def paired_bootstrap_difference(
    a: Sequence[Prediction],
    b: Sequence[Prediction],
    *,
    tolerance: int = 0,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Interval:
    """95% bootstrap CI of (accuracy of `a` − accuracy of `b`), resampling runs **in pairs**.

    The pairing is the point: both systems answered the same runs, so each resample must take the
    same run indices for both. Resampling independently would widen the interval and quietly make
    every comparison look inconclusive.
    """
    rows_a, rows_b = _aligned(a, b)
    diff = _correct_vector(rows_a, tolerance) - _correct_vector(rows_b, tolerance)
    return bootstrap_ci(diff, resamples=resamples, seed=seed, alpha=alpha)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, order preserved, each capped at 1.0 and monotone.

    Implemented here rather than imported so the family is explicit in one place and the
    adjustment cannot silently change with a library upgrade (06 pins statsmodels, but this is
    eight lines and the spec names the method).
    """
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * p_values[idx]
        running = max(running, value)  # step-down: never decrease
        adjusted[idx] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------- non-inferiority


@dataclass(frozen=True)
class NonInferiority:
    """04 §3.7's headline verdict for one variant against strong-only."""

    system: str
    reference: str
    accuracy: Interval
    reference_accuracy: Interval
    difference: Interval
    cost_ratio: float
    accuracy_ratio: float
    mcnemar: McNemarResult
    margin_points: float = NON_INFERIORITY_MARGIN_POINTS

    @property
    def difference_points(self) -> float:
        return self.difference.point * 100.0

    @property
    def lower_bound_points(self) -> float:
        return self.difference.low * 100.0

    @property
    def non_inferior(self) -> bool:
        """The CI lower bound clears the −5 point margin. Not "p was large"."""
        return self.lower_bound_points > self.margin_points

    @property
    def meets_success_criterion(self) -> bool:
        """The paper's pre-registered criterion: accuracy ≥ 90%, cost ≤ 50%, and non-inferior."""
        return (
            self.non_inferior
            and self.accuracy_ratio >= MIN_ACCURACY_RATIO
            and self.cost_ratio <= MAX_COST_RATIO
        )

    def verdict(self) -> str:
        if self.meets_success_criterion:
            return "PASS"
        return "FAIL (non-inferior)" if self.non_inferior else "FAIL"


def non_inferiority(
    system: Sequence[Prediction],
    reference: Sequence[Prediction],
    *,
    system_cost: Sequence[float],
    reference_cost: Sequence[float],
    name: str = "AD",
    reference_name: str = "B2b (A2)",
    tolerance: int = 0,
    seed: int = BOOTSTRAP_SEED,
) -> NonInferiority:
    """The pre-registered test of one variant against strong-only."""
    rows_a, rows_b = _aligned(system, reference)
    acc_a = bootstrap_ci(_correct_vector(rows_a, tolerance), seed=seed)
    acc_b = bootstrap_ci(_correct_vector(rows_b, tolerance), seed=seed)
    mean_cost_a = float(np.mean(system_cost)) if len(system_cost) else 0.0
    mean_cost_b = float(np.mean(reference_cost)) if len(reference_cost) else 0.0
    return NonInferiority(
        system=name,
        reference=reference_name,
        accuracy=acc_a,
        reference_accuracy=acc_b,
        difference=paired_bootstrap_difference(
            system, reference, tolerance=tolerance, seed=seed
        ),
        cost_ratio=(mean_cost_a / mean_cost_b) if mean_cost_b else float("inf"),
        accuracy_ratio=(acc_a.point / acc_b.point) if acc_b.point else float("inf"),
        mcnemar=exact_mcnemar(system, reference, tolerance=tolerance),
    )


def comparison_family(
    variants: dict[str, Sequence[Prediction]],
    baselines: dict[str, Sequence[Prediction]],
    *,
    tolerance: int = 0,
) -> list[tuple[str, str, McNemarResult, float]]:
    """Every pre-declared comparison with its Holm-adjusted p-value (03 §8.1).

    The family is *each* AgentDoctor variant against *each* of strong-only and cheap-only. It is
    built from the declared dictionaries, so adding a comparison after seeing the results means
    changing the inputs, which is visible in a diff.
    """
    pairs = [
        (variant, baseline)
        for variant in variants
        for baseline in baselines
    ]
    tests = [
        exact_mcnemar(variants[v], baselines[b], tolerance=tolerance) for v, b in pairs
    ]
    adjusted = holm([t.p_value for t in tests])
    return [
        (v, b, test, p) for (v, b), test, p in zip(pairs, tests, adjusted, strict=True)
    ]


# --------------------------------------------------------------------------- routers


@dataclass(frozen=True)
class RouterOutcome:
    """One router's accuracy, escalation rate and cost on one set."""

    name: str
    accuracy: Interval
    escalation_rate: float
    cost_per_run: Interval
    n_runs: int


def _route(
    cheap: Sequence[Prediction],
    strong: Sequence[Prediction],
    escalate: Sequence[bool],
    *,
    cheap_cost: Sequence[float],
    strong_cost: Sequence[float],
    tolerance: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-run (correct, cost) after routing. Escalated runs pay **both** arms (04 §3.6).

    Paying for both is not a pessimistic choice; it is what a cascade actually costs. The cheap
    call has already happened by the time the router decides to escalate.
    """
    correct = np.where(
        np.asarray(escalate),
        _correct_vector(strong, tolerance),
        _correct_vector(cheap, tolerance),
    )
    cost = np.asarray(cheap_cost, dtype=np.float64) + np.where(
        np.asarray(escalate), np.asarray(strong_cost, dtype=np.float64), 0.0
    )
    return correct, cost


def route(
    cheap: Sequence[Prediction],
    strong: Sequence[Prediction],
    escalate: Sequence[bool],
    *,
    cheap_cost: Sequence[float],
    strong_cost: Sequence[float],
    name: str = "router",
    tolerance: int = 0,
    seed: int = BOOTSTRAP_SEED,
) -> RouterOutcome:
    """Apply an escalation decision per run and score the result."""
    correct, cost = _route(
        cheap,
        strong,
        escalate,
        cheap_cost=cheap_cost,
        strong_cost=strong_cost,
        tolerance=tolerance,
    )
    return RouterOutcome(
        name=name,
        accuracy=bootstrap_ci(correct, seed=seed),
        escalation_rate=float(np.mean(np.asarray(escalate, dtype=np.float64))),
        cost_per_run=bootstrap_ci(cost, seed=seed),
        n_runs=len(correct),
    )


def oracle_escalation(
    cheap: Sequence[Prediction], *, tolerance: int = 0
) -> list[bool]:
    """04 §3.6: escalate exactly when the cheap arm is wrong. The upper bound."""
    return [not p.step_correct(tolerance) for p in cheap]


def random_router(
    cheap: Sequence[Prediction],
    strong: Sequence[Prediction],
    *,
    rate: float,
    cheap_cost: Sequence[float],
    strong_cost: Sequence[float],
    draws: int = RANDOM_ROUTER_DRAWS,
    tolerance: int = 0,
    seed: int = BOOTSTRAP_SEED,
) -> RouterOutcome:
    """Escalate a random share of runs at the router's own rate, averaged over `draws` (04 §3.6).

    The CI is over the **draws**, not over runs: this control answers "what would chance give at
    this escalation rate", and its spread is the spread of chance.
    """
    rng = np.random.default_rng(seed)
    n = len(cheap)
    k = int(round(rate * n))
    accuracies = np.empty(draws, dtype=np.float64)
    costs = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        escalate = np.zeros(n, dtype=bool)
        if k > 0:
            escalate[rng.choice(n, size=k, replace=False)] = True
        correct, cost = _route(
            cheap,
            strong,
            escalate.tolist(),
            cheap_cost=cheap_cost,
            strong_cost=strong_cost,
            tolerance=tolerance,
        )
        accuracies[draw] = correct.mean()
        costs[draw] = cost.mean()
    return RouterOutcome(
        name=f"Random@{rate:.0%}",
        accuracy=Interval(
            point=float(accuracies.mean()),
            low=float(np.quantile(accuracies, 0.025)),
            high=float(np.quantile(accuracies, 0.975)),
            n=draws,
        ),
        escalation_rate=k / n if n else 0.0,
        cost_per_run=Interval(
            point=float(costs.mean()),
            low=float(np.quantile(costs, 0.025)),
            high=float(np.quantile(costs, 0.975)),
            n=draws,
        ),
        n_runs=n,
    )


def beats_random(router: RouterOutcome, control: RouterOutcome) -> bool:
    """Does the router clear the random control at the same rate? (04 §3.6.)

    The test is whether the router's point estimate sits above the control's **upper** 95% bound.
    Overlapping intervals are reported as "no evidence that the signals work" — which is what the
    router-fit headroom analysis already had to say at n = 100.
    """
    return router.accuracy.point > control.accuracy.high


# --------------------------------------------------------------------------- cost–accuracy curve


@dataclass(frozen=True)
class CurvePoint:
    """One system on the cost–accuracy plane (04 §3.7 / F1)."""

    system: str
    accuracy: Interval
    cost_per_run: Interval
    escalation_rate: float | None = None

    def row(self) -> str:
        rate = "—" if self.escalation_rate is None else f"{self.escalation_rate:.0%}"
        return (
            f"| {self.system} | {self.accuracy.as_percent()} | "
            f"${self.cost_per_run.point:.6f} "
            f"[{self.cost_per_run.low:.6f}, {self.cost_per_run.high:.6f}] | {rate} |"
        )


def curve_point(
    predictions: Sequence[Prediction],
    costs: Sequence[float],
    *,
    system: str,
    tolerance: int = 0,
    escalation_rate: float | None = None,
    seed: int = BOOTSTRAP_SEED,
) -> CurvePoint:
    """One point of F1, with bootstrap CIs on both axes (03 §8.1 bootstraps cost the same way)."""
    return CurvePoint(
        system=system,
        accuracy=bootstrap_ci(_correct_vector(predictions, tolerance), seed=seed),
        cost_per_run=bootstrap_ci(costs, seed=seed),
        escalation_rate=escalation_rate,
    )


def cost_accuracy_curve(points: Sequence[CurvePoint]) -> list[CurvePoint]:
    """F1's points, ordered by cost. Pareto membership is marked by `pareto_front`."""
    return sorted(points, key=lambda p: p.cost_per_run.point)


def pareto_front(points: Sequence[CurvePoint]) -> list[str]:
    """The systems no other system beats on **both** cost and accuracy."""
    front: list[str] = []
    for point in points:
        dominated = any(
            other.cost_per_run.point <= point.cost_per_run.point
            and other.accuracy.point >= point.accuracy.point
            and other.system != point.system
            and (
                other.cost_per_run.point < point.cost_per_run.point
                or other.accuracy.point > point.accuracy.point
            )
            for other in points
        )
        if not dominated:
            front.append(point.system)
    return front


# --------------------------------------------------------------------------- tables T1–T6


@dataclass
class TableInputs:
    """Whatever the caller has. Missing pieces are reported, never guessed."""

    datasets: dict[str, dict[str, float]] = field(default_factory=dict)
    scorer_rows: dict[str, dict[str, Interval]] = field(default_factory=dict)
    systems: dict[str, Sequence[Prediction]] = field(default_factory=dict)
    costs: dict[str, Sequence[float]] = field(default_factory=dict)
    headline: list[NonInferiority] = field(default_factory=list)
    ablations: dict[str, tuple[Interval, Interval]] = field(default_factory=dict)
    shift: dict[str, Interval] = field(default_factory=dict)


def _placeholder(table: str, why: str) -> list[str]:
    return [f"**{table}: PLACEHOLDER** — {why}", ""]


def table_t1(inputs: TableInputs) -> list[str]:
    """T1 — Datasets (04 §6.6)."""
    if not inputs.datasets:
        return _placeholder("T1", "no dataset summary supplied")
    columns = ["#runs", "multi-agent %", "median steps", "median tokens", "label position"]
    lines = ["| dataset | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for name, row in inputs.datasets.items():
        cells = " | ".join(f"{row.get(column, float('nan')):g}" for column in columns)
        lines.append(f"| {name} | {cells} |")
    return [*lines, ""]


def table_t2(inputs: TableInputs) -> list[str]:
    """T2 — Scorer (RQ1): recall@k with CIs per set (04 §6.6)."""
    if not inputs.scorer_rows:
        return _placeholder("T2", "no scorer metrics supplied")
    keys = sorted({k for row in inputs.scorer_rows.values() for k in row})
    lines = ["| row | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, row in inputs.scorer_rows.items():
        cells = [row[k].as_percent() if k in row else "—" for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def table_t3(inputs: TableInputs, *, tolerance: int = 0) -> list[str]:
    """T3 — Main results (RQ2): accuracy and cost per system (04 §6.6)."""
    if not inputs.systems:
        return _placeholder("T3", "no system predictions supplied")
    lines = [
        "| system | step acc | step ±1 | agent acc | $/run |",
        "|---|---|---|---|---|",
    ]
    for name, rows in inputs.systems.items():
        costs = inputs.costs.get(name, [])
        step = bootstrap_ci(_correct_vector(rows, tolerance))
        step1 = bootstrap_ci(_correct_vector(rows, 1))
        agent_rows = [p for p in rows if p.is_multi_agent]
        agent = (
            bootstrap_ci([1.0 if p.agent_correct() else 0.0 for p in agent_rows])
            if agent_rows
            else None
        )
        cost = bootstrap_ci(costs) if len(costs) else None
        lines.append(
            f"| {name} | {step.as_percent()} | {step1.as_percent()} | "
            f"{agent.as_percent() if agent else '—'} | "
            f"{f'${cost.point:.6f}' if cost else '—'} |"
        )
    return [*lines, ""]


def table_t4(inputs: TableInputs) -> list[str]:
    """T4 — Headline: cost %, Δ accuracy with CI, McNemar p, non-inferior? (04 §6.6)."""
    if not inputs.headline:
        return _placeholder("T4", "no non-inferiority results supplied")
    lines = [
        "| variant | vs | cost as % of reference | Δ step acc (points) [95% CI] "
        "| McNemar p | non-inferior? | criterion |",
        "|---|---|---:|---|---:|---|---|",
    ]
    for item in inputs.headline:
        lines.append(
            f"| {item.system} | {item.reference} | {item.cost_ratio * 100:.1f}% | "
            f"{item.difference_points:+.1f} [{item.lower_bound_points:+.1f}, "
            f"{item.difference.high * 100:+.1f}] | {item.mcnemar.p_value:.4f} | "
            f"{'yes' if item.non_inferior else 'no'} | {item.verdict()} |"
        )
    return [*lines, ""]


def table_t5(inputs: TableInputs) -> list[str]:
    """T5 — Ablations: step accuracy and $/run (04 §6.6)."""
    if not inputs.ablations:
        return _placeholder("T5", "no ablations supplied")
    lines = ["| ablation | step acc | $/run |", "|---|---|---|"]
    for name, (accuracy, cost) in inputs.ablations.items():
        lines.append(f"| {name} | {accuracy.as_percent()} | ${cost.point:.6f} |")
    return [*lines, ""]


def table_t6(inputs: TableInputs) -> list[str]:
    """T6 — Shift analysis (04 §6.6)."""
    if not inputs.shift:
        return _placeholder("T6", "no shift analysis supplied")
    lines = ["| measure | value |", "|---|---|"]
    for name, interval in inputs.shift.items():
        lines.append(f"| {name} | {interval.as_percent()} |")
    return [*lines, ""]


TABLES: dict[str, Callable[[TableInputs], list[str]]] = {
    "T1": table_t1,
    "T2": table_t2,
    "T3": table_t3,
    "T4": table_t4,
    "T5": table_t5,
    "T6": table_t6,
}


def render_tables(inputs: TableInputs) -> str:
    """T1–T6 in order, each either filled or an explicit placeholder."""
    lines: list[str] = []
    for name, builder in TABLES.items():
        lines.append(f"### {name}")
        lines.append("")
        lines += builder(inputs)
    return "\n".join(lines)
