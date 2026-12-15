"""The offline τ sweep and the cost-accuracy curve (04 §3.4-3.5, §3.7).

τ runs 0 to 1 in steps of 0.01, offline, with no API call: every point reuses the stored cheap and
strong answers, which is the whole reason all four arms are run and stored before any router
exists (ADR-5).

The two cost models are **not** interchangeable and 04 §3.4 fixes both:

* **pre-router** — `cost(cheap)` when it keeps the cheap answer, `cost(strong)` when it escalates;
  the cheap call is skipped on escalated runs.
* **cascade** — `cost(cheap)` always, **plus** `cost(strong)` when it escalates, because the cheap
  call has already been made.

Costs are per-run list prices from the ledger (DEC-014: list price regardless of what was billed,
so a free tier cannot flatter the curve).

**No τ is frozen here.** `choose_operating_point` returns a candidate and says whether the rule's
target was met; writing one into `configs/frozen.yaml` is the 7 Feb gate and Rehman's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TAU_STEP = 0.01
TAU_GRID: tuple[float, ...] = tuple(round(i * TAU_STEP, 2) for i in range(101))
ACCURACY_TARGET = 0.90  # of the strong arm's accuracy on the same set


@dataclass(frozen=True)
class CostModel:
    """Per-run list price of each arm on one set, read from the ledger."""

    cheap_usd: float
    strong_usd: float

    @property
    def ratio(self) -> float:
        """How many cheap calls one strong call buys."""
        return self.strong_usd / self.cheap_usd if self.cheap_usd else math.inf


@dataclass(frozen=True)
class CurvePoint:
    """One τ: what it escalates, what it gets right, what it costs."""

    tau: float
    escalation_rate: float
    accuracy: float
    cost_per_run: float

    @property
    def n_escalated_percent(self) -> float:
        return self.escalation_rate * 100


def route(
    probability: np.ndarray,
    tau: float,
    *,
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cost: CostModel,
    cascade: bool,
) -> CurvePoint:
    """Apply the rule `escalate iff p̂ < τ` at one τ and price the result.

    `τ = 0` escalates nothing (no probability is below 0) and `τ > 1` escalates everything, so the
    grid spans always-cheap to always-strong by construction rather than by special-casing.
    """
    probability = np.asarray(probability, dtype=np.float64)
    escalate = probability < tau
    n = len(probability)
    if n == 0:
        return CurvePoint(tau=tau, escalation_rate=0.0, accuracy=0.0, cost_per_run=0.0)

    correct = np.where(escalate, strong_correct, cheap_correct)
    per_run_cost = (
        cost.cheap_usd + np.where(escalate, cost.strong_usd, 0.0)
        if cascade
        else np.where(escalate, cost.strong_usd, cost.cheap_usd)
    )
    return CurvePoint(
        tau=tau,
        escalation_rate=float(escalate.mean()),
        accuracy=float(np.asarray(correct, dtype=np.float64).mean()),
        cost_per_run=float(np.asarray(per_run_cost, dtype=np.float64).mean()),
    )


def sweep_tau(
    probability: np.ndarray,
    *,
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cost: CostModel,
    cascade: bool,
    grid: tuple[float, ...] = TAU_GRID,
) -> list[CurvePoint]:
    """The whole curve: one `CurvePoint` per τ in the grid."""
    return [
        route(
            probability,
            tau,
            cheap_correct=cheap_correct,
            strong_correct=strong_correct,
            cost=cost,
            cascade=cascade,
        )
        for tau in grid
    ]


@dataclass
class OperatingPoint:
    """04 §3.5's rule, applied: the cheapest τ that keeps 90% of the strong arm's accuracy."""

    tau: float | None = None
    point: CurvePoint | None = None
    target_accuracy: float = 0.0
    strong_accuracy: float = 0.0
    target_met: bool = False
    fallback_used: bool = False
    note: str = ""

    @property
    def found(self) -> bool:
        return self.point is not None


def choose_operating_point(
    curve: list[CurvePoint],
    *,
    strong_accuracy: float,
    target: float = ACCURACY_TARGET,
) -> OperatingPoint:
    """Smallest-cost τ with accuracy >= `target` x the strong arm's accuracy.

    If no τ clears the bar, 04 §3.5's own fallback applies — the τ maximising
    accuracy / cost-ratio — and `target_met` is False so the report has to say the target was
    missed rather than quietly presenting the fallback as the operating point.
    """
    result = OperatingPoint(
        strong_accuracy=strong_accuracy, target_accuracy=target * strong_accuracy
    )
    if not curve:
        result.note = "empty curve"
        return result

    eligible = [point for point in curve if point.accuracy >= result.target_accuracy]
    if eligible:
        best = min(eligible, key=lambda point: (point.cost_per_run, point.tau))
        result.tau, result.point, result.target_met = best.tau, best, True
        result.note = (
            f"cheapest tau reaching {target:.0%} of the strong arm's accuracy "
            f"({result.target_accuracy:.1%})"
        )
        return result

    best = max(curve, key=lambda point: point.accuracy / max(point.cost_per_run, 1e-12))
    result.tau, result.point, result.fallback_used = best.tau, best, True
    result.note = (
        f"TARGET MISSED: no tau reaches {result.target_accuracy:.1%}; this is 04 section 3.5's "
        "fallback, the tau maximising accuracy per unit cost"
    )
    return result


# --------------------------------------------------------------------------- the curve function


@dataclass
class CostAccuracyCurve:
    """Accuracy against dollars, the thing G3 says no published paper reports."""

    name: str = ""
    dataset: str = ""
    points: list[CurvePoint] = field(default_factory=list)

    def pareto(self) -> list[CurvePoint]:
        """The points no other point beats on both axes.

        A τ that costs more *and* gets less right than another τ is never the right operating
        point, so the frontier is what a reader should be shown. Ties on cost keep the more
        accurate point.
        """
        best_accuracy = -1.0
        frontier: list[CurvePoint] = []
        for point in sorted(self.points, key=lambda item: (item.cost_per_run, -item.accuracy)):
            if point.accuracy > best_accuracy:
                frontier.append(point)
                best_accuracy = point.accuracy
        return frontier

    def at_cost_fraction(self, fraction: float, strong_cost: float) -> CurvePoint | None:
        """The most accurate point costing at most `fraction` of always-strong.

        This is the shape of the project's success criterion (08 §: >= 90% of strong accuracy at
        <= 50% of strong cost), so it is computed rather than eyeballed off a figure.
        """
        budget = fraction * strong_cost
        affordable = [point for point in self.points if point.cost_per_run <= budget]
        return max(affordable, key=lambda point: point.accuracy) if affordable else None


def cost_accuracy_curve(
    probability: np.ndarray,
    *,
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cost: CostModel,
    cascade: bool,
    name: str = "",
    dataset: str = "",
    grid: tuple[float, ...] = TAU_GRID,
) -> CostAccuracyCurve:
    """Build the cost-accuracy curve for one router on one set."""
    return CostAccuracyCurve(
        name=name,
        dataset=dataset,
        points=sweep_tau(
            probability,
            cheap_correct=cheap_correct,
            strong_correct=strong_correct,
            cost=cost,
            cascade=cascade,
            grid=grid,
        ),
    )
