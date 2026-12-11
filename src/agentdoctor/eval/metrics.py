"""Metrics and bootstrap confidence intervals (04 §6.1, DEC-025; Milestone 1 task 9).

The rules that matter, fixed before any result exists (ADR-7):

* **Agent accuracy is computed on multi-agent runs only** — runs whose label agent is not null
  (03 §2). Single-agent runs have nothing to attribute, so including them would inflate it.
* **Step accuracy** is reported exact, within +-1 and within +-3.
* A run whose own label cannot be scored (`step_valid = 0`, DEC-053) counts as **wrong**, never
  dropped: dropping it would quietly flatter whichever system failed on it.
* An abstain or an invalid answer counts as **wrong** (DEC-034), and its rate is reported next to
  accuracy so the two are never confused.
* CIs are **bootstrap over runs, 10,000 resamples, seed 42**, so they are reproducible.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
STEP_TOLERANCES = (0, 1, 3)


@dataclass(frozen=True)
class Prediction:
    """One system's answer for one run, next to that run's truth."""

    run_id: str
    pred_step: int | None
    pred_agent: str | None
    true_step: int | None
    true_agent: str | None
    n_steps: int
    step_label_valid: bool = True
    abstain: bool = False

    @property
    def is_multi_agent(self) -> bool:
        return self.true_agent is not None

    @property
    def invalid(self) -> bool:
        """An answer outside 1..n is invalid (04 §4.1 point 3)."""
        if self.abstain or self.pred_step is None:
            return False
        return not 1 <= self.pred_step <= self.n_steps

    def step_correct(self, tolerance: int = 0) -> bool:
        if self.abstain or self.pred_step is None or self.invalid:
            return False
        if not self.step_label_valid or self.true_step is None:
            return False  # DEC-053: unscoreable label, so no system can be right
        return abs(self.pred_step - self.true_step) <= tolerance

    def agent_correct(self) -> bool:
        if self.abstain or self.pred_agent is None or self.true_agent is None:
            return False
        return self.pred_agent.casefold() == self.true_agent.casefold()


@dataclass(frozen=True)
class Interval:
    """A point estimate with a bootstrap 95% CI."""

    point: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        if self.n == 0:
            return "n/a"
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"

    def as_percent(self) -> str:
        if self.n == 0:
            return "n/a"
        return f"{self.point * 100:.1f} [{self.low * 100:.1f}, {self.high * 100:.1f}]"


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Interval:
    """Percentile bootstrap CI of the mean, resampling **runs** (DEC-025).

    Deterministic for a given seed. With one observation the CI collapses to the point estimate,
    which is honest: a single run carries no information about spread.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return Interval(point=float("nan"), low=float("nan"), high=float("nan"), n=0)

    point = float(array.mean())
    if array.size == 1:
        return Interval(point=point, low=point, high=point, n=1)

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    means = array[indices].mean(axis=1)
    low = float(np.quantile(means, alpha / 2))
    high = float(np.quantile(means, 1 - alpha / 2))
    return Interval(point=point, low=low, high=high, n=int(array.size))


@dataclass
class Metrics:
    """Everything task 9 reports for one system on one set."""

    system: str = ""
    dataset: str = ""
    n_runs: int = 0
    n_multi_agent: int = 0
    n_unscoreable_step: int = 0
    step: dict[int, Interval] = field(default_factory=dict)
    agent: Interval | None = None
    abstain_rate: Interval | None = None
    invalid_rate: Interval | None = None

    @property
    def step_exact(self) -> Interval | None:
        return self.step.get(0)


def evaluate(
    predictions: Sequence[Prediction],
    *,
    system: str = "",
    dataset: str = "",
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Metrics:
    """Compute every metric with its CI."""
    metrics = Metrics(
        system=system,
        dataset=dataset,
        n_runs=len(predictions),
        n_multi_agent=sum(1 for p in predictions if p.is_multi_agent),
        n_unscoreable_step=sum(1 for p in predictions if not p.step_label_valid),
    )
    if not predictions:
        return metrics

    for tolerance in STEP_TOLERANCES:
        hits = [float(p.step_correct(tolerance)) for p in predictions]
        metrics.step[tolerance] = bootstrap_ci(hits, resamples=resamples, seed=seed)

    multi = [p for p in predictions if p.is_multi_agent]
    metrics.agent = bootstrap_ci(
        [float(p.agent_correct()) for p in multi], resamples=resamples, seed=seed
    )

    metrics.abstain_rate = bootstrap_ci(
        [float(p.abstain) for p in predictions], resamples=resamples, seed=seed
    )
    metrics.invalid_rate = bootstrap_ci(
        [float(p.invalid) for p in predictions], resamples=resamples, seed=seed
    )
    return metrics


def mean_over_draws(
    draws: Sequence[Sequence[Prediction]],
    *,
    tolerance: int = 0,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> Interval:
    """Accuracy of a randomised system, averaged per run across draws (B0r).

    Averaging **within** each run first and bootstrapping over runs keeps the CI about the runs,
    which is what DEC-025 specifies; bootstrapping over all draws pooled would understate it.
    """
    if not draws:
        return Interval(float("nan"), float("nan"), float("nan"), 0)

    per_run: dict[str, list[float]] = {}
    for draw in draws:
        for prediction in draw:
            per_run.setdefault(prediction.run_id, []).append(
                float(prediction.step_correct(tolerance))
            )
    averaged = [sum(hits) / len(hits) for hits in per_run.values()]
    return bootstrap_ci(averaged, resamples=resamples, seed=seed)
