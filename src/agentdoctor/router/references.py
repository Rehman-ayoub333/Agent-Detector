"""Reference routers and the headroom table (04 §3.6).

Four references bracket every router that could ever be fitted, and without them an RQ2 number
cannot be read at all:

* **always-cheap** — never escalate. The floor, and the cheapest point on the curve.
* **always-strong** — always escalate. The accuracy ceiling, and the most expensive point.
* **oracle policy** — escalate exactly when the cheap answer is wrong. The upper bound on what any
  router could achieve from the same two arms. Its accuracy is `cheap OR strong`, which is **above
  always-strong** whenever the cheap arm gets something the strong arm misses.
* **random policy at a matched rate** — escalate a uniformly random share of runs, averaged over
  1,000 draws. This is the control that matters: a router that does not beat random at its own
  escalation rate has learned nothing, it has merely spent money.

Reference [28] (arXiv:2610.07354, *Evaluating Escalation Signals for LLM Routing: Targets,
Controls, and Five Ways to Fool Yourself*) is why the random control is matched **at the rate**
rather than at 50%: an unmatched control flatters any router that happens to escalate often.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentdoctor.eval.metrics import Interval, bootstrap_ci
from agentdoctor.router.sweep import CostModel

N_RANDOM_DRAWS = 1_000
SEED = 42


@dataclass
class ReferencePoint:
    """One reference router on one set: accuracy with a CI, escalation rate, cost per run."""

    name: str
    accuracy: Interval
    escalation_rate: float
    cost_per_run: float
    n_runs: int
    note: str = ""

    def cost_percent_of(self, other: ReferencePoint) -> float:
        return 100 * self.cost_per_run / other.cost_per_run if other.cost_per_run else 0.0


def _interval(values: np.ndarray, *, resamples: int, seed: int) -> Interval:
    return bootstrap_ci([float(v) for v in values], resamples=resamples, seed=seed)


def always_cheap(
    cheap_correct: np.ndarray, cost: CostModel, *, resamples: int = 10_000, seed: int = SEED
) -> ReferencePoint:
    return ReferencePoint(
        name="always-cheap",
        accuracy=_interval(np.asarray(cheap_correct), resamples=resamples, seed=seed),
        escalation_rate=0.0,
        cost_per_run=cost.cheap_usd,
        n_runs=len(cheap_correct),
        note="the cheap arm alone; the floor and the cheapest point",
    )


def always_strong(
    strong_correct: np.ndarray, cost: CostModel, *, resamples: int = 10_000, seed: int = SEED
) -> ReferencePoint:
    return ReferencePoint(
        name="always-strong",
        accuracy=_interval(np.asarray(strong_correct), resamples=resamples, seed=seed),
        escalation_rate=1.0,
        cost_per_run=cost.strong_usd,
        n_runs=len(strong_correct),
        note="the strong arm alone; what routing is measured against",
    )


def oracle_router(
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cost: CostModel,
    *,
    cascade: bool = False,
    resamples: int = 10_000,
    seed: int = SEED,
) -> ReferencePoint:
    """Escalate exactly when the cheap answer is wrong (04 §3.6).

    It needs the label to decide, so it is unreachable by construction. Its value is the ceiling:
    the gap between a fitted router and this is the headroom the escalation signals leave on the
    table, and the gap between this and always-strong is what the cheap arm uniquely contributes.
    """
    cheap = np.asarray(cheap_correct, dtype=bool)
    strong = np.asarray(strong_correct, dtype=bool)
    escalate = ~cheap
    correct = np.where(escalate, strong, cheap)
    per_run = (
        cost.cheap_usd + np.where(escalate, cost.strong_usd, 0.0)
        if cascade
        else np.where(escalate, cost.strong_usd, cost.cheap_usd)
    )
    return ReferencePoint(
        name="oracle policy",
        accuracy=_interval(correct.astype(np.float64), resamples=resamples, seed=seed),
        escalation_rate=float(escalate.mean()),
        cost_per_run=float(per_run.mean()),
        n_runs=len(cheap),
        note="escalates iff the cheap answer is wrong; uses the label, so unreachable",
    )


def random_router(
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cost: CostModel,
    *,
    rate: float,
    cascade: bool = False,
    draws: int = N_RANDOM_DRAWS,
    seed: int = SEED,
    resamples: int = 10_000,
) -> ReferencePoint:
    """Escalate a uniformly random `rate` share of runs, averaged over `draws` draws.

    The CI is over **runs**, computed on each run's mean accuracy across the draws (DEC-025 says
    runs are the resampling unit), not over the draws themselves. Resampling draws would measure
    the simulation's own noise, which is not a quantity anyone cares about.
    """
    cheap = np.asarray(cheap_correct, dtype=bool)
    strong = np.asarray(strong_correct, dtype=bool)
    n = len(cheap)
    if n == 0:
        return ReferencePoint(
            name=f"random policy @ {rate:.0%}",
            accuracy=bootstrap_ci([]),
            escalation_rate=rate,
            cost_per_run=0.0,
            n_runs=0,
        )

    n_escalate = int(round(rate * n))
    rng = np.random.default_rng(seed)
    per_run_hits = np.zeros(n, dtype=np.float64)
    for _ in range(draws):
        escalate = np.zeros(n, dtype=bool)
        escalate[rng.choice(n, size=n_escalate, replace=False)] = True
        per_run_hits += np.where(escalate, strong, cheap)
    per_run_hits /= draws

    realised = n_escalate / n
    per_run_cost = (
        cost.cheap_usd + realised * cost.strong_usd
        if cascade
        else cost.cheap_usd * (1 - realised) + cost.strong_usd * realised
    )
    return ReferencePoint(
        name=f"random policy @ {realised:.0%}",
        accuracy=_interval(per_run_hits, resamples=resamples, seed=seed),
        escalation_rate=realised,
        cost_per_run=float(per_run_cost),
        n_runs=n,
        note=f"{draws:,} draws at a matched escalation rate; the control [28] asks for",
    )


def headroom(
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cost: CostModel,
    *,
    cascade: bool = False,
    seed: int = SEED,
    resamples: int = 10_000,
    random_rate: float | None = None,
) -> list[ReferencePoint]:
    """The four reference rows in reading order.

    `random_rate` defaults to the **oracle's** escalation rate, so the random control is matched
    to the only rate known before a router is fitted. Once a router exists, match it to that
    router's realised rate instead.
    """
    oracle = oracle_router(
        cheap_correct,
        strong_correct,
        cost,
        cascade=cascade,
        seed=seed,
        resamples=resamples,
    )
    rate = oracle.escalation_rate if random_rate is None else random_rate
    return [
        always_cheap(cheap_correct, cost, resamples=resamples, seed=seed),
        always_strong(strong_correct, cost, resamples=resamples, seed=seed),
        oracle,
        random_router(
            cheap_correct,
            strong_correct,
            cost,
            rate=rate,
            cascade=cascade,
            seed=seed,
            resamples=resamples,
        ),
    ]
