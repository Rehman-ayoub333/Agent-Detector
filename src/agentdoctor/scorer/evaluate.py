"""Scorer ranking metrics and the "good enough" gate (04 §2.5-2.6, M2 E3-E4).

Metrics are **per run**, then averaged over runs with a bootstrap CI (DEC-025), because a run is
the unit of the research question: did we narrow down *this* failure.

`recall@k` here means "is the labelled step inside the top k", which for one positive per run is
also hit-rate@k. `recall@20%` uses `ceil(0.2 x n)` of that run's own length, so a long trace gets
a proportionally larger budget.

**Val only.** DEC-060 forbids computing any of this on testA, testB or the WWP test split until
after the router freeze, and `guard_against_test_sets` enforces it rather than trusting a comment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from agentdoctor.eval.metrics import Interval, bootstrap_ci

RECALL_KS = (1, 3, 5)
FORBIDDEN_SPLITS = ("test", "testA", "testB")


class SplitLeakageError(RuntimeError):
    """Raised when scorer metrics are asked for on a test set before the freeze (DEC-060)."""


def guard_against_test_sets(frame: pd.DataFrame, *, allow: bool = False) -> None:
    """Refuse to score a test split. DEC-060, enforced in code rather than by convention."""
    if allow or "split" not in frame.columns:
        return
    present = {str(value) for value in frame["split"].unique()}
    forbidden = present & set(FORBIDDEN_SPLITS)
    if forbidden:
        raise SplitLeakageError(
            f"refusing to compute scorer metrics on {sorted(forbidden)}: DEC-060 allows test-set "
            "scorer numbers only in the results phase, after the router freeze. Pass allow=True "
            "once that gate has passed."
        )


@dataclass
class RunRanking:
    """One run's steps, ranked by the scorer."""

    run_id: str
    n_steps: int
    label_step: int
    ranked_steps: list[int]
    label_agent: str | None = None
    ranked_agents: list[str | None] = field(default_factory=list)

    @property
    def rank_of_label(self) -> int | None:
        """1-based rank of the labelled step, or None if it is not in the ranking."""
        if self.label_step in self.ranked_steps:
            return self.ranked_steps.index(self.label_step) + 1
        return None

    def hit_at(self, k: int) -> bool:
        rank = self.rank_of_label
        return rank is not None and rank <= k

    def k_for_fraction(self, fraction: float) -> int:
        """`ceil(fraction x n)`, at least 1."""
        return max(1, math.ceil(fraction * self.n_steps))

    def reciprocal_rank(self) -> float:
        rank = self.rank_of_label
        return 1.0 / rank if rank else 0.0

    def agent_hit_at_1(self) -> bool:
        if not self.label_agent or not self.ranked_agents:
            return False
        top = self.ranked_agents[0]
        return top is not None and top.casefold() == self.label_agent.casefold()


def rank_runs(frame: pd.DataFrame, scores: np.ndarray) -> list[RunRanking]:
    """Turn per-step scores into one ranking per run.

    Ties break towards the **earlier** step, which matches the benchmarks' "earliest decisive
    step" convention and stops a tie being resolved by table order.
    """
    working = frame.copy()
    working["_score"] = scores

    rankings: list[RunRanking] = []
    for run_id, group in working.groupby("run_id", sort=False):
        ordered = group.sort_values(["_score", "idx"], ascending=[False, True])
        label_step = int(group["label_step"].iloc[0])
        if label_step < 0:
            continue  # unscoreable label (DEC-053)
        agents: list[str | None] = (
            [(str(value) or None) for value in ordered["step_agent"]]
            if "step_agent" in ordered.columns
            else []
        )
        rankings.append(
            RunRanking(
                run_id=str(run_id),
                n_steps=int(group["n_steps_run"].iloc[0]),
                label_step=label_step,
                ranked_steps=[int(value) for value in ordered["idx"]],
                label_agent=(str(group["label_agent"].iloc[0]) or None),
                ranked_agents=agents,
            )
        )
    return rankings


@dataclass
class ScorerMetrics:
    """Everything E3 reports, each with a bootstrap CI."""

    system: str = ""
    dataset: str = ""
    n_runs: int = 0
    recall: dict[int, Interval] = field(default_factory=dict)
    recall_at_fraction: Interval | None = None
    fraction: float = 0.2
    median_k_for_fraction: float = 0.0
    mrr: Interval | None = None
    agent_recall_at_1: Interval | None = None
    n_multi_agent: int = 0
    # DEC-067: the production width, k = max(2, ceil(0.10 x n_steps)), per run.
    recall_at_relative_k: Interval | None = None
    relative_k_ratio: float = 0.0
    median_relative_k: float = 0.0
    mean_relative_k: float = 0.0
    mean_steps_kept: float = 0.0

    def recall_curve(self, max_k: int = 10) -> dict[int, float]:
        return {k: interval.point for k, interval in sorted(self.recall.items()) if k <= max_k}


def evaluate_ranking(
    rankings: list[RunRanking],
    *,
    system: str = "",
    dataset: str = "",
    ks: tuple[int, ...] = RECALL_KS,
    fraction: float = 0.2,
    seed: int = 42,
    resamples: int = 10_000,
) -> ScorerMetrics:
    """Recall@k, recall@fraction, MRR and agent recall@1, each with a CI."""
    metrics = ScorerMetrics(system=system, dataset=dataset, n_runs=len(rankings), fraction=fraction)
    if not rankings:
        return metrics

    for k in ks:
        hits = [float(ranking.hit_at(k)) for ranking in rankings]
        metrics.recall[k] = bootstrap_ci(hits, resamples=resamples, seed=seed)

    fraction_hits = [
        float(ranking.hit_at(ranking.k_for_fraction(fraction))) for ranking in rankings
    ]
    metrics.recall_at_fraction = bootstrap_ci(fraction_hits, resamples=resamples, seed=seed)
    metrics.median_k_for_fraction = float(
        np.median([ranking.k_for_fraction(fraction) for ranking in rankings])
    )

    # DEC-067's relative width, evaluated per run rather than as one fixed k.
    from agentdoctor.scorer.width import K_RATIO, relative_k

    metrics.relative_k_ratio = K_RATIO
    widths = [relative_k(ranking.n_steps) for ranking in rankings]
    metrics.recall_at_relative_k = bootstrap_ci(
        [
            float(ranking.hit_at(width))
            for ranking, width in zip(rankings, widths, strict=True)
        ],
        resamples=resamples,
        seed=seed,
    )
    metrics.median_relative_k = float(np.median(widths))
    metrics.mean_relative_k = float(np.mean(widths))
    metrics.mean_steps_kept = float(
        np.mean(
            [
                min(width, ranking.n_steps) / ranking.n_steps
                for ranking, width in zip(rankings, widths, strict=True)
                if ranking.n_steps > 0
            ]
        )
    )

    metrics.mrr = bootstrap_ci(
        [ranking.reciprocal_rank() for ranking in rankings], resamples=resamples, seed=seed
    )

    multi = [ranking for ranking in rankings if ranking.label_agent]
    metrics.n_multi_agent = len(multi)
    if multi:
        metrics.agent_recall_at_1 = bootstrap_ci(
            [float(ranking.agent_hit_at_1()) for ranking in multi],
            resamples=resamples,
            seed=seed,
        )
    return metrics


def recall_at_every_k(rankings: list[RunRanking], max_k: int = 20) -> dict[int, float]:
    """Recall at every k from 1 to max_k, for the gate's "smallest k" search."""
    if not rankings:
        return {}
    return {
        k: float(np.mean([ranking.hit_at(k) for ranking in rankings]))
        for k in range(1, max_k + 1)
    }


# --------------------------------------------------------------------------- shift-risk checks

# S1: the three length features. If a model using only these gets close to the full one, the
# scorer is mostly reading injection artefacts rather than the content of the failure.
LENGTH_ONLY_FEATURES = ("n_chars", "n_lines", "chars_over_run_median")

# S2: relative k is searched over this grid.
RELATIVE_K_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


@dataclass
class RelativeK:
    """S2: the smallest fraction of a run that still covers `coverage` of the failures."""

    fraction: float | None = None
    recall: float = 0.0
    coverage_required: float = 0.90
    per_fraction: dict[float, float] = field(default_factory=dict)
    median_run_length: float = 0.0

    @property
    def found(self) -> bool:
        return self.fraction is not None

    def k_for(self, n_steps: int) -> int:
        """The width the filtered view would use for a run of `n_steps`.

        Delegates to `scorer.width.relative_k` — the production width adopted by DEC-067 — so the
        S2 search and the width actually used can never drift apart. `fraction=None` means the
        search found nothing, and the old fixed width is the honest fallback.
        """
        from agentdoctor.scorer.width import K_FLOOR, relative_k

        if self.fraction is None:
            return K_FLOOR
        return relative_k(n_steps, ratio=self.fraction)


def find_relative_k(
    rankings: list[RunRanking],
    *,
    coverage: float = 0.90,
    grid: tuple[float, ...] = RELATIVE_K_GRID,
) -> RelativeK:
    """S2: smallest r in the grid with recall@max(2, ceil(r x n)) >= coverage.

    A *relative* k adapts to run length, where a fixed k does not. That matters because Who&When's
    traces are far longer than Who&When Pro's, so a k tuned on one is the wrong width on the other.
    """
    result = RelativeK(coverage_required=coverage)
    if not rankings:
        return result

    result.median_run_length = float(np.median([r.n_steps for r in rankings]))
    for fraction in grid:
        hits = [
            float(ranking.hit_at(max(2, math.ceil(fraction * ranking.n_steps))))
            for ranking in rankings
        ]
        recall = float(np.mean(hits))
        result.per_fraction[fraction] = recall
        if result.fraction is None and recall >= coverage:
            result.fraction = fraction
            result.recall = recall
    return result


@dataclass
class RunLengths:
    """S3: run-length shape for one subset, read from `runs.n_steps` with no labels involved."""

    name: str
    n_runs: int = 0
    median: float = 0.0
    p90: float = 0.0
    maximum: int = 0
    kept_fixed_k: float = 0.0
    kept_relative_k: float = 0.0


def run_length_shape(
    lengths: list[int], name: str, *, fixed_k: int = 2, relative: RelativeK | None = None
) -> RunLengths:
    """Describe run lengths and how much of a trace each filter width would keep.

    "Kept" is the share of steps a filtered view would retain, averaged over runs. A fixed k keeps
    a smaller and smaller share as traces get longer, which is exactly the mismatch S3 looks for.
    """
    shape = RunLengths(name=name, n_runs=len(lengths))
    if not lengths:
        return shape

    ordered = sorted(lengths)
    shape.median = float(np.median(ordered))
    shape.p90 = float(ordered[min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))])
    shape.maximum = int(ordered[-1])
    shape.kept_fixed_k = float(np.mean([min(fixed_k, n) / n for n in lengths if n > 0]))
    if relative is not None:
        shape.kept_relative_k = float(
            np.mean([min(relative.k_for(n), n) / n for n in lengths if n > 0])
        )
    return shape


# --------------------------------------------------------------------------- the gate


@dataclass
class GoodEnoughCheck:
    """The 04 §2.6 decision, computed rather than argued about."""

    recall_at_3: float = 0.0
    b0_recall_at_3: float = 0.0
    recall_margin: float = 0.0
    margin_required: float = 0.10
    margin_passed: bool = False

    chosen_k: int | None = None
    recall_at_chosen_k: float = 0.0
    k_budget: float = 0.0
    median_run_length: float = 0.0
    coverage_required: float = 0.90
    coverage_passed: bool = False

    @property
    def passed(self) -> bool:
        return self.margin_passed and self.coverage_passed

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"{verdict}: recall@3 {self.recall_at_3:.1%} vs B0 {self.b0_recall_at_3:.1%} "
            f"(margin {self.recall_margin:+.1f} pts, need +{self.margin_required * 100:.0f}); "
            f"smallest k with recall >= {self.coverage_required:.0%} is "
            f"{self.chosen_k if self.chosen_k else 'none'} against a budget of "
            f"{self.k_budget:.1f} steps"
        )


def check_good_enough(
    rankings: list[RunRanking],
    *,
    b0_recall_at_3: float,
    margin: float = 0.10,
    coverage: float = 0.90,
    k_fraction: float = 0.40,
    max_k: int = 40,
) -> GoodEnoughCheck:
    """Apply 04 §2.6 on **val**.

    Two conditions, both required:

    1. `recall@3` is at least `margin` above B0's `recall@3`;
    2. some `k <= k_fraction x median run length` reaches `recall@k >= coverage`.
    """
    check = GoodEnoughCheck(
        b0_recall_at_3=b0_recall_at_3,
        margin_required=margin,
        coverage_required=coverage,
    )
    if not rankings:
        return check

    curve = recall_at_every_k(rankings, max_k=max_k)
    check.recall_at_3 = curve.get(3, 0.0)
    check.recall_margin = (check.recall_at_3 - b0_recall_at_3) * 100
    check.margin_passed = check.recall_at_3 >= b0_recall_at_3 + margin

    check.median_run_length = float(np.median([ranking.n_steps for ranking in rankings]))
    check.k_budget = k_fraction * check.median_run_length

    for k in sorted(curve):
        if curve[k] >= coverage:
            check.chosen_k = k
            check.recall_at_chosen_k = curve[k]
            break
    check.coverage_passed = check.chosen_k is not None and check.chosen_k <= check.k_budget
    return check
