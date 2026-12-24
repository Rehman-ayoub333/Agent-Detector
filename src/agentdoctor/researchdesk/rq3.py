"""RQ3's analysis, exactly as DEC-091 fixed it on 24 December 2026 — before any run existed.

DEC-091, restated so the code and the decision cannot drift apart:

* **Unit:** one injected trace. **Primary metric:** share of traces with `fix_pass >= 2` against
  the same for `control_pass >= 2`, **paired on the trace**.
* **Tests:** exact **McNemar** on the paired (fix >= 2, control >= 2) outcomes, plus a **Wilcoxon
  signed-rank** on the 0–3 pass counts. 95% **bootstrap CI over traces** (10,000 resamples, seed
  42) on the difference — the same convention as every other interval in this project.
* **Reported per fault type (F1–F7) and pooled**, as table T8.
* **Success rule:** positive only if the **lower bound of the 95% CI on (fix − control) is above
  0** on the pooled set **and** the regression count is **<= 1 of 2** clean seeds per patch. *A
  positive McNemar p with a CI spanning zero is not a pass.*

That last sentence is the whole reason this module exists as code rather than as prose: the rule
reads the **interval**, not the p-value, so a null cannot be published as a win by quoting the
test that happens to be significant.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from agentdoctor.researchdesk.verify import TraceOutcome

#: DEC-091 / DEC-025's shared convention.
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42

#: DEC-091's thresholds.
PASS_THRESHOLD = 2
MAX_REGRESSIONS = 1


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float
    n: int

    def as_percent(self) -> str:
        return f"{100 * self.point:.1f}% [{100 * self.low:.1f}, {100 * self.high:.1f}]"


@dataclass(frozen=True)
class RQ3Result:
    """One row of table T8 — a fault type, or the pooled set."""

    label: str
    n: int
    fix_rate: float
    control_rate: float
    difference: Interval
    mcnemar_p: float
    wilcoxon_p: float
    regressions: int
    #: DEC-091's rule, applied. Only meaningful on the pooled row.
    meets_success_rule: bool

    @property
    def ci_excludes_zero(self) -> bool:
        return self.difference.low > 0.0


def _paired_bootstrap(
    fix: np.ndarray, control: np.ndarray, *, seed: int = BOOTSTRAP_SEED
) -> Interval:
    """Percentile bootstrap of the paired difference, resampling **traces**."""
    difference = fix.astype(float) - control.astype(float)
    point = float(difference.mean()) if difference.size else float("nan")
    if difference.size < 2:
        return Interval(point=point, low=point, high=point, n=int(difference.size))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, difference.size, size=(BOOTSTRAP_RESAMPLES, difference.size))
    means = difference[idx].mean(axis=1)
    return Interval(
        point=point,
        low=float(np.quantile(means, 0.025)),
        high=float(np.quantile(means, 0.975)),
        n=int(difference.size),
    )


def _mcnemar_exact(fix: np.ndarray, control: np.ndarray) -> float:
    """Exact two-sided McNemar on the discordant pairs. 1.0 when there are none."""
    from scipy.stats import binomtest

    b = int(np.sum((fix == 1) & (control == 0)))
    c = int(np.sum((fix == 0) & (control == 1)))
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)


def _wilcoxon(fix_counts: np.ndarray, control_counts: np.ndarray) -> float:
    """Wilcoxon signed-rank on the 0-3 pass counts. 1.0 when every pair is tied."""
    from scipy.stats import wilcoxon

    difference = fix_counts.astype(float) - control_counts.astype(float)
    if difference.size == 0 or not np.any(difference != 0):
        return 1.0
    return float(wilcoxon(fix_counts, control_counts, zero_method="wilcox").pvalue)


def analyse(outcomes: Sequence[TraceOutcome], *, label: str = "pooled") -> RQ3Result:
    """One T8 row from a set of per-trace outcomes."""
    fix = np.array([int(o.fix_repaired) for o in outcomes], dtype=int)
    control = np.array([int(o.control_repaired) for o in outcomes], dtype=int)
    fix_counts = np.array([o.fix_pass for o in outcomes], dtype=int)
    control_counts = np.array([o.control_pass for o in outcomes], dtype=int)
    regressions = sum(o.regressions for o in outcomes)
    worst_regression = max((o.regressions for o in outcomes), default=0)

    difference = _paired_bootstrap(fix, control)
    return RQ3Result(
        label=label,
        n=len(outcomes),
        fix_rate=float(fix.mean()) if fix.size else float("nan"),
        control_rate=float(control.mean()) if control.size else float("nan"),
        difference=difference,
        mcnemar_p=_mcnemar_exact(fix, control),
        wilcoxon_p=_wilcoxon(fix_counts, control_counts),
        regressions=regressions,
        meets_success_rule=(
            bool(difference.low > 0.0) and worst_regression <= MAX_REGRESSIONS
        ),
    )


def analyse_by_fault(outcomes: Sequence[TraceOutcome]) -> list[RQ3Result]:
    """Table T8: one row per fault type that has traces, then the pooled row last."""
    by_fault: dict[str, list[TraceOutcome]] = {}
    for outcome in outcomes:
        by_fault.setdefault(outcome.fault or "unknown", []).append(outcome)
    rows = [analyse(group, label=fault) for fault, group in sorted(by_fault.items())]
    rows.append(analyse(outcomes, label="pooled"))
    return rows


def verdict(rows: Sequence[RQ3Result]) -> str:
    """DEC-091's rule in one sentence, read off the **pooled** row's interval.

    Deliberately blunt about the failure case: RQ3 is reported as a null, exactly as RQ2's
    out-of-domain result was, rather than rescued by quoting whichever test came out significant.
    """
    pooled = next((row for row in rows if row.label == "pooled"), None)
    if pooled is None or pooled.n == 0:
        return "NO DATA: RQ3 has no outcomes to analyse."
    if pooled.meets_success_rule:
        return (
            f"PASS (DEC-091): fix {pooled.fix_rate:.1%} against control "
            f"{pooled.control_rate:.1%}, difference {pooled.difference.as_percent()}, lower bound "
            f"above 0, worst regression count within {MAX_REGRESSIONS} of {2}."
        )
    reason = (
        "the 95% interval on the difference spans zero"
        if not pooled.ci_excludes_zero
        else f"a patch broke more than {MAX_REGRESSIONS} of 2 clean seeds"
    )
    return (
        f"NULL (DEC-091): fix {pooled.fix_rate:.1%} against control {pooled.control_rate:.1%}, "
        f"difference {pooled.difference.as_percent()} — {reason}. "
        f"McNemar p = {pooled.mcnemar_p:.4f} and Wilcoxon p = {pooled.wilcoxon_p:.4f} are "
        "reported but do NOT change this verdict; DEC-091's rule reads the interval."
    )
