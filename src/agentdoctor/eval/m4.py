"""M4's test-set analysis: the pre-registered plan, run on real stored predictions.

**This module computes nothing new and decides nothing.** Every statistic it reports comes from
`agentdoctor.eval.analysis`, which was written and unit-tested on synthetic data *before* any test
label existed (17 Dec 2026), and every policy parameter comes from the frozen block in
`configs/frozen.yaml` plus `reports/escalation_thresholds.json`. What was missing until now was the
wiring between the two: `analysis.py` holds the plan, the database holds the answers, and nothing
joined them. That join is all this file is.

**The escalation policy is APPLIED, never refitted (DEC-084).** `router fit` fitted the logistic
model on the calibration set with 5-fold cross-fitting, and `policy freeze` pinned τ = 0.80, the
cascade, the signal list, the coefficients and the intercept. Here those coefficients are read from
the frozen artefact and evaluated directly — `p̂ = sigmoid(intercept + Σ coefᵢ·xᵢ)`, escalate iff
`p̂ < τ`. No estimator is constructed, no `fit()` is called, and the module asserts that the τ and
the signal list it reads match the freeze before it computes anything. Reproducing `p̂` from stored
coefficients is exact here because the model is a plain `LogisticRegression` with no scaler and no
pipeline, so there is no fitted transform left outside the frozen numbers.

**Which seed is the headline.** τ was selected on `routerfit` **seed 0**, so seed 0 is the
pre-registered operating point and the headline is computed on seed 0 of each test set. DEC-033's
other two seeds are a **stability check** (DEC-081) and are reported per seed beside it, never
pooled into the headline — pooling would average over a quantity the freeze fixed at one value.

**Cost.** Per-arm mean list price per run from `llm_calls`, grouped by **arm** and not by model
(DEC-078 — A2 and A4 share `claude-sonnet-5-5`, so a per-model mean silently doubles the strong
arm), at **list price** (DEC-014 — Groq's free tier bills $0 and a curve drawn against $0 would say
routing is free). The only difference from `router_router.arm_costs` is the ledger `purpose`:
`test_arms` here, `routerfit_arms` there.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from agentdoctor.data import db
from agentdoctor.eval.analysis import (
    NON_INFERIORITY_MARGIN_POINTS,
    CurvePoint,
    NonInferiority,
    RouterOutcome,
    TableInputs,
    beats_random,
    comparison_family,
    cost_accuracy_curve,
    curve_point,
    non_inferiority,
    oracle_escalation,
    pareto_front,
    random_router,
    render_tables,
    route,
)
from agentdoctor.eval.metrics import Prediction, bootstrap_ci
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import CONFIGS_DIR, REPORTS_DIR
from agentdoctor.router.signals import CASCADE_SIGNALS, PRE_ROUTER_SIGNALS

log = get_logger("eval.m4")

CHEAP_ARM = "A3"
STRONG_ARM = "A4"
FULL_CHEAP_ARM = "A1"
FULL_STRONG_ARM = "A2"
TEST_SETS = ("testA", "testB")
HEADLINE_SEED = 0
SEEDS = (0, 1, 2)
THRESHOLDS_PATH = REPORTS_DIR / "escalation_thresholds.json"
RESULTS_PATH = REPORTS_DIR / "m4_results.md"


class AnalysisRefused(RuntimeError):
    """Raised when the frozen policy and the artefact disagree, or an input is absent."""


#: Scorer signals per set, memoised across seeds. Purely a speed cache: the values are a
#: deterministic function of the trace and the frozen scorer, so caching cannot change a number.
_SCORER_SIGNAL_CACHE: dict[tuple[str, str, str], dict] = {}


# --------------------------------------------------------------------------- the frozen policy


@dataclass(frozen=True)
class FrozenPolicy:
    """Exactly what `policy freeze` pinned, read back and cross-checked against the artefact."""

    tau: float
    cascade: bool
    signals: tuple[str, ...]
    coefficients: dict[str, float]
    intercept: float
    rule: str
    fitted_on: str
    fit_seed: int

    def probability(self, matrix: np.ndarray) -> np.ndarray:
        """`p̂` for each row, from the frozen coefficients alone. No estimator is built.

        `matrix` must have its columns in `self.signals` order; it is built by
        `SignalTable.matrix(signals)`, which raises rather than reorder silently.
        """
        weights = np.asarray([self.coefficients[name] for name in self.signals], dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-(matrix @ weights + self.intercept)))

    def escalate(self, matrix: np.ndarray) -> list[bool]:
        """The frozen rule: escalate iff `p̂ < τ`."""
        if not self.signals:  # tau = 0.00; see `load_frozen_policy`
            return [False] * int(matrix.shape[0])
        return [bool(p < self.tau) for p in self.probability(matrix)]


def load_frozen_policy(*, policy: str = "cascade") -> FrozenPolicy:
    """Read the frozen policy and refuse if the config and the artefact disagree.

    Two files have to agree before a single test label is read: `configs/frozen.yaml`, which is
    what `policy freeze` tagged, and `reports/escalation_thresholds.json`, which carries the
    coefficients. If they ever disagree the right answer is to stop, not to pick one.
    """
    frozen = yaml.safe_load((CONFIGS_DIR / "frozen.yaml").read_text(encoding="utf-8"))
    block = (frozen or {}).get("policy") or {}
    if not block:
        raise AnalysisRefused("configs/frozen.yaml has no `policy:` block; nothing is frozen")

    artefact = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    chosen = (artefact.get("policies") or {}).get(policy) or {}
    if policy == artefact.get("selected_policy"):
        chosen = {**chosen, **{k: artefact[k] for k in ("tau", "cascade") if k in artefact}}
        source = artefact.get("policy") or {}
    else:
        source = chosen.get("policy") or chosen

    tau = float(chosen.get("tau", artefact["tau"]))
    cascade = policy == "cascade"
    coefficients = dict(source.get("coefficients") or {})
    intercept = float(source.get("intercept", 0.0))
    signals = tuple(source.get("signals") or ())
    expected = CASCADE_SIGNALS if cascade else PRE_ROUTER_SIGNALS

    # A τ of exactly 0.00 makes the rule vacuous, and that is not a corner case here — it is what
    # 04 §3.5's superseded rule selected for the pre-call policy (DEC-082). `p̂ < 0.00` is false
    # for every logistic probability, which is strictly positive, so the policy escalates nothing
    # and is **identical to always-cheap (B2a) by construction**. It can therefore be applied to a
    # test set exactly, with no coefficients and no refit — which matters, because the artefact
    # stores coefficients only for the selected policy. Reported, not quietly skipped: 04 §3.7
    # asks for both policies and this is what the other one does.
    if tau <= 0.0:
        return FrozenPolicy(
            tau=0.0,
            cascade=cascade,
            signals=(),
            coefficients={},
            intercept=0.0,
            rule="tau = 0.00: escalates nothing, identical to always-cheap (B2a) by construction",
            fitted_on=str(artefact.get("fitted_on") or "routerfit"),
            fit_seed=int((artefact.get("procedure") or {}).get("fit_seed", 42)),
        )

    if not coefficients:
        raise AnalysisRefused(
            f"the {policy} policy has a non-zero tau ({tau}) but no stored coefficients, so it "
            "cannot be applied without refitting - and DEC-084 forbids a refit"
        )
    if signals != expected:
        raise AnalysisRefused(
            f"the {policy} policy's stored signal list does not match the frozen one: "
            f"{signals} != {expected}"
        )
    if sorted(coefficients) != sorted(expected):
        raise AnalysisRefused("stored coefficients do not cover exactly the frozen signals")

    # The selected policy must match the freeze on both pinned values, or the freeze is not what
    # is about to be applied. `tau` and `cascade` are nested under `thresholds:` in the frozen
    # block, so this reads the frozen file's own shape rather than a flattened copy of it.
    thresholds = block.get("thresholds") or {}
    if policy == artefact.get("selected_policy"):
        if "tau" not in thresholds or "cascade" not in thresholds:
            raise AnalysisRefused(
                "the frozen `policy:` block has no thresholds.tau/thresholds.cascade to check"
            )
        if abs(float(thresholds["tau"]) - tau) > 1e-12:
            raise AnalysisRefused(
                f"frozen.yaml pins tau={thresholds['tau']} but the artefact says {tau}"
            )
        if bool(thresholds["cascade"]) is not cascade:
            raise AnalysisRefused("frozen.yaml and the artefact disagree on `cascade`")
        arms = block.get("arms") or {}
        if arms.get("cheap") != CHEAP_ARM or arms.get("strong") != STRONG_ARM:
            raise AnalysisRefused(
                f"the freeze routes between {arms}, but this analysis is wired for "
                f"{CHEAP_ARM}/{STRONG_ARM}"
            )

    return FrozenPolicy(
        tau=tau,
        cascade=cascade,
        signals=signals,
        coefficients=coefficients,
        intercept=intercept,
        rule=str(source.get("rule") or "escalate to the strong arm iff p_hat < tau"),
        fitted_on=str(artefact.get("fitted_on") or "routerfit"),
        fit_seed=int((artefact.get("procedure") or {}).get("fit_seed", 42)),
    )


# --------------------------------------------------------------------------- the data


@dataclass
class SetData:
    """One test set at one seed: the two arms, their answers, their costs and their signals."""

    set_name: str
    seed: int
    run_ids: tuple[str, ...] = ()
    cheap: list[Prediction] = field(default_factory=list)
    strong: list[Prediction] = field(default_factory=list)
    full_cheap: list[Prediction] = field(default_factory=list)
    full_strong: list[Prediction] = field(default_factory=list)
    signal_frame: object = None
    cheap_cost: list[float] = field(default_factory=list)
    strong_cost: list[float] = field(default_factory=list)
    cheap_usd: float = 0.0
    strong_usd: float = 0.0
    trimmed: set[str] = field(default_factory=set)
    leak_free: set[str] = field(default_factory=set)

    @property
    def n_runs(self) -> int:
        return len(self.cheap)


def arm_cost_per_run(
    conn: sqlite3.Connection,
    run_ids: tuple[str, ...],
    *,
    arms: tuple[str, ...],
    seed: int,
    purpose: str = "test_arms",
) -> dict[str, float]:
    """Mean per-run list price for each arm on this set (DEC-078 by arm, DEC-014 list price).

    Grouped by **(arm, seed)** and not by arm alone. DEC-078's lesson was that a per-*model* mean
    silently doubled the strong arm once two arms shared a model; grouping by arm alone has the
    same shape of bug one level down, because the cheap arm answers every run **once per seed**.
    A3 on Test B is 360 calls over 120 distinct runs, so `SUM(list_price) / COUNT(DISTINCT run_id)`
    reports **three** cheap calls as the price of one run — measured here as $0.002232 against the
    calibration set's $0.000742, a 3x overstatement that would have made the cheap arm look nearly
    as expensive as the strong one and flattened the whole cost-accuracy curve.

    An arm that stored no rows at this seed is priced at the seed it does have, which is the
    single-seed strong arm (A4 runs once, DEC-033 gives three seeds to the cheap arm only).
    """
    placeholders = ",".join("?" * len(run_ids))
    arm_marks = ",".join("?" * len(arms))
    rows = conn.execute(
        f"SELECT arm, COALESCE(seed, 0) AS seed, SUM(list_price_usd) AS total, "  # noqa: S608
        f"COUNT(DISTINCT run_id) AS n_runs FROM llm_calls WHERE status = 'ok' AND purpose = ? "
        f"AND arm IN ({arm_marks}) AND run_id IN ({placeholders}) GROUP BY arm, COALESCE(seed, 0)",
        (purpose, *arms, *run_ids),
    ).fetchall()

    per_arm_seed: dict[tuple[str, int], float] = {
        (str(row["arm"]), int(row["seed"])): float(row["total"]) / int(row["n_runs"])
        for row in rows
        if int(row["n_runs"]) > 0
    }
    out: dict[str, float] = {}
    for arm in arms:
        if (arm, seed) in per_arm_seed:
            out[arm] = per_arm_seed[(arm, seed)]
            continue
        available = {s: v for (a, s), v in per_arm_seed.items() if a == arm}
        if len(available) == 1:
            out[arm] = next(iter(available.values()))
    missing = [arm for arm in arms if arm not in out]
    if missing:
        raise AnalysisRefused(
            f"ledger has no {purpose} cost for {missing} at seed {seed} on {len(run_ids)} runs; "
            "the cost model cannot be priced"
        )
    return out


def _predictions(
    conn: sqlite3.Connection,
    runs_by_id: dict[str, object],
    system: str,
    run_ids: tuple[str, ...],
    seed: int | None,
) -> dict[str, Prediction]:
    from agentdoctor.baselines.run_baselines import to_prediction

    placeholders = ",".join("?" * len(run_ids))
    clause = "" if seed is None else " AND COALESCE(p.seed, 0) = ?"
    params: tuple = (system, *run_ids) if seed is None else (system, *run_ids, seed)
    rows = conn.execute(
        f"SELECT p.run_id, p.step, p.agent, p.confidence, p.abstain FROM predictions p "  # noqa: S608
        f"WHERE p.system = ? AND p.run_id IN ({placeholders}){clause}",
        params,
    ).fetchall()
    return {
        str(row["run_id"]): to_prediction(
            runs_by_id[str(row["run_id"])],
            None if row["step"] is None else int(row["step"]),
            row["agent"],
            abstain=bool(row["abstain"]),
        )
        for row in rows
        if str(row["run_id"]) in runs_by_id
    }


def load_set(
    set_name: str,
    seed: int,
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    purpose: str = "test_arms",
) -> SetData:
    """Everything the analysis needs for one set at one seed, read and never recomputed.

    `purpose` is the ledger purpose the arms' costs are priced from. It defaults to `test_arms`,
    which is where every M4 call lives, so the pre-registered analysis is unchanged; DEC-099's
    third dataset passes `third_main`, because its calls are in a different purpose and pricing
    them against `test_arms` would find no rows and raise rather than quietly cost them at zero.
    """
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.router.run_router import cheap_answers, compute_scorer_signals
    from agentdoctor.router.signals import build_signal_table

    data = SetData(set_name=set_name, seed=seed)
    with db.open_db(db_path) as conn:
        runs = load_runs_for_set(conn, set_name, splits_dir=splits_dir)
        runs_by_id = {run.run_id: run for run in runs}
        all_ids = tuple(sorted(runs_by_id))

        cheap_preds = _predictions(conn, runs_by_id, CHEAP_ARM, all_ids, seed)
        strong_preds = _predictions(conn, runs_by_id, STRONG_ARM, all_ids, None)
        full_cheap = _predictions(conn, runs_by_id, FULL_CHEAP_ARM, all_ids, seed)
        full_strong = _predictions(conn, runs_by_id, FULL_STRONG_ARM, all_ids, None)

        shared = tuple(sorted(set(cheap_preds) & set(strong_preds)))
        if not shared:
            raise AnalysisRefused(
                f"{set_name} seed {seed}: no run has both a cheap (A3) and a strong (A4) answer"
            )
        data.run_ids = shared
        data.cheap = [cheap_preds[r] for r in shared]
        data.strong = [strong_preds[r] for r in shared]
        data.full_cheap = [full_cheap[r] for r in shared if r in full_cheap]
        data.full_strong = [full_strong[r] for r in shared if r in full_strong]

        costs = arm_cost_per_run(
            conn, shared, arms=(CHEAP_ARM, STRONG_ARM), seed=seed, purpose=purpose
        )
        data.cheap_usd = costs[CHEAP_ARM]
        data.strong_usd = costs[STRONG_ARM]
        data.cheap_cost = [data.cheap_usd] * len(shared)
        data.strong_cost = [data.strong_usd] * len(shared)

        # DEC-065's trimmed/untrimmed split and DEC-072's leak handling, both read not derived.
        marks = conn.execute(
            f"SELECT run_id, leak_marker FROM runs WHERE run_id IN ({','.join('?' * len(shared))})",  # noqa: S608
            shared,
        ).fetchall()
        data.leak_free = {
            str(row["run_id"]) for row in marks if not (row["leak_marker"] or "").strip()
        }
        trimmed = conn.execute(
            f"SELECT DISTINCT run_id FROM llm_calls WHERE arm = ? AND trimmed = 1 "  # noqa: S608
            f"AND run_id IN ({','.join('?' * len(shared))})",
            (CHEAP_ARM, *shared),
        ).fetchall()
        data.trimmed = {str(row["run_id"]) for row in trimmed}

        cheap_rows = cheap_answers(conn, shared, seed=seed, system=CHEAP_ARM)

    # Cached per set, not per (set, seed). `compute_scorer_signals` refits the feature builder on
    # the train split and re-runs the frozen booster, which is the slow part of this analysis, and
    # none of what it returns depends on the seed: the scorer signals are a property of the trace.
    # Only the `cheap_*` columns vary by seed, and those come from `cheap_answers` below. Without
    # this the six set/seed loads paid for the same fit six times and the run timed out.
    cache_key = (set_name, str(db_path), str(splits_dir))
    signals = _SCORER_SIGNAL_CACHE.get(cache_key)
    if signals is None:
        signals = compute_scorer_signals(
            [runs_by_id[r] for r in all_ids], db_path=db_path, splits_dir=splits_dir
        )
        _SCORER_SIGNAL_CACHE[cache_key] = signals
    table = build_signal_table(signals, cheap_rows)
    frame = table.frame
    if frame.empty:
        raise AnalysisRefused(f"{set_name} seed {seed}: the signal table is empty")
    indexed = frame.set_index("run_id")
    absent = [r for r in shared if r not in indexed.index]
    if absent:
        raise AnalysisRefused(
            f"{set_name} seed {seed}: {len(absent)} run(s) have no signal row, so the frozen "
            "policy cannot be applied to them"
        )
    # Reindexed to the same order as `cheap`/`strong`, so every vector in this analysis is
    # aligned run-for-run. The pairing is the whole basis of the paired bootstrap.
    data.signal_frame = indexed.loc[list(shared)].reset_index()
    return data


# --------------------------------------------------------------------------- the analysis


@dataclass
class SetResult:
    """One set at one seed, after the frozen policy has been applied to it."""

    data: SetData
    policies: dict[str, RouterOutcome] = field(default_factory=dict)
    references: dict[str, RouterOutcome] = field(default_factory=dict)
    headline: list[NonInferiority] = field(default_factory=list)
    curve: list[CurvePoint] = field(default_factory=list)
    escalation: dict[str, list[bool]] = field(default_factory=dict)
    beats_control: dict[str, bool] = field(default_factory=dict)
    pareto: list[str] = field(default_factory=list)


def analyse_set(data: SetData, policies: dict[str, FrozenPolicy]) -> SetResult:
    """Apply each frozen policy to one set and score it against the pre-registered references."""
    result = SetResult(data=data)
    kw = {"cheap_cost": data.cheap_cost, "strong_cost": data.strong_cost}

    always_cheap = [False] * data.n_runs
    result.references["B2a always-cheap (A3)"] = route(
        data.cheap, data.strong, always_cheap, name="B2a always-cheap (A3)", **kw
    )
    # B2b is priced as **strong only**, not through `route`. `_route` adds the cheap arm's cost to
    # every run because that is what a *cascade* pays — the cheap call has already happened by the
    # time the router escalates (04 §3.6) — but always-strong is not a cascade and never makes a
    # cheap call. Routing it through `route` charged it cheap+strong ($0.007529 against $0.006637
    # on Test A), inflating the denominator the cascade is compared against and flattering the
    # cascade's cost ratio in the two presentation tables. The headline ratios in `non_inferiority`
    # were always computed against the pure strong cost, which is why T4 and the reference table
    # disagreed; this makes the tables agree with the headline rather than the other way round.
    strong_only_correct = np.asarray(
        [1.0 if p.step_correct(0) else 0.0 for p in data.strong], dtype=np.float64
    )
    result.references["B2b always-strong (A4)"] = RouterOutcome(
        name="B2b always-strong (A4)",
        accuracy=bootstrap_ci(strong_only_correct),
        escalation_rate=1.0,
        cost_per_run=bootstrap_ci(data.strong_cost),
        n_runs=len(data.strong),
    )
    result.references["oracle"] = route(
        data.cheap,
        data.strong,
        oracle_escalation(data.cheap),
        name="oracle",
        **kw,
    )

    from agentdoctor.router.signals import SignalTable

    table = SignalTable(frame=data.signal_frame)
    for name, policy in policies.items():
        escalate = policy.escalate(table.matrix(policy.signals))
        result.escalation[name] = escalate
        outcome = route(data.cheap, data.strong, escalate, name=name, **kw)
        result.policies[name] = outcome

        control = random_router(data.cheap, data.strong, rate=outcome.escalation_rate, **kw)
        result.references[f"random@{outcome.escalation_rate:.0%} ({name})"] = control
        result.beats_control[name] = beats_random(outcome, control)

        # The headline is the routed system against always-strong, paired on the same runs.
        routed = _routed_predictions(data, escalate)
        routed_cost = [
            data.cheap_usd + (data.strong_usd if flag else 0.0) for flag in escalate
        ]
        result.headline.append(
            non_inferiority(
                routed,
                data.strong,
                system_cost=routed_cost,
                reference_cost=data.strong_cost,
                name=name,
                reference_name="B2b always-strong (A4)",
            )
        )

    # The curve is built from the same per-run (prediction, cost) vectors the outcomes were
    # scored on, so a point on F1 and a row of T3 can never disagree.
    points = [
        curve_point(
            _routed_predictions(data, escalate),
            [data.cheap_usd + (data.strong_usd if flag else 0.0) for flag in escalate],
            system=name,
            escalation_rate=float(np.mean(escalate)) if escalate else None,
        )
        for name, escalate in {
            "B2a always-cheap (A3)": always_cheap,
            "oracle": oracle_escalation(data.cheap),
            **result.escalation,
        }.items()
    ] + [
        # Same strong-only pricing as the reference row above, for the same reason.
        curve_point(data.strong, data.strong_cost, system="B2b always-strong (A4)",
                    escalation_rate=1.0)
    ]
    result.curve = cost_accuracy_curve(points)
    result.pareto = pareto_front(result.curve)
    return result


def _routed_predictions(data: SetData, escalate: list[bool]) -> list[Prediction]:
    """The prediction the routed system actually returns per run: cheap unless escalated."""
    return [
        strong if flag else cheap
        for cheap, strong, flag in zip(data.cheap, data.strong, escalate, strict=True)
    ]


def _subset(rows: list[Prediction], keep: set[str]) -> list[Prediction]:
    return [row for row in rows if row.run_id in keep]


# --------------------------------------------------------------------------- the report


def _dataset_rows(sets: dict[str, SetData]) -> dict[str, dict[str, float]]:
    """T1 — the shape of each set, from the runs themselves."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set

    out: dict[str, dict[str, float]] = {}
    with db.open_db() as conn:
        for name, data in sets.items():
            keep = set(data.run_ids)
            runs = [r for r in load_runs_for_set(conn, name) if r.run_id in keep]
            if not runs:
                continue
            steps = sorted(r.n_steps for r in runs)
            positions = [
                r.label.step / r.n_steps
                for r in runs
                if r.label.step is not None and r.n_steps
            ]
            out[name] = {
                "#runs": float(len(runs)),
                "multi-agent %": 100.0 * sum(bool(r.is_multi_agent) for r in runs) / len(runs),
                "median steps": float(np.median(steps)),
                "median tokens": float("nan"),
                "label position": float(np.median(positions)) if positions else float("nan"),
            }
    return out


def _ablations(result: SetResult, policy_name: str) -> dict[str, tuple]:
    """T5 — DEC-072's all-vs-leak-free and DEC-065's trimmed-vs-untrimmed, on the routed system."""
    data = result.data
    escalate = result.escalation[policy_name]
    routed = _routed_predictions(data, escalate)
    costs = [data.cheap_usd + (data.strong_usd if f else 0.0) for f in escalate]
    by_run = {p.run_id: (p, c) for p, c in zip(routed, costs, strict=True)}
    all_ids = set(data.run_ids)

    def cut(keep: set[str]) -> tuple | None:
        rows = [by_run[r] for r in data.run_ids if r in keep]
        if not rows:
            return None
        return (
            bootstrap_ci([1.0 if p.step_correct(0) else 0.0 for p, _ in rows]),
            bootstrap_ci([c for _, c in rows]),
        )

    out: dict[str, tuple] = {}
    for label, keep in (
        ("all runs", all_ids),
        ("leak-free only (DEC-072)", data.leak_free),
        ("leaky only (DEC-072)", all_ids - data.leak_free),
        ("untrimmed prompts (DEC-065)", all_ids - data.trimmed),
        ("trimmed prompts (DEC-065)", data.trimmed),
    ):
        value = cut(keep)
        if value is not None:
            out[f"{label} (n={len(keep & all_ids)})"] = value
    return out


def _scorer_rows(rq1) -> dict[str, dict]:
    """T2 — the DEC-071 table, every row measured with the scorer report's own code."""
    rows: dict[str, dict] = {}
    for name, per_set in rq1.rows.items():
        cells: dict = {}
        for set_name, metrics in per_set.items():
            suffix = " (leak-free)" if set_name.endswith("/clean") else ""
            for k in (1, 3):
                if k in metrics.recall:
                    cells[f"recall@{k}{suffix}"] = metrics.recall[k]
            if metrics.recall_at_fraction is not None:
                cells[f"recall@20%{suffix}"] = metrics.recall_at_fraction
        if cells:
            rows[name] = cells
    return rows


CASCADE_KEY = "AD-cascade (frozen, tau=0.80)"
PRE_KEY = "AD-pre (04 s3.5's superseded rule, tau=0.00)"


def _shift_rows(rq1, sets: dict[str, SetData]) -> dict:
    """T6 — the frozen scorer's recall@3 on the test sample against the in-domain sets.

    04 section 6.6 asks T6 for "scorer R@3 on WWP-test vs Who&When ... and label-position
    distributions". The recall half is here; the label-position medians are in T1, which already
    reports one per set and is where a reader looks for the shape of a set. The published
    5-fold Who&When reference model is an external number this repository has never computed, so
    it is named as absent rather than approximated.
    """
    full = rq1.rows.get("full scorer (v1, frozen)") or {}
    out: dict = {}
    for set_name in ("val", "routerfit", "testA"):
        metrics = full.get(set_name)
        if metrics is not None and 3 in metrics.recall:
            out[f"frozen scorer recall@3 - {set_name} (n={metrics.n_runs})"] = metrics.recall[3]
    return out


def main_m4(
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    path: Path | None = None,
) -> Path:
    """Run the pre-registered analysis on the test sets and write `reports/m4_results.md`."""
    started = datetime.now(UTC)
    policies = {
        CASCADE_KEY: load_frozen_policy(policy="cascade"),
        PRE_KEY: load_frozen_policy(policy="pre"),
    }
    frozen = policies[CASCADE_KEY]

    headline_sets: dict[str, SetData] = {}
    results: dict[str, SetResult] = {}
    stability: dict[tuple[str, int], SetResult] = {}
    for set_name in TEST_SETS:
        for seed in SEEDS:
            data = load_set(set_name, seed, db_path=db_path, splits_dir=splits_dir)
            analysed = analyse_set(data, policies)
            stability[(set_name, seed)] = analysed
            if seed == HEADLINE_SEED:
                headline_sets[set_name] = data
                results[set_name] = analysed

    from agentdoctor.baselines.run_cue_controls import run_cue_controls

    # val and routerfit come along for T6's shift comparison: the frames are loaded either way,
    # so the marginal cost is the metric, and 04 section 6.6 asks T6 for the scorer's recall on
    # the test sample *against* the in-domain sets. Nothing here reads a test label except testA,
    # which DEC-084 opened.
    rq1 = run_cue_controls(
        db_path=db_path,
        splits_dir=splits_dir,
        eval_sets=("val", "routerfit", "testA"),
        allow_test_sets=True,
    )

    lines: list[str] = [
        "# M4 - test-set results",
        "",
        f"Generated {started.strftime('%Y-%m-%d %H:%M:%S')} UTC. **The test sets were opened "
        "under DEC-084**, and every number below was computed after that decision was committed.",
        "",
        "## How to read this, and what could not be changed after seeing it",
        "",
        f"* **The escalation policy was applied, never refitted.** tau = **{frozen.tau}**, "
        f"cascade = **{frozen.cascade}**, fitted on **{frozen.fitted_on}** with fit seed "
        f"{frozen.fit_seed}; the signal list, the coefficients and the intercept were read from "
        "`configs/frozen.yaml` and `reports/escalation_thresholds.json`, and the loader refuses "
        f"if those two files disagree. Rule: *{frozen.rule}*.",
        "* **The statistics are the pre-registered ones** in `src/agentdoctor/eval/analysis.py`, "
        "written and unit-tested on synthetic data on 17 Dec 2026, before any test label existed. "
        f"Non-inferiority is the lower bound of a paired bootstrap CI clearing "
        f"**{NON_INFERIORITY_MARGIN_POINTS:+.0f} points** (08 section's success criterion).",
        "* **Seed 0 is the headline**, because tau was selected on router-fit seed 0. DEC-033's "
        "other two seeds are reported below as a stability check (DEC-081) and are never pooled "
        "into the headline.",
        "* **Both policies are reported** (04 section 3.7). AD-pre appears at the tau that "
        "04 section 3.5's superseded rule selected - **0.00** - which escalates nothing and is "
        "therefore identical to always-cheap by construction. That is the conflict DEC-082 "
        "resolved, now visible on test data.",
        "* **Costs are list price, grouped by arm and by seed** (DEC-014, DEC-078).",
        "",
    ]

    for set_name, result in results.items():
        data = result.data
        lines += [
            f"## {set_name} (seed {HEADLINE_SEED}, n = {data.n_runs})",
            "",
            f"Cheap arm (A3) ${data.cheap_usd:.6f}/run; strong arm (A4) "
            f"${data.strong_usd:.6f}/run; ratio {data.strong_usd / data.cheap_usd:.1f}x.",
            "",
            "### Routers and references",
            "",
            "| system | step accuracy | $/run | escalation |",
            "|---|---|---|---:|",
        ]
        for name, outcome in {**result.references, **result.policies}.items():
            lines.append(
                f"| {name} | {outcome.accuracy.as_percent()} | "
                f"${outcome.cost_per_run.point:.6f} | {outcome.escalation_rate:.0%} |"
            )
        lines += [
            "",
            "### Non-inferiority against always-strong (the headline)",
            "",
            "| variant | cost as % of strong | delta step acc (points) [95% CI] | McNemar p "
            "| non-inferior? | criterion |",
            "|---|---:|---|---:|---|---|",
        ]
        for item in result.headline:
            lines.append(
                f"| {item.system} | {item.cost_ratio * 100:.1f}% | "
                f"{item.difference_points:+.1f} [{item.lower_bound_points:+.1f}, "
                f"{item.difference.high * 100:+.1f}] | {item.mcnemar.p_value:.4f} | "
                f"{'yes' if item.non_inferior else 'no'} | {item.verdict()} |"
            )
        lines += ["", "### The random-escalation control (DEC-080's precondition)", ""]
        for name, won in result.beats_control.items():
            outcome = result.policies[name]
            control = result.references[f"random@{outcome.escalation_rate:.0%} ({name})"]
            lines.append(
                f"* **{name}**: {outcome.accuracy.as_percent()} against a matched random control "
                f"at {outcome.escalation_rate:.0%} scoring {control.accuracy.as_percent()} - "
                f"**{'beats it' if won else 'does NOT beat it'}**."
            )
        lines += [
            "",
            "### Cost-accuracy curve (F1)",
            "",
            "| system | step accuracy | $/run [95% CI] | escalation |",
            "|---|---|---|---:|",
        ]
        lines += [point.row() for point in result.curve]
        lines += ["", f"Pareto front: {', '.join(result.pareto) or 'none'}", ""]

    lines += [
        "## Seed stability (DEC-081's check, never pooled into the headline)",
        "",
        "| set | seed | AD-cascade accuracy | escalation | $/run | delta vs strong [95% CI] |",
        "|---|---:|---|---:|---|---|",
    ]
    for (set_name, seed), result in stability.items():
        outcome = result.policies[CASCADE_KEY]
        item = next(h for h in result.headline if h.system == CASCADE_KEY)
        lines.append(
            f"| {set_name} | {seed} | {outcome.accuracy.as_percent()} | "
            f"{outcome.escalation_rate:.0%} | ${outcome.cost_per_run.point:.6f} | "
            f"{item.difference_points:+.1f} [{item.lower_bound_points:+.1f}, "
            f"{item.difference.high * 100:+.1f}] |"
        )
    lines.append("")

    lines += [
        "## The pre-declared comparison family (03 section 8.1, Holm-adjusted)",
        "",
        "| variant | baseline | discordant | McNemar p | Holm-adjusted p |",
        "|---|---|---:|---:|---:|",
    ]
    for set_name, result in results.items():
        data = result.data
        variants = {
            f"{name} on {set_name}": _routed_predictions(data, escalate)
            for name, escalate in result.escalation.items()
        }
        baselines = {
            f"B2b always-strong on {set_name}": data.strong,
            f"B2a always-cheap on {set_name}": data.cheap,
        }
        for variant, baseline, test, adjusted in comparison_family(variants, baselines):
            lines.append(
                f"| {variant} | {baseline} | {test.discordant} | "
                f"{test.p_value:.4f} | {adjusted:.4f} |"
            )
    lines.append("")

    systems: dict[str, list] = {}
    costs: dict[str, list] = {}
    for set_name, result in results.items():
        for name, escalate in result.escalation.items():
            systems[f"{name} on {set_name}"] = _routed_predictions(result.data, escalate)
            costs[f"{name} on {set_name}"] = [
                result.data.cheap_usd + (result.data.strong_usd if f else 0.0) for f in escalate
            ]
        systems[f"B2a always-cheap (A3) on {set_name}"] = result.data.cheap
        costs[f"B2a always-cheap (A3) on {set_name}"] = result.data.cheap_cost
        systems[f"B2b always-strong (A4) on {set_name}"] = result.data.strong
        costs[f"B2b always-strong (A4) on {set_name}"] = result.data.strong_cost

    inputs = TableInputs(
        datasets=_dataset_rows(headline_sets),
        scorer_rows=_scorer_rows(rq1),
        systems=systems,
        costs=costs,
        headline=[item for result in results.values() for item in result.headline],
        ablations={
            f"{set_name}: {label}": value
            for set_name, result in results.items()
            for label, value in _ablations(result, CASCADE_KEY).items()
        },
        shift=_shift_rows(rq1, headline_sets),
    )
    lines += ["## Tables T1-T6 (04 section 6.6)", "", render_tables(inputs), ""]

    lines += [
        "## RQ1 - the scorer on Who&When Test A, against every DEC-071 baseline",
        "",
        f"n = {rq1.n_runs.get('testA', 0)} runs, of which "
        f"{rq1.n_runs.get('testA/clean', 0)} are leak-free (DEC-072). Every row is built as a "
        "ranking and measured with the same `evaluate_ranking` and `bootstrap_ci` the scorer "
        "report uses, so the comparison is like for like. The full table is T2 above.",
        "",
        f"Label-leak audit on Test A: {rq1.leaks.get('testA')}" if rq1.leaks.get("testA") else "",
        "",
    ]

    path = path or RESULTS_PATH
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log.info("wrote %s", path, extra={"event": "m4_results", "path": str(path)})
    return path
