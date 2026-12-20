"""Headroom table and an exploratory escalation-policy fit on the calibration set (router-fit).

M3 prep; nothing frozen.

What this does and does not do:

* **Does** build the four reference routers of 04 §3.6 — always-cheap, always-strong, oracle,
  random-at-a-matched-rate — on **router-fit only**, from the A1 seed-0 and A2 predictions that
  are already stored, priced from the ledger's list prices (DEC-014).
* **Does** fit the pre-router and cascade escalation models with 5-fold cross-fitting and sweep τ,
  **labelled exploratory**, to see whether the signals carry anything at all.
* **Does not** freeze τ, write to `configs/frozen.yaml`, touch a test set, or make a single API
  call. The escalation-policy freeze is the 7 Feb 2027 gate (DEC-045) and is Rehman's.

These are the **full-log** arms A1/A2, not the filtered A3/A4 the frozen router design routes
between, because A3/A4 do not exist yet — the filtered view needs the cheap arm to finish. 04
§3.6's "stacking check" explicitly asks for both versions, so this is the first of the two.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from agentdoctor.data import db
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR
from agentdoctor.router.escalation import (
    ROUTERS,
    EscalationModel,
    NotEnoughDataError,
    fit_escalation_model,
)
from agentdoctor.router.references import ReferencePoint, headroom
from agentdoctor.router.signals import (
    CheapAnswer,
    SignalTable,
    build_signal_table,
    scorer_signals,
)
from agentdoctor.router.sweep import (
    CostAccuracyCurve,
    CostModel,
    OperatingPoint,
    choose_operating_point,
    cost_accuracy_curve,
)

log = get_logger("router.run")

REPORT_PATH = REPORTS_DIR / "router_headroom.md"
ROUTER_SET = "routerfit"
CHEAP_ARM, STRONG_ARM = "A1", "A2"
CHEAP_SEED = 0


@dataclass
class RouterRun:
    """Everything the report needs. Exploratory throughout; nothing here is frozen."""

    dataset: str = ROUTER_SET
    n_runs: int = 0
    cost: CostModel | None = None
    cheap_correct: np.ndarray = field(default_factory=lambda: np.zeros(0))
    strong_correct: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_cheap_abstain: int = 0
    references: list[ReferencePoint] = field(default_factory=list)
    table: SignalTable | None = None
    models: dict[str, EscalationModel] = field(default_factory=dict)
    curves: dict[str, CostAccuracyCurve] = field(default_factory=dict)
    operating: dict[str, OperatingPoint] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    total_seconds: float = 0.0


# --------------------------------------------------------------------------- reading the ledger


class AmbiguousArmCost(RuntimeError):
    """A call on these runs is not attributed to an arm, so its cost cannot be assigned."""


#: The two arms this table prices. The headroom comparison is **full-log cheap vs full-log
#: strong**; A3 and A4 are the filtered arms the frozen design routes between and belong to the
#: RQ2 curve, not to this table.
CHEAP_ARM_ID = "A1"
STRONG_ARM_ID = "A2"


def _guard_attributed(conn, run_ids: tuple[str, ...]) -> None:
    """Refuse to price when any relevant call has no arm (DEC-078).

    A NULL `arm` is not a tidy-up job. It means the ledger cannot say which arm paid for that call,
    and averaging it into either arm would put a number in a published table that nothing supports.
    The backfill leaves a row NULL exactly when the `experiments` record does not determine it, so
    this refusal is the designed companion to that honesty.
    """
    placeholders = ",".join("?" * len(run_ids))
    n_null = int(
        conn.execute(
            f"SELECT COUNT(*) FROM llm_calls WHERE status = 'ok' "  # noqa: S608
            f"AND purpose = 'routerfit_arms' AND arm IS NULL AND run_id IN ({placeholders})",
            run_ids,
        ).fetchone()[0]
    )
    if n_null:
        raise AmbiguousArmCost(
            f"{n_null} call(s) on these runs have no `arm` recorded, so their cost cannot be "
            "assigned to an arm. Run `agentdoctor data backfill-arm` (DEC-078); any row it leaves "
            "NULL is one the experiments record does not determine, and must be resolved before "
            "this table can be priced."
        )


def arm_costs(
    conn,
    run_ids: tuple[str, ...],
    *,
    cheap_arm: str = CHEAP_ARM_ID,
    strong_arm: str = STRONG_ARM_ID,
) -> CostModel:
    """Mean per-run list price of the cheap and strong arms on this set.

    The arms default to the **full-log** pair (A1/A2) this headroom table compares, and the
    calibration fit passes the **filtered** pair (A3/A4) — the arms the frozen policy actually
    routes between. Which pair is priced is therefore always explicit at the call site, which is
    the lesson of DEC-078: the ledger is grouped by arm precisely so that two arms sharing a model
    can never be averaged together.

    List price, not billed (DEC-014): the cheap arm runs on Groq's free tier and bills $0, and a
    cost-accuracy curve drawn against $0 would say routing is free.

    Grouped by **arm**, not by model (DEC-078). Grouping by model was unambiguous only while each
    role had one arm with data; A4 completing on this set on 18 Dec 2026 ended that, since A2 and
    A4 are both `claude-sonnet-5-5` under `purpose = 'routerfit_arms'` over the same `run_id`s. A
    per-model mean then averaged 200 calls over 100 runs and reported the full-log strong arm at
    nearly twice its real cost — silently, into a table the README and the paper both quote.
    """
    _guard_attributed(conn, run_ids)
    placeholders = ",".join("?" * len(run_ids))
    rows = conn.execute(
        f"SELECT arm, SUM(list_price_usd) AS total, COUNT(DISTINCT run_id) AS n_runs "  # noqa: S608
        f"FROM llm_calls WHERE status = 'ok' AND purpose = 'routerfit_arms' "
        f"AND arm IN (?, ?) AND run_id IN ({placeholders}) GROUP BY arm",
        (cheap_arm, strong_arm, *run_ids),
    ).fetchall()

    cheap = strong = 0.0
    for row in rows:
        per_run = float(row["total"]) / max(int(row["n_runs"]), 1)
        if str(row["arm"]) == strong_arm:
            strong = per_run
        elif str(row["arm"]) == cheap_arm:
            cheap = per_run
    if not cheap or not strong:
        missing = cheap_arm if not cheap else strong_arm
        raise RuntimeError(
            f"ledger has no {missing} routerfit cost; the cost model cannot be priced"
        )
    return CostModel(cheap_usd=cheap, strong_usd=strong)


def _answers(conn, run_ids: tuple[str, ...], system: str, seed: int | None):
    placeholders = ",".join("?" * len(run_ids))
    seed_clause = "" if seed is None else " AND p.seed = ?"
    params: tuple = (system, *run_ids) if seed is None else (system, *run_ids, seed)
    return conn.execute(
        f"SELECT p.run_id, p.step, p.confidence, p.abstain, l.step AS true_step, "  # noqa: S608
        f"l.step_valid FROM predictions p JOIN labels l ON l.run_id = p.run_id "
        f"WHERE p.system = ? AND p.run_id IN ({placeholders}){seed_clause}",
        params,
    ).fetchall()


def cheap_answers(
    conn, run_ids: tuple[str, ...], *, seed: int = CHEAP_SEED, system: str = CHEAP_ARM
):
    """The cheap arm's answers as the escalation policy sees them, scored against the labels.

    `system` is A1 for the headroom table's full-log comparison and A3 for the calibration fit.
    """
    out: dict[str, CheapAnswer] = {}
    for row in _answers(conn, run_ids, system, seed):
        abstained = bool(row["abstain"])
        step = None if row["step"] is None else int(row["step"])
        out[str(row["run_id"])] = CheapAnswer(
            run_id=str(row["run_id"]),
            step=step,
            confidence=float(row["confidence"] or 0.0),
            abstained=abstained,
            # DEC-053: an unscoreable label means no system can be right on that run.
            correct=bool(
                not abstained
                and step is not None
                and int(row["step_valid"]) == 1
                and step == int(row["true_step"])
            ),
        )
    return out


def strong_correctness(
    conn, run_ids: tuple[str, ...], *, system: str = STRONG_ARM, seed: int | None = None
) -> dict[str, bool]:
    """Whether the strong arm was step-exact correct, per run. A2 full-log, A4 filtered."""
    return {
        str(row["run_id"]): bool(
            not row["abstain"]
            and row["step"] is not None
            and int(row["step_valid"]) == 1
            and int(row["step"]) == int(row["true_step"])
        )
        for row in _answers(conn, run_ids, system, seed)
    }


def compute_scorer_signals(
    runs,
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    version: str = "v1",
):
    """The scorer's per-run signals (top-1 probability, margin, entropy, shape), from the freeze.

    Deliberately *not* read from `step_scores`: that table turned out to hold only the last split
    written (see the note in `scorer.run_scorer.store_scores`), so router-fit had no rows at all on
    15 Dec 2026. Recomputing from the stored model is both correct and independent of whether that
    table has been rebuilt yet.

    The feature builder is fitted on `train` and the router-fit runs are transformed as `val`,
    because that is the split they live in — transforming them as anything else would hand the
    builder a different normalisation than the frozen booster was trained against.
    """
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.baselines.run_cue_controls import load_frozen_scorer
    from agentdoctor.scorer.build import FeatureBuilder

    with db.open_db(db_path) as conn:
        train_runs = load_runs_for_set(conn, "train", splits_dir=splits_dir)
    builder = FeatureBuilder(version=version).fit(train_runs)
    frame = builder.transform(runs, split="val")
    booster, features = load_frozen_scorer()
    scores = np.asarray(booster.predict(frame[list(features)].to_numpy()), dtype=np.float64)
    return scorer_signals(frame, scores)


# --------------------------------------------------------------------------- the run


def run_router_headroom(
    *,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    version: str = "v1",
    resamples: int = 10_000,
    seed: int = 42,
) -> RouterRun:
    """Build the headroom table and the exploratory policy fit on the calibration set."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data.splits import read_split

    started = time.perf_counter()
    result = RouterRun()
    run_ids = tuple(read_split(ROUTER_SET, splits_dir))

    with db.open_db(db_path) as conn:
        result.cost = arm_costs(conn, run_ids)
        cheap = cheap_answers(conn, run_ids, seed=CHEAP_SEED)
        strong = strong_correctness(conn, run_ids)
        runs = load_runs_for_set(conn, ROUTER_SET, splits_dir=splits_dir)

    shared = sorted(set(cheap) & set(strong))
    result.n_runs = len(shared)
    result.cheap_correct = np.array([cheap[r].correct for r in shared], dtype=bool)
    result.strong_correct = np.array([strong[r] for r in shared], dtype=bool)
    result.n_cheap_abstain = sum(cheap[r].abstained for r in shared)

    result.references = headroom(
        result.cheap_correct,
        result.strong_correct,
        result.cost,
        cascade=False,
        seed=seed,
        resamples=resamples,
    )

    # ---- scorer signals, computed in memory from the frozen booster.
    signals = compute_scorer_signals(
        runs, db_path=db_path, splits_dir=splits_dir, version=version
    )
    result.table = build_signal_table(signals, cheap)

    # ---- exploratory fit: cross-fitted p̂, τ sweep, operating point. Not frozen.
    for router in ROUTERS:
        try:
            model = fit_escalation_model(result.table, router, seed=seed)
        except NotEnoughDataError as error:
            result.skipped[router] = str(error)
            continue
        result.models[router] = model

        order = {run_id: i for i, run_id in enumerate(shared)}
        index = np.array([order[r] for r in model.run_ids if r in order], dtype=int)
        probability = np.array(
            [p for p, r in zip(model.oof_probability, model.run_ids, strict=True) if r in order],
            dtype=np.float64,
        )
        curve = cost_accuracy_curve(
            probability,
            cheap_correct=result.cheap_correct[index],
            strong_correct=result.strong_correct[index],
            cost=result.cost,
            cascade=(router == "cascade"),
            name=router,
            dataset=ROUTER_SET,
        )
        result.curves[router] = curve
        result.operating[router] = choose_operating_point(
            curve.points, strong_accuracy=float(result.strong_correct[index].mean())
        )

    result.total_seconds = time.perf_counter() - started
    return result


# --------------------------------------------------------------------------- the report


def render_report(result: RouterRun) -> str:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    cost = result.cost or CostModel(0.0, 0.0)
    lines = [
        "# Escalation headroom on the calibration set (router-fit) — "
        "**exploratory, not frozen**",
        "",
        f"Generated {stamp} · `agentdoctor router headroom` · **$0.00, no API call**.",
        "",
        "> **Nothing in this report is frozen.** No τ is written to `configs/frozen.yaml`, no "
        "test set is touched (DEC-060), and the escalation-policy freeze remains the 7 Feb 2027 "
        "gate "
        "(DEC-045, ADR-5). Every number is on `routerfit` and is reused from predictions that "
        "were already paid for.",
        "",
        "> **These are the full-log arms A1/A2, not the filtered A3/A4** the frozen design routes "
        "between. A3/A4 need the cheap arm to finish. 04 §3.6's stacking check asks for both "
        "versions; this is the first.",
        "",
        "## 1. What this is built from",
        "",
        f"- **{result.n_runs} calibration-set (router-fit) runs** with both a cheap "
        f"(`{CHEAP_ARM}`, seed "
        f"{CHEAP_SEED}) and a strong (`{STRONG_ARM}`) answer stored.",
        f"- **Cheap arm: {result.cheap_correct.sum()} of {result.n_runs} step-exact** "
        f"({result.cheap_correct.mean():.1%}), with {result.n_cheap_abstain} abstention(s).",
        f"- **Strong arm: {result.strong_correct.sum()} of {result.n_runs} step-exact** "
        f"({result.strong_correct.mean():.1%}).",
        f"- **Per-run list price from the ledger (DEC-014): cheap ${cost.cheap_usd:.6f}, strong "
        f"${cost.strong_usd:.6f}** — the strong arm costs **{cost.ratio:.1f}x** the cheap one.",
        "",
        "## 2. Headroom table (04 §3.6)",
        "",
        "Step-exact accuracy with a percentile bootstrap 95% CI over runs "
        "(DEC-025, 10,000 resamples). Cost is the mean list price per run.",
        "",
        "| policy | step accuracy | escalation rate | $ / run | % of always-strong cost | what it "
        "is |",
        "|---|---|---:|---:|---:|---|",
    ]

    strong_ref = next(
        (ref for ref in result.references if ref.name == "always-strong"), None
    )
    for ref in result.references:
        share = f"{ref.cost_percent_of(strong_ref):.1f}%" if strong_ref else "—"
        lines.append(
            f"| {ref.name} | {ref.accuracy.as_percent()} | {ref.escalation_rate:.0%} "
            f"| ${ref.cost_per_run:.6f} | {share} | {ref.note} |"
        )

    lines += ["", *_headroom_reading(result), "", *_exploratory_section(result)]
    lines += [
        "## 5. What is still missing before the escalation policy can be fitted for real",
        "",
        "1. **A3** — the cheap filtered arm, and now the *only* missing input for a real fit on "
        "this set. **A4 was completed on 18 Dec 2026: 100/100, 1 abstention, $0.5718.** A3 needs "
        "3 free-tier days, which cannot overlap the cheap arm's own daily run because they draw "
        "on the same Groq quota.",
        "2. **Three cheap seeds** (DEC-033). Everything here is seed 0, so none of it speaks to "
        "the cheap arm's stability.",
        "3. ~~`step_scores` rebuilt for every split.~~ **Done 15 Dec 2026 (DEC-073).** The table "
        "held only `testA`; it now carries 48,146 rows over all 6,418 runs, rebuilt by **loading** "
        "the frozen scorer rather than retraining it, so `trim.py` can build the filtered view. "
        "This report does not depend on that table either way — it computes the scorer signals in "
        "memory from the same frozen booster.",
        "",
        f"Wall clock {result.total_seconds:.1f} s. Cost $0.00.",
    ]
    return "\n".join(lines) + "\n"


def _headroom_reading(result: RouterRun) -> list[str]:
    """What the four references mean, computed rather than asserted."""
    by_name = {ref.name: ref for ref in result.references}
    cheap = by_name.get("always-cheap")
    strong = by_name.get("always-strong")
    oracle = by_name.get("oracle policy")
    random_ref = next(
        (ref for ref in result.references if ref.name.startswith("random policy")), None
    )
    if not (cheap and strong and oracle and random_ref):
        return ["### Reading", "", "Not all four references were built."]

    gap = (strong.accuracy.point - cheap.accuracy.point) * 100
    oracle_gain = (oracle.accuracy.point - strong.accuracy.point) * 100
    lines = [
        "### Reading",
        "",
        f"- **The gap routing has to work with is {gap:+.1f} points** "
        f"({cheap.accuracy.as_percent()} cheap vs {strong.accuracy.as_percent()} strong). "
        "That gap, not the absolute accuracy, is the whole budget RQ2 can spend.",
        f"- **The oracle reaches {oracle.accuracy.as_percent()} at "
        f"{oracle.cost_percent_of(strong):.1f}% of always-strong cost**, escalating "
        f"{oracle.escalation_rate:.0%} of runs — "
        f"{oracle_gain:+.1f} points *above* always-strong, because the cheap arm gets some runs "
        "the strong arm misses. A real policy cannot reach this; it is the ceiling.",
        f"- **Random at the same {random_ref.escalation_rate:.0%} rate reaches "
        f"{random_ref.accuracy.as_percent()}.** A fitted policy must beat *this*, not "
        "always-cheap, or it has spent money to learn nothing (arXiv:2610.07354).",
    ]
    if oracle.accuracy.low <= random_ref.accuracy.high:
        lines.append(
            "- ⚠️ **The oracle's and the random control's intervals overlap at n = "
            f"{result.n_runs}**, so the calibration set alone cannot separate a good policy from a "
            "lucky one. ADR-5's revisit trigger (val CI width > 20 points → grow the "
            "calibration set to 150) is "
            "the relevant rule, and this is evidence for it."
        )
    return lines


def _target_caveat(result: RouterRun) -> list[str]:
    """How much of "target met" is the policy, and how much is the cheap arm already being close.

    The 90%-of-strong rule can be satisfied by escalating almost nothing when the cheap arm is
    already near the strong arm, which is exactly the situation here. Saying "yes" without this
    arithmetic would be the most misleading true sentence in the report.
    """
    by_name = {ref.name: ref for ref in result.references}
    cheap = by_name.get("always-cheap")
    random_ref = next(
        (ref for ref in result.references if ref.name.startswith("random policy")), None
    )
    if cheap is None or not result.operating:
        return []

    cheap_point = cheap.accuracy.point
    lines = ["### How much of that is the escalation policy?", ""]
    for router, operating in result.operating.items():
        point = operating.point
        if point is None:
            continue
        gain = (point.accuracy - cheap_point) * 100
        share = cheap_point / operating.target_accuracy if operating.target_accuracy else 0.0
        lines.append(
            f"- **{router}**: the 90%-of-strong bar is "
            f"{operating.target_accuracy:.1%}, and **always-cheap alone already reaches "
            f"{share:.1%} of it** ({cheap_point:.1%}). This policy clears the bar by escalating "
            f"{point.escalation_rate:.0%} of runs for **{gain:+.1f} points** over always-cheap. "
            "So the rule is satisfied, but almost all of the accuracy is the cheap arm's, not the "
            "routing."
        )
        if random_ref is not None and point.accuracy <= random_ref.accuracy.high:
            lines.append(
                f"  - ⚠️ Its {point.accuracy:.1%} sits **inside** the random control's interval "
                f"({random_ref.accuracy.as_percent()}), so on this set it is not distinguishable "
                "from escalating at random. Treat it as *no evidence that the signals work*, not "
                "as evidence that they do."
            )
    lines.append("")
    return lines


def _exploratory_section(result: RouterRun) -> list[str]:
    lines = [
        "## 3. Exploratory escalation models (04 §3.3-3.5) — **not frozen**",
        "",
        "L2 logistic regression, target = *is the cheap answer step-exact correct*, 5-fold "
        "cross-fitting so every run's p̂ is out-of-fold, τ swept 0 to 1 in steps of 0.01. The "
        "operating-point rule is 04 §3.5's: the cheapest τ keeping ≥ 90% of the strong arm's "
        "accuracy on this set.",
        "",
    ]
    if not result.models:
        for router, reason in result.skipped.items():
            lines += [f"- **{router} policy: not fitted.** {reason}", ""]
        return lines

    lines += [
        "| policy | signals | τ | escalation rate | step accuracy | $ / run | target met? |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for router, operating in result.operating.items():
        model = result.models[router]
        point = operating.point
        if point is None:
            lines.append(f"| {router} | {len(model.signals)} | — | — | — | — | no curve |")
            continue
        verdict = "yes" if operating.target_met else "**NO — fallback used**"
        lines.append(
            f"| {router} | {len(model.signals)} | {point.tau:.2f} "
            f"| {point.escalation_rate:.0%} | {point.accuracy:.1%} "
            f"| ${point.cost_per_run:.6f} | {verdict} |"
        )

    lines += ["", *_target_caveat(result), "### What the coefficients say", ""]
    for router, model in result.models.items():
        ordered = sorted(model.coefficients.items(), key=lambda item: -abs(item[1]))
        lines.append(
            f"- **{router}**: "
            + ", ".join(f"`{name}` {value:+.2f}" for name, value in ordered)
            + f" (intercept {model.intercept:+.2f})"
        )
    lines += [
        "",
        "A positive coefficient raises P(the cheap answer is correct), i.e. argues *against* "
        "escalating.",
        "",
        "## 4. Why none of this is frozen",
        "",
        f"- **n = {result.n_runs}**, one seed, and the operating point is read off a curve built "
        "from the same 100 runs the model was cross-fitted on. Cross-fitting removes the "
        "in-fold optimism of each p̂; it does not remove the optimism of choosing τ on the same "
        "set.",
        "- The arms are **A1/A2 (full log)**, not the **A3/A4 (filtered)** pair the frozen design "
        "routes between, so even a good τ here is not the τ the design needs.",
        "- ADR-5 fixes the freeze at **7 Feb 2027** and makes it Rehman's gate. This report "
        "exists to show whether the signals carry anything, not to pre-empt that.",
        "",
    ]
    return lines


def write_report(result: RouterRun, path: Path | None = None) -> Path:
    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result), encoding="utf-8", newline="\n")
    log.info("wrote %s", path.name, extra={"event": "router_report"})
    return path


def main_router_headroom(
    *, db_path: Path | None = None, splits_dir: Path | None = None
) -> RouterRun:
    result = run_router_headroom(db_path=db_path, splits_dir=splits_dir)
    write_report(result)
    return result
