"""End-to-end scorer v1: train, evaluate on val, apply the gate, score, report (M2 E5-E6).

The order matters and is enforced:

1. features (train-only PCA and scaler)
2. train LogReg and sweep the ranker — **train split only**
3. evaluate on **val only**, next to B0 and B0r (DEC-060 blocks test sets)
4. apply the 04 §2.6 gate and **stop if it fails** — DEC-031's fallback is Rehman's call
5. score every run into `step_scores`, including Who&When, because the escalation policy needs
   the signal
6. write `reports/scorer_v1.md`

Step 5 scoring every split is not a contradiction of step 3: storing a score is not measuring
accuracy. DEC-060 forbids the *metric*, not the signal the escalation policy is built on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentdoctor.baselines.position import fit_position_prior
from agentdoctor.data import db
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPORTS_DIR
from agentdoctor.scorer.build import FeatureBuilder, build_features
from agentdoctor.scorer.evaluate import (
    GoodEnoughCheck,
    RunRanking,
    ScorerMetrics,
    check_good_enough,
    evaluate_ranking,
    guard_against_test_sets,
    rank_runs,
    recall_at_every_k,
)
from agentdoctor.scorer.train import (
    GridResult,
    TrainedScorer,
    save_scorer,
    sweep_ranker,
    train_logreg,
)

log = get_logger("scorer.run")

REPORT_PATH = REPORTS_DIR / "scorer_v1.md"
SCORED_SPLITS = ("train", "val", "test", "testA")


@dataclass
class ScorerRun:
    """Everything the report needs."""

    version: str = "v1"
    logreg: TrainedScorer | None = None
    sweep: GridResult | None = None
    best: TrainedScorer | None = None
    metrics: dict[str, ScorerMetrics] = field(default_factory=dict)
    baselines: dict[str, ScorerMetrics] = field(default_factory=dict)
    recall_curves: dict[str, dict[int, float]] = field(default_factory=dict)
    gate: GoodEnoughCheck | None = None
    n_scored_rows: dict[str, int] = field(default_factory=dict)
    feature_rows: dict[str, int] = field(default_factory=dict)
    total_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    n_excluded_unscoreable: int = 0
    shift: Any = None  # ShiftChecks, when --shift-checks is passed


# --------------------------------------------------------------------------- baselines as rankings


def b0_rankings(frame: pd.DataFrame, relative_position: float) -> list[RunRanking]:
    """B0 as a *ranking*: steps ordered by how close they sit to the learned position.

    B0 only ever predicted one step, but recall@k needs a full order, and "closest to the prior
    first" is the faithful extension — it is the same belief, just expressed as a ranking.
    """
    distance = (frame["rel_pos"] - relative_position).abs().to_numpy()
    return rank_runs(frame, -distance)


def b0r_rankings(frame: pd.DataFrame, *, seed: int = 42) -> list[RunRanking]:
    """B0r as a ranking: a seeded random order per run."""
    rng = np.random.default_rng(seed)
    return rank_runs(frame, rng.random(len(frame)))


# --------------------------------------------------------------------------- scoring


def store_scores(
    conn, frame: pd.DataFrame, scores: np.ndarray, version: str
) -> int:
    """Write per-step scores and within-run ranks into `step_scores`.

    The stale-row delete is scoped to the **runs being written**, not to the whole
    `scorer_version`. `run_scorer_v1` calls this once per split with the same version, so a
    version-wide delete made each split wipe the one before it — the table ended up holding only
    the last split in `SCORED_SPLITS`, which is exactly what was found on 15 Dec 2026 (184 testA
    runs present, train/val/test gone). `trim.py` reads this table to build the filtered view, so
    the loss was silent and would have surfaced as a broken A3/A4 in M3.
    """
    working = frame[["run_id", "idx"]].copy()
    working["score"] = scores
    working["rank"] = (
        working.groupby("run_id")["score"].rank(ascending=False, method="first").astype(int)
    )

    conn.executemany(
        "DELETE FROM step_scores WHERE scorer_version = ? AND run_id = ?",
        [(version, str(run_id)) for run_id in working["run_id"].unique()],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO step_scores (run_id, idx, scorer_version, score, rank) "
        "VALUES (?,?,?,?,?)",
        [
            (row.run_id, int(row.idx), version, float(row.score), int(row.rank))
            for row in working.itertuples()
        ],
    )
    conn.commit()
    return len(working)


# --------------------------------------------------------------------------- the run


def run_scorer_v1(
    *,
    version: str = "v1",
    rebuild_features: bool = True,
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    limit: int | None = None,
    shift_checks: bool = False,
) -> ScorerRun:
    """Train, evaluate, gate, score and report."""
    started = time.perf_counter()
    result = ScorerRun(version=version)

    builder, tables = _features(version, rebuild_features, db_path, splits_dir, limit)
    result.feature_rows = {split: len(frame) for split, frame in tables.items()}
    result.n_excluded_unscoreable = int((tables["train"]["step_valid"] == 0).sum())

    train, val = tables["train"], tables["val"]
    guard_against_test_sets(val)  # val is fine; this catches a mix-up early

    # ---- 2. train
    result.logreg = train_logreg(train, builder.scaler, version=version)
    log.info("logreg trained", extra={"event": "logreg_done"})
    result.sweep = sweep_ranker(train, val, version=version)
    result.best = result.sweep.best
    if result.best is None:
        raise RuntimeError("no grid point produced a validation score")

    # ---- 3. evaluate on val only
    for name, scorer in (("logreg", result.logreg), ("lgbm", result.best)):
        scores = (
            scorer.predict(val, scaler=builder.scaler)
            if scorer.kind == "logreg"
            else scorer.predict(val)
        )
        rankings = rank_runs(val, scores)
        result.metrics[name] = evaluate_ranking(rankings, system=name, dataset="val")
        result.recall_curves[name] = recall_at_every_k(rankings, max_k=20)

    prior = _train_prior(db_path, splits_dir)
    for name, rankings in (
        ("B0", b0_rankings(val, prior)),
        ("B0r", b0r_rankings(val)),
    ):
        result.baselines[name] = evaluate_ranking(rankings, system=name, dataset="val")
        result.recall_curves[name] = recall_at_every_k(rankings, max_k=20)

    # ---- 4. the gate
    best_name = max(result.metrics, key=lambda key: result.metrics[key].recall[3].point)
    best_rankings = _rankings_for(result, best_name, val, builder)
    result.gate = check_good_enough(
        best_rankings, b0_recall_at_3=result.baselines["B0"].recall[3].point
    )
    result.peak_rss_mb = max(
        result.logreg.peak_rss_mb if result.logreg else 0.0, result.best.peak_rss_mb
    )

    if not result.gate.passed:
        result.total_seconds = time.perf_counter() - started
        log.warning(
            "good-enough gate FAILED: %s",
            result.gate.summary(),
            extra={"event": "gate_failed"},
        )
        return result

    # ---- 5. score every split, including Who&When (the escalation policy needs the signal)
    with db.open_db(db_path) as conn:
        for split in SCORED_SPLITS:
            frame = tables.get(split)
            if frame is None:
                from agentdoctor.baselines.run_baselines import load_runs_for_set

                runs = load_runs_for_set(conn, split, splits_dir=splits_dir)
                if limit is not None:
                    runs = runs[:limit]
                frame = builder.transform(runs, split=split)
            if frame.empty:
                continue
            scores = (
                result.best.predict(frame)
                if result.best.kind == "lgbm"
                else result.best.predict(frame, scaler=builder.scaler)
            )
            result.n_scored_rows[split] = store_scores(conn, frame, scores, version)

    save_scorer(result.logreg)
    save_scorer(result.best)

    if shift_checks:
        result.shift = run_shift_checks(result, train, val, db_path=db_path)

    result.total_seconds = time.perf_counter() - started
    return result


def _features(version, rebuild, db_path, splits_dir, limit):
    from agentdoctor.scorer.build import read_features

    if not rebuild:
        tables = {
            split: read_features(version, split) for split in ("train", "val", "test")
        }
        if all(frame is not None for frame in tables.values()):
            from agentdoctor.baselines.run_baselines import load_runs_for_set

            with db.open_db(db_path) as conn:
                train_runs = load_runs_for_set(conn, "train", splits_dir=splits_dir)
            builder = FeatureBuilder(version=version).fit(train_runs)
            return builder, tables
        log.info("feature cache incomplete, rebuilding", extra={"event": "features_rebuild"})

    return build_features(
        version=version, db_path=db_path, splits_dir=splits_dir, limit=limit
    )


def _train_prior(db_path, splits_dir) -> float:
    """B0's learned relative position, fitted on train (never on val or test)."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set

    with db.open_db(db_path) as conn:
        train_runs = load_runs_for_set(conn, "train", splits_dir=splits_dir)
    return fit_position_prior(train_runs).relative_position


def _rankings_for(result: ScorerRun, name: str, val: pd.DataFrame, builder) -> list[RunRanking]:
    scorer = result.logreg if name == "logreg" else result.best
    scores = (
        scorer.predict(val, scaler=builder.scaler)
        if scorer.kind == "logreg"
        else scorer.predict(val)
    )
    return rank_runs(val, scores)


# --------------------------------------------------------------------------- shift-risk checks


@dataclass
class ShiftChecks:
    """S1-S3: how much of the scorer's success might be injection artefact (M2 part 5)."""

    length_only: ScorerMetrics | None = None
    full: ScorerMetrics | None = None
    length_only_features: tuple[str, ...] = ()
    relative_k: Any = None  # RelativeK
    lengths: dict[str, Any] = field(default_factory=dict)  # name -> RunLengths

    @property
    def length_gap_at_3(self) -> float | None:
        """Full recall@3 minus length-only recall@3, in points."""
        if self.length_only is None or self.full is None:
            return None
        return (self.full.recall[3].point - self.length_only.recall[3].point) * 100


def who_when_lengths(conn, subset: str) -> list[int]:
    """Run lengths for one Who&When subset, from `runs.n_steps` only — no labels touched."""
    rows = conn.execute(
        "SELECT n_steps FROM runs WHERE source = 'who_when' AND subset = ?", (subset,)
    )
    return [int(row["n_steps"]) for row in rows]


def run_shift_checks(
    result: ScorerRun,
    train: pd.DataFrame,
    val: pd.DataFrame,
    *,
    db_path: Path | None = None,
) -> ShiftChecks:
    """S1 length-only model, S2 relative k, S3 Who&When run lengths. Val only, $0."""
    from agentdoctor.scorer.evaluate import (
        LENGTH_ONLY_FEATURES,
        find_relative_k,
        run_length_shape,
    )
    from agentdoctor.scorer.train import GridPoint, train_ranker_on_features

    checks = ShiftChecks(length_only_features=LENGTH_ONLY_FEATURES)
    guard_against_test_sets(val)

    # ---- S1: the same ranker, length features only
    best = result.best
    point = GridPoint(
        num_leaves=int(best.params["num_leaves"]),
        learning_rate=float(best.params["learning_rate"]),
        min_child_samples=int(best.params["min_child_samples"]),
    )
    length_model = train_ranker_on_features(train, val, point, LENGTH_ONLY_FEATURES)
    length_scores = np.asarray(
        length_model.model.predict(val[list(LENGTH_ONLY_FEATURES)].to_numpy()), dtype=np.float64
    )
    length_rankings = rank_runs(val, length_scores)
    checks.length_only = evaluate_ranking(
        length_rankings, system="lgbm-length-only", dataset="val"
    )
    checks.full = result.metrics.get("lgbm")

    # ---- S2: relative k
    full_rankings = rank_runs(val, best.predict(val))
    checks.relative_k = find_relative_k(full_rankings)

    # ---- S3: Who&When run lengths (no labels)
    with db.open_db(db_path) as conn:
        for subset in ("Algorithm-Generated", "Hand-Crafted"):
            checks.lengths[subset] = run_length_shape(
                who_when_lengths(conn, subset), subset, relative=checks.relative_k
            )
        wwp_val = val.groupby("run_id")["n_steps_run"].first().astype(int).tolist()
        checks.lengths["WWP val (for comparison)"] = run_length_shape(
            wwp_val, "WWP val (for comparison)", relative=checks.relative_k
        )
    return checks


def render_shift_section(
    checks: ShiftChecks, lgbm: ScorerMetrics | None = None
) -> list[str]:
    """The "Shift-risk checks" section appended to `reports/scorer_v1.md`."""
    out: list[str] = []
    add = out.append

    add("## 7. Shift-risk checks")
    add("")
    add(
        "Three checks on how much of the scorer's validation success could be an artefact of how "
        "Who&When Pro's faults were injected, rather than a signal that will survive on natural "
        "failures. **Validation only, no API calls, and no test-set metric** (DEC-060)."
    )
    add("")

    add("### S1 — how far do the length features alone get?")
    add("")
    if checks.length_only and checks.full:
        named = "`, `".join(checks.length_only_features)
        add(f"Same ranker and same hyper-parameters, restricted to `{named}`.")
        add("")
        add("| model | recall@1 | recall@3 |")
        add("|---|---|---|")
        add(
            f"| length features only | {checks.length_only.recall[1].as_percent()} | "
            f"{checks.length_only.recall[3].as_percent()} |"
        )
        add(
            f"| **all 44 features** | {checks.full.recall[1].as_percent()} | "
            f"{checks.full.recall[3].as_percent()} |"
        )
        add("")
        gap = checks.length_gap_at_3
        length_r3 = checks.length_only.recall[3].point
        full_r3 = checks.full.recall[3].point
        if gap is not None and gap < 10:
            add(
                f"**Plainly: this is a warning sign.** Three length features reach "
                f"{length_r3:.1%} at recall@3, only {gap:.1f} points behind the full model's "
                f"{full_r3:.1%}. Most of what the scorer knows is how long a step is, which is "
                "exactly the kind of regularity fault injection creates and natural failures need "
                "not share. Treat the headline numbers as an upper bound."
            )
        else:
            add(
                f"**The length features do not explain the result.** They reach {length_r3:.1%} "
                f"at recall@3, {gap:.1f} points behind the full model's {full_r3:.1%}, so most of "
                "the scorer's advantage comes from elsewhere — the semantic and rule features. "
                "That is the better outcome of this check, though still not proof of transfer."
            )
    else:
        add("Not computed.")
    add("")

    add("### S2 — a relative k instead of a fixed one")
    add("")
    relative = checks.relative_k
    if relative is not None and relative.per_fraction:
        add(
            f"Smallest fraction r whose window `max(2, ceil(r x n))` still covers "
            f"{relative.coverage_required:.0%} of the failures on validation:"
        )
        add("")
        add("| r | recall |")
        add("|---:|---|")
        for fraction, recall in sorted(relative.per_fraction.items()):
            marker = " ←" if relative.fraction == fraction else ""
            add(f"| {fraction:.2f} | {recall:.1%}{marker} |")
        add("")
        if relative.found:
            add(
                f"**Chosen r = {relative.fraction:.2f}** at {relative.recall:.1%} recall. On the "
                f"{relative.median_run_length:.0f}-step validation median that is a window of "
                f"{relative.k_for(int(relative.median_run_length))} steps — but on a 60-step "
                f"Who&When trace it becomes {relative.k_for(60)}, which a fixed k = 2 would never "
                "widen to."
            )
        else:
            add("**No fraction in the grid reached the coverage target.**")
        add("")

        # DEC-067 adopts this as the production width, so the report states what it actually
        # evaluates to at the lengths S3 found, not just at the validation median.
        from agentdoctor.scorer.width import K_FLOOR, K_RATIO, relative_k

        add(
            f"### The adopted width (DEC-067): `k = max({K_FLOOR}, ceil({K_RATIO:.2f} x n_steps))`"
        )
        add("")
        add("| trace length | where it comes from | k |")
        add("|---:|---|---:|")
        landmarks = [
            (6, "WWP validation median — the length k = 2 was tuned on"),
            (32, "Who&When Hand-Crafted **median** (S3)"),
            (123, "Who&When Hand-Crafted **p90** (S3)"),
        ]
        for n_steps, where in landmarks:
            add(f"| {n_steps} | {where} | **{relative_k(n_steps)}** |")
        add("")
        if lgbm is not None and lgbm.recall_at_relative_k is not None:
            fixed_at_3 = lgbm.recall.get(3)
            add(
                f"On validation the adopted width gives **recall@k_rel "
                f"{lgbm.recall_at_relative_k.as_percent()}** while keeping "
                f"**{lgbm.mean_steps_kept:.1%}** of a trace on average (median k = "
                f"{lgbm.median_relative_k:.0f}, mean {lgbm.mean_relative_k:.2f}). "
                + (
                    f"Fixed k = 3 reached {fixed_at_3.as_percent()} on the same runs, so the "
                    "floor of 2 keeps short-trace behaviour unchanged while long traces finally "
                    "get a window proportional to their length."
                    if fixed_at_3
                    else ""
                )
            )
            add("")
            add(
                "The floor matters as much as the ratio: on a 6-step validation trace "
                f"`ceil(0.10 x 6) = 1`, so without `max({K_FLOOR}, ...)` the relative rule would "
                "have been *narrower* than the fixed width it replaces. **No test-set number "
                "appears here (DEC-060).**"
            )
    else:
        add("Not computed.")
    add("")

    add("### S3 — Who&When run lengths and what each filter width would keep")
    add("")
    if checks.lengths:
        add("| subset | runs | median steps | p90 | max | kept at k=2 | kept at relative k |")
        add("|---|---:|---:|---:|---:|---:|---:|")
        for shape in checks.lengths.values():
            add(
                f"| {shape.name} | {shape.n_runs} | {shape.median:.0f} | {shape.p90:.0f} | "
                f"{shape.maximum} | {shape.kept_fixed_k:.1%} | {shape.kept_relative_k:.1%} |"
            )
        add("")
        add(
            "Read from `runs.n_steps` only — no labels were touched. \"Kept\" is the share of a "
            "trace the filtered view would retain, averaged over runs."
        )
        add("")
        hand = checks.lengths.get("Hand-Crafted")
        if hand is not None and hand.n_runs:
            add(
                f"**The mismatch is concrete.** A fixed k = 2 keeps {hand.kept_fixed_k:.1%} of a "
                f"Hand-Crafted trace, whose median is {hand.median:.0f} steps and whose longest is "
                f"{hand.maximum}. The validation median is 6 steps, so k = 2 was tuned on traces "
                "an order of magnitude shorter than the ones it will be applied to. This is the "
                "same train/test shift that put B0 below random on Who&When, arriving now as a "
                "filter-width problem rather than an accuracy one."
            )
    else:
        add("Not computed.")
    add("")
    return out


# --------------------------------------------------------------------------- report


def _interval(metrics: ScorerMetrics, key: int) -> str:
    interval = metrics.recall.get(key)
    return "—" if interval is None else interval.as_percent()


def render_report(result: ScorerRun) -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out: list[str] = []
    add = out.append

    add("# Step scorer v1")
    add("")
    add(f"Generated by `agentdoctor scorer run` on {now}. Milestone 2, part 1.")
    add("")
    add(
        "**No API calls and no cost.** Every number here is on the **validation** split: DEC-060 "
        "forbids computing a scorer metric on `testA`, `testB` or the WWP `test` split until the "
        "results phase, after the escalation-policy freeze, and `guard_against_test_sets` "
        "enforces that in "
        "code."
    )
    add("")

    add("## 1. Validation results")
    add("")
    add(
        "| system | recall@1 | recall@3 | recall@5 | recall@k_rel | recall@20% | MRR | "
        "agent recall@1 |"
    )
    add("|---|---|---|---|---|---|---|---|")
    # DEC-068 makes `length-only` a **mandatory** row, not an optional diagnostic: it is the RQ1
    # baseline that stops a scorer number being read as evidence of semantic understanding.
    rows = ("B0r", "B0", "length-only", "logreg", "lgbm")
    for name in rows:
        if name == "length-only":
            metrics = result.shift.length_only if result.shift else None
        else:
            metrics = result.metrics.get(name) or result.baselines.get(name)
        if metrics is None:
            if name == "length-only":
                # DEC-068 makes this row mandatory, so its absence is stated loudly rather than
                # left as a silently missing line.
                add(
                    "| length-only (RQ1 baseline, DEC-068) | **NOT COMPUTED — re-run with "
                    "`--shift-checks`; DEC-068 requires this row** | | | | | | |"
                )
            continue
        fraction = (
            metrics.recall_at_fraction.as_percent() if metrics.recall_at_fraction else "—"
        )
        relative = (
            metrics.recall_at_relative_k.as_percent() if metrics.recall_at_relative_k else "—"
        )
        mrr = f"{metrics.mrr.point:.3f}" if metrics.mrr else "—"
        agent = (
            metrics.agent_recall_at_1.as_percent() if metrics.agent_recall_at_1 else "n/a"
        )
        label = {
            "logreg": "LogReg",
            "lgbm": "**LGBMRanker**",
            "length-only": "length-only (RQ1 baseline, DEC-068)",
        }.get(name, name)
        add(
            f"| {label} | {_interval(metrics, 1)} | {_interval(metrics, 3)} | "
            f"{_interval(metrics, 5)} | {relative} | {fraction} | {mrr} | {agent} |"
        )
    add("")
    add(
        "Percentages are **point estimate [95% bootstrap CI]**, 10,000 resamples of runs, seed 42 "
        "(DEC-025). `recall@k` is \"the labelled step is in the top k\"; with one positive per run "
        "that is also hit-rate@k. `recall@20%` gives each run a budget of `ceil(0.2 x n)` of its "
        "own length."
    )
    add("")
    add(
        "**`recall@k_rel` is the production width (DEC-067): `k = max(2, ceil(0.10 x n_steps))`, "
        "computed per run** — how much of a trace that width keeps is a property of the width "
        "rather than of any one system, so it is reported once in S2 below. The "
        "**length-only** row is mandatory "
        "(DEC-068): three length features alone, so any gap between it and the ranker is what the "
        "semantic features actually add."
    )
    if result.metrics.get("lgbm") and result.baselines.get("B0"):
        lgbm = result.metrics["lgbm"].recall[3].point
        b0 = result.baselines["B0"].recall[3].point
        add("")
        add(
            f"The ranker's recall@3 is **{lgbm:.1%}** against B0's **{b0:.1%}**, a margin of "
            f"**{(lgbm - b0) * 100:+.1f} points**."
        )
    add("")

    add("## 2. The \"good enough\" check (04 §2.6)")
    add("")
    gate = result.gate
    if gate is None:
        add("Not computed.")
    else:
        add(f"**{'PASS' if gate.passed else 'FAIL'}**")
        add("")
        add("| condition | required | measured | verdict |")
        add("|---|---|---|---|")
        add(
            f"| recall@3 above B0 | +{gate.margin_required * 100:.0f} points | "
            f"{gate.recall_at_3:.1%} vs {gate.b0_recall_at_3:.1%} "
            f"({gate.recall_margin:+.1f}) | {'pass' if gate.margin_passed else 'FAIL'} |"
        )
        add(
            f"| a small k reaching {gate.coverage_required:.0%} recall | "
            f"k ≤ {gate.k_budget:.1f} (40% of the {gate.median_run_length:.0f}-step median) | "
            f"k = {gate.chosen_k if gate.chosen_k else 'none found'}"
            + (f" at {gate.recall_at_chosen_k:.1%}" if gate.chosen_k else "")
            + f" | {'pass' if gate.coverage_passed else 'FAIL'} |"
        )
        add("")
        add(f"**Chosen k: {gate.chosen_k if gate.chosen_k else 'none'}**")
        if gate.passed:
            add("")
            add(
                "### ⚠️ Read this before believing the numbers above"
            )
            add("")
            add(
                "**These are in-domain validation numbers, and the out-of-domain number will be "
                "much lower.** Milestone 1 already measured how large that gap can be: B0's "
                "step-exact accuracy was 36.9% on this same WWP validation split but **2.7% on "
                "Who&When** — a 34-point collapse, because Who&When Pro's injected faults sit at "
                "the end of a trace while natural failures do not (03 §8.3, "
                "`reports/m1_baselines.md`). The scorer sees the same positional features, so it "
                "can exploit the same regularity."
            )
            add("")
            add(
                "That is precisely why DEC-060 holds the test-set numbers back until after the "
                "escalation-policy freeze: a recall@3 of "
                f"{gate.recall_at_3:.0%} here is **not** evidence the scorer will narrow down a "
                "natural failure. The honest claim available today is the *relative* one — the "
                f"ranker beats a position prior by {gate.recall_margin:+.0f} points on in-domain "
                "data — and 03 §8.3's shift measurement is what will turn that into a real result."
            )
        if not gate.passed:
            add("")
            add(
                "⚠️ **The gate failed, so the run stopped here.** Nothing was scored into "
                "`step_scores` and no model was saved. 04 §2.6's failure path is DEC-031, which "
                "is Rehman's decision, not Claude Code's."
            )
    add("")

    if result.recall_curves:
        add("## 3. Recall at every k")
        add("")
        ks = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
        add("| system | " + " | ".join(f"k={k}" for k in ks) + " |")
        add("|---|" + "---|" * len(ks))
        for name in ("B0r", "B0", "logreg", "lgbm"):
            curve = result.recall_curves.get(name)
            if not curve:
                continue
            cells = " | ".join(
                f"{curve.get(k, float('nan')):.1%}" if k in curve else "—" for k in ks
            )
            add(f"| {name} | {cells} |")
        add("")

    add("## 4. The grid")
    add("")
    if result.sweep:
        add(
            "8 settings: `num_leaves {15, 31}` x `learning_rate {0.05, 0.1}` x "
            "`min_child_samples {10, 30}`, `n_estimators` up to 500 with early stopping on "
            "validation NDCG@3, seed 42."
        )
        add("")
        add("| setting | val NDCG@3 | best iteration | seconds |")
        add("|---|---|---:|---:|")
        for label, score, iteration, seconds in result.sweep.table():
            add(f"| {label} | {score} | {iteration} | {seconds} |")
        add("")
        if result.best:
            add(
                f"**Chosen:** `{result.best.params.get('num_leaves')}` leaves, learning rate "
                f"`{result.best.params.get('learning_rate')}`, min_child_samples "
                f"`{result.best.params.get('min_child_samples')}`, stopping at iteration "
                f"{result.best.best_iteration}."
            )
    add("")

    add("## 5. Feature importance (top 15)")
    add("")
    if result.best:
        add("| # | feature | gain |")
        add("|---:|---|---:|")
        importances = result.best.importances(15)
        for position, (name, value) in enumerate(importances, start=1):
            add(f"| {position} | `{name}` | {value:,.0f} |")

        positional = {"rel_pos", "step_idx", "is_last", "is_first", "steps_remaining", "n_steps"}
        ranked = [name for name, _ in importances]
        best_positional = next(
            (position for position, name in enumerate(ranked, 1) if name in positional), None
        )
        add("")
        if best_positional and best_positional > 2:
            add(
                "**This partly answers the warning above.** If the ranker were simply relearning "
                "B0's end-of-trace prior, the positional features would dominate — but the "
                f"highest-ranked positional feature (`{ranked[best_positional - 1]}`) is only "
                f"#{best_positional}, behind semantic and text-shape features. The model is "
                "mostly reading *what a step says and how it is shaped*, not where it sits, which "
                "is the kind of signal that has a chance of transferring to natural failures. It "
                "is weak evidence, not proof: only the test sets can settle it."
            )
        else:
            add(
                "⚠️ **A positional feature is at the very top of the list**, so the ranker may be "
                "relearning B0's end-of-trace prior rather than reading the steps. That would "
                "transfer badly to Who&When; treat the validation numbers with extra caution."
            )
    add("")

    add("## 6. Cost of running it")
    add("")
    add("| item | value |")
    add("|---|---|")
    add(f"| total wall clock | {result.total_seconds:.0f} s |")
    if result.logreg:
        add(f"| LogReg fit | {result.logreg.train_seconds:.1f} s |")
    if result.sweep:
        total = sum(row[3] for row in result.sweep.rows)
        add(f"| ranker grid (8 fits) | {total:.0f} s |")
    add(f"| peak RSS | {result.peak_rss_mb:.0f} MB |")
    add("| API cost | **$0.00** — the scorer makes no LLM calls |")
    add("")
    add("Feature rows: " + ", ".join(
        f"{split} {rows:,}" for split, rows in result.feature_rows.items()
    ) + ".")
    add("")
    add(
        f"{result.n_excluded_unscoreable} train step rows belong to runs whose label cannot be "
        "scored (DEC-053) and are excluded from fitting."
    )
    if result.n_scored_rows:
        add("")
        add("Scores stored in `step_scores`: " + ", ".join(
            f"{split} {rows:,}" for split, rows in result.n_scored_rows.items()
        ) + ".")
        add("")
        add(
            "Who&When is scored too, because the escalation policy needs the signal on every set "
            "it will "
            "route. Storing a score is not measuring accuracy, so this does not breach DEC-060."
        )
    add("")

    if result.shift is not None:
        out.extend(render_shift_section(result.shift, result.metrics.get("lgbm")))

    return "\n".join(out) + "\n"


def write_report(result: ScorerRun, path: Path | None = None) -> Path:
    path = REPORT_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result), encoding="utf-8", newline="\n")
    return path


def main_scorer(
    *,
    version: str = "v1",
    rebuild_features: bool = True,
    limit: int | None = None,
    db_path: Path | None = None,
    shift_checks: bool = False,
) -> ScorerRun:
    """`agentdoctor scorer run`."""
    result = run_scorer_v1(
        version=version,
        rebuild_features=rebuild_features,
        limit=limit,
        db_path=db_path,
        shift_checks=shift_checks,
    )

    print("\n=== SCORER v1 (no LLM, $0) ===")
    for name in ("B0r", "B0", "logreg", "lgbm"):
        metrics = result.metrics.get(name) or result.baselines.get(name)
        if metrics is None:
            continue
        print(
            f"  {name:7s} recall@1 {_interval(metrics, 1):>22s}  "
            f"recall@3 {_interval(metrics, 3):>22s}"
        )
    if result.gate:
        print(f"\ngate: {result.gate.summary()}")
    if result.shift is not None:
        checks = result.shift
        if checks.length_only:
            print(
                f"S1 length-only recall@3 {checks.length_only.recall[3].point:.1%} "
                f"(gap {checks.length_gap_at_3:+.1f} pts)"
            )
        if checks.relative_k is not None and checks.relative_k.found:
            print(f"S2 relative k: r = {checks.relative_k.fraction:.2f}")
    path = write_report(result)
    print(f"report: {path}")
    return result
