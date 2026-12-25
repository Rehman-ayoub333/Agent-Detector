"""DEC-096: router v2 — escalate when the cheap answer disagrees with scorer v2's top step.

**$0. No API call.** Reads stored predictions (the full-log arms A1 and A2), the ledger, and
scorer v2's out-of-fold scores computed locally under DEC-089's cross-validation protocol.

**One attempt, and the rule was committed before the number existed** (DEC-096, 24 Dec 2026).
There is nothing to tune: the gate is an equality test between two step indices, so this script
cannot be re-run with a better threshold — there is no threshold.

**Every figure here is exploratory, and the reason is stronger than "exploratory" usually means.**
Scorer v2 is cross-validated **inside each test set separately** — `top1_by_run` is called with
that set's own runs, so the folds for Test A come from Test A and the folds for Test B come from
Test B. **Every number below therefore used that set's own step labels to fit the scorer that
gates it.** DEC-002 makes Who&When test-only and DEC-089 permits the cross-validation for
diagnosis alone; neither permits reading an in-domain figure produced this way as a result.
**No pre-registered result moves, the frozen τ = 0.80 policy is untouched, and no figure here is
AgentDoctor's performance.**

The honest comparison is **not** "router v2 beats the cheap arm" — escalating anything beats the
cheap arm if the strong arm is better. It is the **rate-matched random control**: escalating the
same share of runs chosen at random. A gate only carries information if it beats that.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentdoctor.paths import CACHE_DIR  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m4 = _load("explore_m4")
v2 = _load("scorer_v2_exploratory")

OUT = REPO / "reports" / "router_v2.md"

#: DEC-096 fixes the **full-log** arms, not the filtered ones. `explore_m4` defaults to A3/A4
#: because that is what the frozen cascade uses; the filtered view is itself built by scorer v1,
#: so routing on scorer v2 over a scorer-v1 view would confound the two scorers.
CHEAP_ARM = "A1"
STRONG_ARM = "A2"
CHEAP_SEED = 0
TEST_SETS = ("testA", "testB")
N_REPEATS = v2.N_REPEATS
RANDOM_DRAWS = 1000


@dataclass
class Repeat:
    """One CV repeat: the gate's decision on every run, and what it bought."""

    seed: int
    escalate: np.ndarray
    accuracy: float
    rate: float
    random_mean: float
    random_low: float
    random_high: float


#: One repeat is a full 5-fold refit, and 2 sets x 10 repeats is 100 of them — more than fits in
#: one invocation here, exactly as `scorer_v2_exploratory` found. Each `(set, seed)` top-1 map is
#: cached so the work accumulates across runs; the key includes the seed, so a cached repeat is the
#: same repeat and not a different one wearing its name.
CACHE = CACHE_DIR / "router_v2_top1.json"


def _cache() -> dict[str, dict[str, int]]:
    import json

    if CACHE.exists():
        return dict(json.loads(CACHE.read_text(encoding="utf-8")))
    return {}


def top1_by_run(runs: list, runs_by_id: dict, *, set_name: str, seed: int) -> dict[str, int]:
    """Scorer v2's out-of-fold top-1 step for every run, under DEC-089's protocol unchanged."""
    import json

    store = _cache()
    key = f"{set_name}:{seed}"
    if key in store:
        return {k: int(v) for k, v in store[key].items()}
    ranks, _notes = v2.v2_cv_ranks(runs, runs_by_id, seed=seed)
    top1 = {r.run_id: int(r.order[0]) for r in ranks if r.order}
    store[key] = top1
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(store), encoding="utf-8")
    print(f"  computed {key}: {len(top1)} runs")
    return top1


def main(argv: list[str] | None = None) -> int:
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db

    sections: list[str] = []
    for set_name in TEST_SETS:
        v2.SUBSET_OF.clear()
        v2.GROUP_OF.clear()
        v2.load_run_metadata(set_name)

        with m4.connect() as conn:
            cheap = m4.arm_answers(conn, set_name, CHEAP_ARM, CHEAP_SEED)
            strong = m4.arm_answers(conn, set_name, STRONG_ARM, None)
        with db.open_db() as conn:
            runs = load_runs_for_set(conn, set_name)
        runs_by_id = {r.run_id: r for r in runs}

        #: Repeat 0's ranks fix the run set: a run v2 cannot rank (no valid labelled step) cannot
        #: be routed either, and dropping it here rather than per repeat keeps every repeat over
        #: the same runs. The count is reported. This is repeat 0 itself, not an extra pass.
        scoreable = set(top1_by_run(runs, runs_by_id, set_name=set_name, seed=v2.SEED))
        shared = tuple(sorted(set(cheap) & set(strong) & scoreable))
        if not shared:
            sections.append(f"## {set_name}\n\nNo run has A1, A2 and a v2 score. Nothing computed.")
            continue

        cheap_correct = np.array([cheap[r]["correct"] for r in shared], dtype=float)
        strong_correct = np.array([strong[r]["correct"] for r in shared], dtype=float)
        with m4.connect() as conn:
            cheap_usd = m4.arm_cost(conn, shared, CHEAP_ARM, CHEAP_SEED, "test_arms")
            strong_usd = m4.arm_cost(conn, shared, STRONG_ARM, 0, "test_arms")

        repeats: list[Repeat] = []
        for repeat in range(N_REPEATS):
            seed = v2.SEED + repeat
            top1 = top1_by_run(runs, runs_by_id, set_name=set_name, seed=seed)
            #: **The rule, exactly as DEC-096 states it.** An abstention or an out-of-range step
            #: is a disagreement: the cheap arm has not named v2's step, so the gate escalates.
            escalate = np.array(
                [
                    (cheap[r]["step"] is None)
                    or bool(cheap[r]["abstain"])
                    or (int(cheap[r]["step"]) != top1.get(r, -1))
                    for r in shared
                ],
                dtype=bool,
            )
            routed = np.where(escalate, strong_correct, cheap_correct)
            draws = m4.random_draws_at_rate(
                cheap_correct, strong_correct, float(escalate.mean()), draws=RANDOM_DRAWS
            )
            repeats.append(
                Repeat(
                    seed=seed,
                    escalate=escalate,
                    accuracy=float(routed.mean()),
                    rate=float(escalate.mean()),
                    random_mean=float(draws.mean()),
                    random_low=float(np.quantile(draws, 0.025)),
                    random_high=float(np.quantile(draws, 0.975)),
                )
            )

        sections.append(
            render_set(
                set_name,
                shared,
                cheap_correct,
                strong_correct,
                cheap_usd,
                strong_usd,
                repeats,
                len(cheap),
            )
        )

    OUT.write_text(header() + "\n".join(sections) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


def header() -> str:
    return (
        "# Router v2 — escalate when the cheap answer disagrees with scorer v2's top step\n"
        "\n"
        "> **POST-HOC, EXPLORATORY, NOT PRE-REGISTERED.** The rule was fixed in **DEC-096 before "
        "this script was run** and there is nothing in it to tune: the gate is an equality test "
        "between two step indices.\n"
        "\n"
        "> 🚨 **READ THIS BEFORE THE TABLES. Scorer v2 is cross-validated INSIDE EACH TEST SET "
        "SEPARATELY, so every figure below used that set's own step labels.** The folds for "
        "`testA` are drawn from `testA` and the folds for `testB` from `testB`; no run is scored "
        "by a model that saw *that run*, but every run is scored by a model fitted on its "
        "neighbours in the same set. **So the in-domain gate accuracy is not a held-out number, "
        "and it must never be compared with the frozen policy's 90.0% on Test B — that figure "
        "read no Test B label at all, and it is the higher of the two in any case.** DEC-002 "
        "makes Who&When test-only; DEC-089 permits this for diagnosis alone. **No pre-registered "
        "result moves, the frozen τ = 0.80 policy is unchanged, and no figure here is "
        "AgentDoctor's performance.**\n"
        "\n"
        "Generated by `scripts/router_v2.py`. **$0, no API call.** Cheap arm **A1** (full log, "
        "seed 0), strong arm **A2** (full log), both as already stored. Scorer v2's scores are "
        "**out of fold** under DEC-089's protocol unchanged: 5 folds grouped by question, PCA and "
        "scaler fitted inside each training fold, frozen LightGBM settings, 10 repeats. Figures "
        "are the mean over repeats with the spread across repeats in brackets; intervals are 95% "
        "percentile bootstraps over runs (10,000 resamples, seed 42).\n"
        "\n"
        "**The comparison that matters is the rate-matched random control**, not the cheap arm. "
        "Escalating any share of runs to a better model raises accuracy; a gate is only "
        "informative if it beats escalating the *same* share chosen at random (04 §3.6).\n"
        "\n"
    )


def render_set(
    set_name: str,
    shared: tuple[str, ...],
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cheap_usd: float,
    strong_usd: float,
    repeats: list[Repeat],
    n_cheap: int,
) -> str:
    acc = np.array([r.accuracy for r in repeats])
    rate = np.array([r.rate for r in repeats])
    rnd = np.array([r.random_mean for r in repeats])
    delta = acc - rnd

    #: The bootstrap is over runs, so it needs one decision vector. The **median repeat by
    #: accuracy** is used rather than the best or the mean, and the spread over repeats is
    #: reported separately — averaging the per-run decisions would invent a router that escalates
    #: a fraction of a run.
    median = repeats[int(np.argsort(acc)[len(acc) // 2])]
    routed = np.where(median.escalate, strong_correct, cheap_correct)
    point, low, high = m4.boot_ci(routed)
    cheap_point, cheap_low, cheap_high = m4.boot_ci(cheap_correct)
    strong_point, strong_low, strong_high = m4.boot_ci(strong_correct)
    oracle = np.maximum(cheap_correct, strong_correct)
    oracle_point, oracle_low, oracle_high = m4.boot_ci(oracle)
    gate_delta = m4.boot_ci(routed - cheap_correct)

    kept_mask = ~median.escalate
    kept_rate = m4.pct(float(cheap_correct[kept_mask].mean())) if kept_mask.any() else "n/a"
    escalated_rate = (
        m4.pct(float(cheap_correct[median.escalate].mean())) if median.escalate.any() else "n/a"
    )
    cost = cheap_usd + rate.mean() * strong_usd
    break_even = 1.0 - cheap_usd / strong_usd if strong_usd else float("nan")

    lines = [
        f"## {set_name}",
        "",
        f"{len(shared)} runs with a stored A1 answer, a stored A2 answer **and** a v2 score "
        f"(of {n_cheap} A1 answers on this set).",
        "",
        "| | accuracy | 95% CI | cost per run |",
        "|---|---:|---:|---:|",
        f"| cheap arm A1 alone | {m4.pct(cheap_point)} | "
        f"{m4.pct(cheap_low)} – {m4.pct(cheap_high)} | ${cheap_usd:.4f} |",
        f"| strong arm A2 alone | {m4.pct(strong_point)} | "
        f"{m4.pct(strong_low)} – {m4.pct(strong_high)} | ${strong_usd:.4f} |",
        f"| **router v2 (DEC-096)** | **{m4.pct(point)}** | {m4.pct(low)} – {m4.pct(high)} | "
        f"${cost:.4f} |",
        f"| random escalation at the same rate | {m4.pct(float(rnd.mean()))} | "
        f"{m4.pct(float(np.mean([r.random_low for r in repeats])))} – "
        f"{m4.pct(float(np.mean([r.random_high for r in repeats])))} | ${cost:.4f} |",
        f"| oracle (escalate only when it helps) | {m4.pct(oracle_point)} | "
        f"{m4.pct(oracle_low)} – {m4.pct(oracle_high)} | — |",
        "",
        "| | value |",
        "|---|---:|",
        f"| escalation rate | **{m4.pct(float(rate.mean()))}** "
        f"(spread over repeats ±{100 * float(rate.std()):.1f}) |",
        f"| accuracy over the 10 CV repeats | {m4.pct(float(acc.mean()))} "
        f"±{100 * float(acc.std()):.1f} |",
        f"| **router − rate-matched random** | **{100 * float(delta.mean()):+.1f} points** "
        f"(±{100 * float(delta.std()):.1f} over repeats) |",
        f"| router − cheap arm (95% CI over runs) | {100 * gate_delta[0]:+.1f} points "
        f"({100 * gate_delta[1]:+.1f} – {100 * gate_delta[2]:+.1f}) |",
        f"| break-even escalation rate `1 − cheap/strong` | {m4.pct(break_even)} |",
        "",
        "### What the gate is actually doing",
        "",
        "The median repeat, split into the runs it kept and the runs it escalated. **This is the "
        "part that explains both sets**, and it is one number: how reliable the cheap answer is "
        "once it agrees with the scorer.",
        "",
        "| | runs | cheap arm correct there |",
        "|---|---:|---:|",
        f"| **kept** (cheap answer = v2's top step) | {int(kept_mask.sum())} | "
        f"**{kept_rate}** |",
        f"| **escalated** (they disagree) | {int(median.escalate.sum())} | {escalated_rate} |",
        f"| all runs | {len(shared)} | {m4.pct(float(cheap_correct.mean()))} |",
        "",
        f"Of the {int(median.escalate.sum())} escalated runs the strong arm is right on "
        f"{int(strong_correct[median.escalate].sum())}; of the {int(kept_mask.sum())} kept "
        f"runs the cheap arm is right on {int(cheap_correct[kept_mask].sum())}.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
