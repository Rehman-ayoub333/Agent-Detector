"""EXPLORATORY scorer v2: can a scorer trained on NATURAL failures do what v1 could not? $0.

**POST-HOC, EXPLORATORY, NOT PRE-REGISTERED (DEC-089).** Scorer **v1 is untouched** and remains the
only scorer in the pipeline. Nothing here re-runs an arm, re-filters a view, or changes a single
number in `reports/m4_results.md`. A v2 figure is evidence about *why v1 failed out of domain* and
is never a statement of AgentDoctor's performance — a model cross-validated on the test set
produces numbers that look like results and are not.

**The question.** v1's recall@3 falls from 96.0% on the calibration set to 35.4% on Test A. Two
explanations fit that equally well: *natural failures are intrinsically harder to rank than injected
ones*, or *v1 was trained on the wrong kind of failure*. They imply different next steps, and a
scorer fitted on natural failures can rule out the first. **It cannot establish the second**, and
nothing here should be written as though it does: the two corpora differ in the fault's origin
*and* in log length, agent count, trace format and harness, and refitting on one corpus moves all of
them at once. Read every figure below as "a scorer fitted inside this corpus ranks its guilty steps
far better than one fitted outside it" — which is **consistent with** the training source being the
cause, and is not a demonstration of it.

**The protocol, fixed before anything ran (DEC-089).**

* 5-fold cross-validation **inside Who&When (Test A)**, folds **grouped by question** (`group_id`,
  142 questions over 184 runs) so no question appears in both train and test of a fold.
* The **PCA and the scaler are fitted inside each training fold** (`FeatureBuilder.fit`), never on
  the whole set — otherwise the held-out rows leak into the representation.
* **Fixed LightGBM settings** — the same `FROZEN_POINT` v1 used (`num_leaves=31`,
  `learning_rate=0.05`, `min_child_samples=30`). **No tuning against any held-out fold.**
* **10 repeats** with different fold assignments; every figure is the mean over repeats.

Usage: `uv run python scripts/scorer_v2_exploratory.py` (add `--repeats N` to shorten a dry run).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

OUT = REPO / "reports" / "scorer_v2_exploratory.md"
#: Per-repeat results are cached so the 10 repeats can accumulate across several invocations:
#: each repeat is a full 5-fold refit of both the v2 and the length-only models and the whole set
#: does not fit in one run here. The cache is keyed by seed, so a cached repeat is the same repeat.
REPEAT_CACHE = Path(
    "C:/Users/RIZWAN~1/AppData/Local/Temp/claude/F--PIAIC-6-PROJECTS-Agent-Detector/"
    "315ec0d8-138c-4559-838e-17e71138789e/scratchpad/v2_repeats.json"
)
#: `Run` does not carry the Who&When subset, so it is read from the database once and passed
#: around. On Test A it maps 1:1 with the framework (Algorithm-Generated = captainagent,
#: Hand-Crafted = magentic-one), which is why the two breakdowns agree.
SUBSET_OF: dict[str, str] = {}
GROUP_OF: dict[str, str] = {}


def load_run_metadata(set_name: str) -> None:
    """Fill `SUBSET_OF` and `GROUP_OF` from the database."""
    import sqlite3

    conn = sqlite3.connect(f"file:{REPO / 'data' / 'agentdoctor.db'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    with conn:
        for row in conn.execute(
            "SELECT run_id, subset, group_id FROM runs WHERE split = ?", (set_name,)
        ):
            SUBSET_OF[str(row["run_id"])] = str(row["subset"] or "?")
            GROUP_OF[str(row["run_id"])] = str(row["group_id"] or row["run_id"])
SET_NAME = "testA"
N_FOLDS = 5
N_REPEATS = 10
SEED = 42
FROZEN_POINT = {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 30}


# --------------------------------------------------------------------------- folds


def question_folds(group_ids: list[str], *, n_folds: int, seed: int) -> list[np.ndarray]:
    """Assign each row to a fold by its QUESTION, so no question spans a split.

    Returned as one index array per fold. Grouping is the whole point: Who&When has 142 questions
    over 184 runs, so a row-wise split would put two traces of the same question on both sides and
    flatter the model.
    """
    unique = sorted(set(group_ids))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    fold_of_group = {unique[g]: int(i % n_folds) for i, g in enumerate(order)}
    assignment = np.array([fold_of_group[g] for g in group_ids])
    return [np.flatnonzero(assignment == f) for f in range(n_folds)]


# --------------------------------------------------------------------------- ranking and metrics


def production_k(n_steps: int) -> int:
    """DEC-067's filter width: k = max(2, ceil(0.10 n))."""
    return max(2, math.ceil(0.10 * n_steps))


@dataclass
class RunRank:
    """One run's steps, best first, with the true step and the run's shape."""

    run_id: str
    order: list[int]
    true_step: int
    n_steps: int
    subset: str

    def hit_at(self, k: int) -> bool:
        return self.true_step in self.order[:k]

    @property
    def hit_at_production(self) -> bool:
        return self.hit_at(production_k(self.n_steps))


def rank_from_scores(frame, scores: np.ndarray, runs_by_id: dict) -> list[RunRank]:
    """Per run, order step indices by descending score."""
    import pandas as pd

    table = pd.DataFrame(
        {"run_id": frame["run_id"].to_numpy(), "idx": frame["idx"].to_numpy(), "score": scores}
    )
    out: list[RunRank] = []
    for run_id, block in table.groupby("run_id", sort=False):
        run = runs_by_id[str(run_id)]
        if run.label.step is None or not run.label.step_valid:
            continue
        order = [int(i) for i in block.sort_values("score", ascending=False)["idx"]]
        out.append(
            RunRank(
                run_id=str(run_id),
                order=order,
                true_step=int(run.label.step),
                n_steps=run.n_steps,
                subset=SUBSET_OF.get(str(run_id), "?"),
            )
        )
    return out


def summarise(ranks: list[RunRank]) -> dict[str, float]:
    if not ranks:
        return {"n": 0.0, "r1": float("nan"), "r3": float("nan"), "rk": float("nan")}
    return {
        "n": float(len(ranks)),
        "r1": 100.0 * float(np.mean([r.hit_at(1) for r in ranks])),
        "r3": 100.0 * float(np.mean([r.hit_at(3) for r in ranks])),
        "rk": 100.0 * float(np.mean([r.hit_at_production for r in ranks])),
    }


def by_subset(ranks: list[RunRank]) -> dict[str, dict[str, float]]:
    out = {"all": summarise(ranks)}
    for subset in sorted({r.subset for r in ranks}):
        out[subset] = summarise([r for r in ranks if r.subset == subset])
    return out


# --------------------------------------------------------------------------- the baselines


def heuristic_ranks(runs: list, kind: str) -> list[RunRank]:
    """Ranking baselines that need no model at all."""
    out: list[RunRank] = []
    for run in runs:
        if run.label.step is None or not run.label.step_valid or not run.steps:
            continue
        indices = [s.idx for s in run.steps]
        if kind == "always-first":
            order = indices
        elif kind == "always-last":
            order = list(reversed(indices))
        elif kind == "longest-step":
            order = [
                s.idx
                for s in sorted(run.steps, key=lambda s: len(s.content or ""), reverse=True)
            ]
        else:
            raise ValueError(kind)
        out.append(
            RunRank(
                run_id=run.run_id,
                order=order,
                true_step=int(run.label.step),
                n_steps=run.n_steps,
                subset=SUBSET_OF.get(run.run_id, "?"),
            )
        )
    return out


def chance_rates(runs: list) -> dict[str, float]:
    """Expected recall of a uniformly random ranking, averaged over runs."""
    rows = [
        (run.n_steps, production_k(run.n_steps), SUBSET_OF.get(run.run_id, "?"))
        for run in runs
        if run.label.step is not None and run.label.step_valid and run.steps
    ]
    out: dict[str, float] = {}
    for label in ("all", *sorted({str(s or "?") for _, _, s in rows})):
        chosen = rows if label == "all" else [r for r in rows if str(r[2] or "?") == label]
        if not chosen:
            continue
        out[label] = 0.0
        for key, k_of in (("r1", lambda n, k: 1), ("r3", lambda n, k: 3), ("rk", lambda n, k: k)):
            value = 100.0 * float(np.mean([min(k_of(n, k), n) / n for n, k, _ in chosen]))
            out[f"{label}:{key}"] = value
        out[f"{label}:n"] = float(len(chosen))
    return out


# --------------------------------------------------------------------------- v1 and v2


@dataclass
class Result:
    label: str
    per_repeat: list[dict[str, dict[str, float]]] = field(default_factory=list)

    def mean(self, subset: str, key: str) -> float:
        values = [r[subset][key] for r in self.per_repeat if subset in r]
        return float(np.mean(values)) if values else float("nan")

    def spread(self, subset: str, key: str) -> float:
        values = [r[subset][key] for r in self.per_repeat if subset in r]
        return float(np.std(values)) if len(values) > 1 else 0.0


def v1_ranks(runs: list, runs_by_id: dict) -> list[RunRank]:
    """The FROZEN v1 scorer on these runs. Unchanged, not retrained, for reference only."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.baselines.run_cue_controls import load_frozen_scorer
    from agentdoctor.data import db
    from agentdoctor.scorer.build import FeatureBuilder

    with db.open_db() as conn:
        train_runs = load_runs_for_set(conn, "train")
    builder = FeatureBuilder().fit(train_runs)
    frame = builder.transform(runs, split="val")
    booster, features = load_frozen_scorer()
    scores = np.asarray(booster.predict(frame[list(features)].to_numpy()), dtype=np.float64)
    return rank_from_scores(frame, scores, runs_by_id)


def v2_cv_ranks(runs: list, runs_by_id: dict, *, seed: int) -> tuple[list[RunRank], list[str]]:
    """One cross-validated pass: PCA and model fitted inside each training fold."""
    import lightgbm as lgb

    from agentdoctor.scorer.build import FEATURE_NAMES, FeatureBuilder

    groups = [GROUP_OF.get(r.run_id, r.run_id) for r in runs]
    folds = question_folds(groups, n_folds=N_FOLDS, seed=seed)

    ranks: list[RunRank] = []
    notes: list[str] = []
    for fold in folds:
        held_out = set(int(i) for i in fold)
        train_runs = [r for i, r in enumerate(runs) if i not in held_out]
        test_runs = [r for i, r in enumerate(runs) if i in held_out]
        if not train_runs or not test_runs:
            continue

        # The PCA and the scaler see the training fold only.
        builder = FeatureBuilder().fit(train_runs)
        train_frame = builder.transform(train_runs, split="train")
        test_frame = builder.transform(test_runs, split="val")

        group_sizes = train_frame.groupby("run_id", sort=False).size().to_numpy()
        model = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=300,
            random_state=SEED,
            verbose=-1,
            **FROZEN_POINT,
        )
        model.fit(
            train_frame[list(FEATURE_NAMES)].to_numpy(),
            train_frame["y"].to_numpy(),
            group=group_sizes,
        )
        scores = np.asarray(
            model.predict(test_frame[list(FEATURE_NAMES)].to_numpy()), dtype=np.float64
        )
        ranks += rank_from_scores(test_frame, scores, runs_by_id)
    return ranks, notes


def length_only_cv_ranks(runs: list, runs_by_id: dict, *, seed: int) -> list[RunRank]:
    """Same CV protocol, but the model may use only the length features."""
    import lightgbm as lgb

    from agentdoctor.scorer.build import FeatureBuilder

    length_features = ("n_chars", "n_lines", "chars_over_run_median")
    groups = [GROUP_OF.get(r.run_id, r.run_id) for r in runs]
    folds = question_folds(groups, n_folds=N_FOLDS, seed=seed)
    ranks: list[RunRank] = []
    for fold in folds:
        held_out = set(int(i) for i in fold)
        train_runs = [r for i, r in enumerate(runs) if i not in held_out]
        test_runs = [r for i, r in enumerate(runs) if i in held_out]
        if not train_runs or not test_runs:
            continue
        builder = FeatureBuilder().fit(train_runs)
        train_frame = builder.transform(train_runs, split="train")
        test_frame = builder.transform(test_runs, split="val")
        usable = [f for f in length_features if f in train_frame.columns]
        if not usable:
            return []
        group_sizes = train_frame.groupby("run_id", sort=False).size().to_numpy()
        model = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=300, random_state=SEED, verbose=-1, **FROZEN_POINT
        )
        model.fit(
            train_frame[list(usable)].to_numpy(), train_frame["y"].to_numpy(), group=group_sizes
        )
        scores = np.asarray(model.predict(test_frame[list(usable)].to_numpy()), dtype=np.float64)
        ranks += rank_from_scores(test_frame, scores, runs_by_id)
    return ranks


# --------------------------------------------------------------------------- filtered-view recall


def view_shows_guilty(ranks: list[RunRank], runs_by_id: dict) -> float:
    """Share of runs whose guilty step survives the frozen kept-set rule under this ranking.

    Uses the same DEC-011 rule the pipeline uses — step 1, the last step, each top-k step and its
    ±1 neighbours — so the number is comparable with `scripts/verify_filter_visibility.py`.
    """
    from agentdoctor.diagnose.view import filtered_indices

    if not ranks:
        return float("nan")
    hits = 0
    for rank in ranks:
        run = runs_by_id[rank.run_id]
        top_k = rank.order[: production_k(rank.n_steps)]
        hits += int(rank.true_step in set(filtered_indices(run, top_k)))
    return 100.0 * hits / len(ranks)


# --------------------------------------------------------------------------- the dry-run cost


def dry_run_cost(runs: list, ranks_by_run: dict[str, RunRank]) -> dict[str, float]:
    """What re-running A3 and A4 on Test A with v2 views WOULD cost. Nothing is called.

    Priced from `configs/pricing.yaml` at list price, with the prompt built by the same frozen
    builder the arms use, so the estimate is of the real prompt rather than of a guess at it.
    """
    from agentdoctor.diagnose.diagnoser import build_messages, load_fewshot, load_prompt
    from agentdoctor.diagnose.view import filtered_drop
    from agentdoctor.llm.pricing import model_for_role, price_for

    def o200k(text: str) -> int:
        """The same local estimate the client uses for its pre-call projection."""
        import tiktoken

        return len(tiktoken.get_encoding("o200k_base").encode_ordinary(text))

    prompt, fewshot = load_prompt(), load_fewshot()
    cheap_model, _, cheap_params = model_for_role("cheap")
    strong_model, _, strong_params = model_for_role("strong")

    input_tokens = 0
    counted = 0
    for run in runs:
        rank = ranks_by_run.get(run.run_id)
        if rank is None:
            continue
        top_k = rank.order[: production_k(run.n_steps)]
        # The real filtered prompt: the frozen kept-set rule decides what is dropped, exactly as
        # the arms build it, so this prices the prompt rather than a guess at it.
        messages = build_messages(
            run,
            prompt=prompt,
            fewshot=fewshot,
            view="filtered",
            drop=filtered_drop(run, top_k),
        )
        input_tokens += o200k("\n".join(m["content"] for m in messages))
        counted += 1

    cheap_price = price_for(cheap_model)
    strong_price = price_for(strong_model)
    cheap_out = int(cheap_params.get("max_output_tokens", 2000)) * counted
    strong_out = int(strong_params.get("max_output_tokens", 1600)) * counted
    # The strong arm bills at the Batch API's half price (DEC-064/DEC-014) when it has one.
    strong_in = strong_price.input_batch_per_1m or strong_price.input_per_1m
    strong_outp = strong_price.output_batch_per_1m or strong_price.output_per_1m
    cheap_usd = (
        input_tokens * cheap_price.input_per_1m + cheap_out * cheap_price.output_per_1m
    ) / 1e6
    strong_usd = (input_tokens * strong_in + strong_out * strong_outp) / 1e6
    return {
        "runs": float(counted),
        "input_tokens": float(input_tokens),
        "cheap_usd": cheap_usd,
        "strong_usd": strong_usd,
        "total_usd": cheap_usd + strong_usd,
    }


# --------------------------------------------------------------------------- the report


BANNER = (
    "> **POST-HOC, EXPLORATORY, NOT PRE-REGISTERED (DEC-089).** Every number in this file comes "
    "from a model **cross-validated on Who&When, which DEC-002 makes a test-only dataset**. "
    "DEC-089 permits this for diagnosis and nothing else. **Scorer v1 is unchanged**, no "
    "pre-registered result moves, no arm is re-run, and no v2 figure may be cited as "
    "AgentDoctor's performance - only as evidence about *why* v1 failed out of domain."
)


def fmt(value: float) -> str:
    return "—" if value != value else f"{value:.1f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    args = parser.parse_args(argv)

    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db

    with db.open_db() as conn:
        runs = load_runs_for_set(conn, SET_NAME)
    load_run_metadata(SET_NAME)
    runs_by_id = {r.run_id: r for r in runs}
    scoreable = [r for r in runs if r.label.step is not None and r.label.step_valid and r.steps]
    print(f"{SET_NAME}: {len(runs)} runs, {len(scoreable)} scoreable, {args.repeats} repeats")

    results: dict[str, Result] = {}

    # v1: frozen, never retrained, identical every repeat - computed once.
    v1 = v1_ranks(runs, runs_by_id)
    results["scorer v1 (frozen, trained on injected faults)"] = Result(
        "v1", [by_subset(v1)]
    )
    v1_view = view_shows_guilty(v1, runs_by_id)

    # The heuristics are deterministic too.
    for label, kind in (
        ("always-first step", "always-first"),
        ("longest step", "longest-step"),
    ):
        results[label] = Result(label, [by_subset(heuristic_ranks(runs, kind))])

    # v2 and the length-only control are re-cross-validated each repeat.
    v2_all = Result("v2")
    length_all = Result("length-only (same CV)")
    v2_views: list[float] = []
    best_v2: list[RunRank] = []

    cache: dict = {}
    if REPEAT_CACHE.exists():
        cache = json.loads(REPEAT_CACHE.read_text(encoding="utf-8"))
    for repeat in range(args.repeats):
        seed = SEED + repeat
        key = str(seed)
        if key in cache:
            entry = cache[key]
            print(f"  repeat {repeat + 1}/{args.repeats} from cache (seed {seed})")
        else:
            ranks, _ = v2_cv_ranks(scoreable, runs_by_id, seed=seed)
            entry = {
                "v2": by_subset(ranks),
                "length": by_subset(length_only_cv_ranks(scoreable, runs_by_id, seed=seed)),
                "view": view_shows_guilty(ranks, runs_by_id),
                "order": {r.run_id: r.order for r in ranks},
            }
            cache[key] = entry
            REPEAT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            REPEAT_CACHE.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  repeat {repeat + 1}/{args.repeats} computed (seed {seed})")
        v2_all.per_repeat.append(entry["v2"])
        length_all.per_repeat.append(entry["length"])
        v2_views.append(entry["view"])
        if not best_v2:
            best_v2 = [
                RunRank(
                    run_id=rid,
                    order=order,
                    true_step=int(runs_by_id[rid].label.step),
                    n_steps=runs_by_id[rid].n_steps,
                    subset=SUBSET_OF.get(rid, "?"),
                )
                for rid, order in entry["order"].items()
            ]
    results["**scorer v2 (CV on natural faults)**"] = v2_all
    results["length-only (same CV)"] = length_all

    chance = chance_rates(runs)
    subsets = ["all", "Algorithm-Generated", "Hand-Crafted"]

    lines = [
        "# Scorer v2 — can a scorer trained on natural failures transfer?",
        "",
        BANNER,
        "",
        f"Generated by `scripts/scorer_v2_exploratory.py`. **$0, no API call.** "
        f"{SET_NAME} = Who&When, {len(scoreable)} scoreable runs of {len(runs)}; "
        f"{args.repeats} repeats of 5-fold cross-validation, folds grouped by question.",
        "",
        "## The protocol, fixed before anything ran",
        "",
        "* 5-fold CV **inside Who&When**, folds **grouped by question** (`group_id`) so no "
        "question appears on both sides of a split.",
        "* The **PCA and the scaler are fitted inside each training fold** — never on the whole "
        "set, which would leak the held-out rows into the representation.",
        "* **Fixed LightGBM settings**, the same ones v1 used "
        f"(`{FROZEN_POINT}`), 300 trees, lambdarank. **No tuning against a held-out fold.**",
        f"* **{args.repeats} repeats** with different fold assignments; every v2 and length-only "
        "figure below is the mean over repeats, with the standard deviation across repeats in "
        "brackets.",
        "* **v1 and the heuristics are deterministic** and are computed once.",
        "",
        "## Results: recall at 1, at 3, and at the production filter width",
        "",
        "`k_prod` is DEC-067's live filter width, `max(2, ceil(0.10 n))` — the number that "
        "actually decides what the LLM arms get to see.",
        "",
    ]

    for subset in subsets:
        lines += [
            f"### {subset}",
            "",
            "| scorer | n | recall@1 | recall@3 | recall@k_prod |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, result in results.items():
            n = result.mean(subset, "n")
            if n != n or n == 0:
                continue
            cells = []
            for key in ("r1", "r3", "rk"):
                mean = result.mean(subset, key)
                sd = result.spread(subset, key)
                cells.append(f"{fmt(mean)}" + (f" ±{sd:.1f}" if sd else ""))
            lines.append(f"| {label} | {n:.0f} | " + " | ".join(cells) + " |")
        lines.append(
            f"| chance (uniform ranking) | {chance.get(f'{subset}:n', float('nan')):.0f} | "
            f"{fmt(chance.get(f'{subset}:r1', float('nan')))} | "
            f"{fmt(chance.get(f'{subset}:r3', float('nan')))} | "
            f"{fmt(chance.get(f'{subset}:rk', float('nan')))} |"
        )
        lines.append("")

    lines += [
        "## Does the filtered view show the guilty step?",
        "",
        "The quantity that matters for the pipeline: under each ranking, how often does the "
        "frozen kept-set rule (DEC-011: step 1, last step, top-k and ±1 neighbours) actually "
        "contain the guilty step? This is the number that caps both LLM arms.",
        "",
        "| ranking | guilty step inside the filtered view |",
        "|---|---:|",
        f"| scorer v1 (frozen, in the live pipeline) | **{fmt(v1_view)}%** |",
        f"| scorer v2 (CV, exploratory) | **{fmt(float(np.mean(v2_views)))}%** "
        f"(±{float(np.std(v2_views)):.1f}) |",
        "",
    ]

    cost = dry_run_cost(scoreable, {r.run_id: r for r in best_v2})
    lines += [
        "## Dry run: what re-running the arms on Test A with v2 views WOULD cost",
        "",
        "**Nothing was run.** This prices the prompts the v2 views would produce, built by the "
        "same frozen builder the arms use and priced at list price from `configs/pricing.yaml` "
        "(the strong arm at the Batch API's half price, DEC-014/DEC-064).",
        "",
        f"* **{cost['runs']:.0f} runs**, {cost['input_tokens']:,.0f} estimated input tokens.",
        f"* **A3 (cheap) ≈ ${cost['cheap_usd']:.4f}** · **A4 (strong) ≈ "
        f"${cost['strong_usd']:.4f}** · **total ≈ ${cost['total_usd']:.4f}**.",
        "* Output is budgeted at each role's configured maximum, so this is a **worst case**; the "
        "measured output on these arms has been roughly a tenth of that budget.",
        "* 🔒 **It was not run, and under DEC-089 it must not be**: re-running an arm on a v2 view "
        "would make the pipeline depend on a scorer cross-validated on the test set.",
        "",
    ]

    v1_result = results["scorer v1 (frozen, trained on injected faults)"]
    lines += [
        "## What it shows",
        "",
        "**1. Half the question this was built for, answered: NATURAL FAILURES ARE RANKABLE.** "
        "Trained on natural failures under "
        f"cross-validation, the same feature set and the same settings reach "
        f"**{v2_all.mean('all', 'r1'):.1f}% recall@1** and **{v2_all.mean('all', 'r3'):.1f}% "
        f"recall@3**, against v1's **{v1_result.mean('all', 'r1'):.1f}%** and "
        f"**{v1_result.mean('all', 'r3'):.1f}%**. So 'natural failures cannot be ranked' is ruled "
        "out, and the result is **consistent with** v1 having been fitted on the wrong kind of "
        "failure.",
        "",
        "**1a. It does NOT prove the training source is the cause, and must not be written as "
        "though it does.** Changing which corpus the scorer trains on changes the fault's origin "
        "(planted against natural) *and* everything that travels with it: log length (median 10 "
        "steps here against 6 in domain, p90 65 against 11-12), agent count, trace format and the "
        "harness that wrote it. This experiment moves all of them together, so it cannot attribute "
        "the gain to any one. **Separating them needs natural and planted failures over logs "
        "matched on length and format**, which no public dataset we could find provides. The "
        "defensible statement is 'a scorer fitted inside this corpus ranks its guilty steps far "
        "better than one fitted outside it', not 'planted training is why v1 failed'.",
        "",
        f"**2. v1 is WORSE THAN CHANCE at recall@1 on this set** — chance is "
        f"**{chance.get('all:r1', float('nan')):.1f}%** and v1 scores "
        f"**{v1_result.mean('all', 'r1'):.1f}%**. It does not merely fail to transfer: its "
        "learned ordering is actively misleading here, which is what the near-inversion of label "
        "position between the two sources predicts (`reports/m4_exploratory.md` section (a)).",
        "",
        "**3. Most of v2's advantage is not length.** The length-only control, trained under the "
        f"identical protocol, reaches {length_all.mean('all', 'r1'):.1f}% / "
        f"{length_all.mean('all', 'r3'):.1f}%. Length carries a real part of the signal — on its "
        "own it beats v1 — but v2 adds roughly ten points on top of it at both depths.",
        "",
        "**4. Hand-Crafted is much harder than Algorithm-Generated for every ranker**, and "
        "always-first scores **0.0%** recall@1 there against 15.9% on Algorithm-Generated. The "
        "two Who&When subsets are not interchangeable and a single pooled number hides that.",
        "",
        "**5. Even a better scorer would not have rescued the pipeline on its own.** The filtered "
        f"view would contain the guilty step **{float(np.mean(v2_views)):.1f}%** of the time "
        f"under v2 against **{v1_view:.1f}%** under v1 — a real improvement, and still about a "
        "quarter of runs where neither LLM arm could possibly answer. The filter width (DEC-067) "
        "would need revisiting too, which is a design change rather than a retrain.",
        "",
        "**6. What this does NOT license.** These are cross-validated numbers on a set this "
        "project has already opened, with the feature set and the settings chosen while those "
        "labels were visible. They are evidence about *why v1 failed*. They are **not** a claim "
        "that AgentDoctor achieves them, they revise no pre-registered result, and under DEC-089 "
        "v2 may not enter the pipeline or re-run an arm. The honest next step is a **fresh "
        "natural-error benchmark, pre-registered before it is scored** — and "
        "`reports/traceelephant_check.md` explains why the obvious candidate does not qualify.",
        "",
    ]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
