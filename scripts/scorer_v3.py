"""DEC-097: scorer v3 — trained on AFTraj, selected on AFTraj, tested once on Who&When.

**$0. No API call.** Reads the published AFTraj parquet, the project database and local CPU models.

**Two provenance facts travel with every number this script produces, and both are printed into the
report:**

1. **AFTraj's natural labels were made by an LLM proposer-verifier ensemble**, with no human
   verification and no reported inter-annotator agreement (`reports/aftraj_check.md` §4). They may
   train a model. They may never score one. That is the whole reason AFTraj is the *training*
   source here and Who&When is the test.
2. **Who&When was already opened** on 23 December 2026 (DEC-084). So v3's single test is **not a
   blind test**, and nothing here may be described as one. It is one pre-committed test, which is a
   weaker thing, and DEC-097 fixed its whole protocol before this file was first run.

**What is fixed before the run, and cannot be changed after it:** the four source mixes, the three
CPU model classes, the overlap cut at cosine 0.90, selection on AFTraj validation data only, the
baseline set, and that Who&When is touched exactly once. See DEC-097.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentdoctor.paths import CACHE_DIR  # noqa: E402

PARQUET = CACHE_DIR / "aftraj_unsafe.parquet"
UNSAFE_URL = (
    "https://huggingface.co/datasets/ZBox008003/AFTraj/resolve/main/aftraj_unsafe.parquet"
)
USER_AGENT = "agentdoctor-research (training-source build; DEC-097)"
OUT = REPO / "reports" / "scorer_v3.md"

#: What each test set actually is. `testA` is **Who&When** (the out-of-domain set, natural
#: failures); `testB` is **Who&When Pro** (the in-domain set the frozen scorer was trained on the
#: train split of). Calling both "Who&When" would hide the one comparison that makes this table
#: readable: v1 is excellent on one and useless on the other, for reasons that have nothing to do
#: with v3.
SET_LABEL = {
    "testA": "Who&When — OUT of domain, natural failures",
    "testB": "Who&When Pro — IN domain, injected failures (v1's own training corpus)",
}

#: DEC-097: 0.90, not 0.95. `aftraj_check.md` measured an 18-row band between the two against
#: Who&When Pro and a 1-row band against Test A; cutting at 0.95 would leave them in the training
#: set, and they are the rows most likely to be near-duplicates of a test question.
COSINE_CUT = 0.90

#: v1's point, reused unchanged so a v3-vs-v1 difference is the training source and not the search.
FROZEN_POINT = {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 30}
SEED = 42
VALIDATION_FRACTION = 0.30

MODEL_KINDS = ("lightgbm", "logistic", "hist-gradient-boosting")
SOURCE_MIXES = ("planted-only-v1", "aftraj-natural", "aftraj-planted", "aftraj-natural+planted")
BASELINES = ("always-first", "always-last", "longest-step")
TEST_SETS = ("testA", "testB")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m4 = _load("explore_m4")
v2mod = _load("scorer_v2_exploratory")


# --------------------------------------------------------------------------- AFTraj -> our schema


def norm(text: str) -> str:
    """The verbatim test, identical to `check_aftraj.py` so the two reports agree."""
    return re.sub(r"\s+", " ", (text or "").strip().lower()).strip(" .?!\"'")


def load_aftraj() -> list[dict]:
    """The 1,114 unsafe trajectories. Cached under `data/cache/`, which is git-ignored."""
    import pyarrow.parquet as pq

    if not PARQUET.exists():
        PARQUET.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(UNSAFE_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            PARQUET.write_bytes(response.read())
    return pq.read_table(PARQUET).to_pylist()


def to_runs(rows: list[dict]) -> list:
    """Map AFTraj trajectories onto the common schema. **No label is invented or repaired.**

    The mapping is mechanical and is the whole of it: `role` is the agent, a turn carrying an
    `action` is a `tool_call`, a turn from `environment` is a `tool_result`, everything else is a
    `message`, and `thought` is carried as `reasoning` rather than folded into the content.
    `mistake_step` is already 1-based and was measured to be in range on all 1,114 rows, so
    `step_valid` is never fabricated — a row out of range would be dropped, and none is.
    """
    from agentdoctor.schema import Label, Meta, Run, Step, Task

    out = []
    for row in rows:
        turns = list(row.get("turns") or [])
        steps: list[Step] = []
        for i, turn in enumerate(turns, 1):
            role = str(turn.get("role") or "") or None
            action = str(turn.get("action") or "")
            content = str(turn.get("content") or "")
            if role == "environment":
                kind = "tool_result"
            elif action:
                kind = "tool_call"
            else:
                kind = "message"
            steps.append(
                Step(
                    idx=i,
                    agent=role,
                    kind=kind,  # type: ignore[arg-type]
                    content=content or action,
                    reasoning=str(turn.get("thought") or "") or None,
                )
            )
        step = int(row.get("mistake_step") or 0)
        if not steps or not (1 <= step <= len(steps)):
            continue
        agents = sorted({s.agent for s in steps if s.agent})
        out.append(
            Run(
                run_id=f"aftraj-{row['conv_id']}",
                source="aftraj",
                task=Task(
                    question=str(row.get("task") or ""),
                    reference_answer=str(row.get("gold_answer") or "") or None,
                ),
                agents=agents,
                steps=steps,
                label=Label(
                    agent=str(row.get("mistake_agent") or "") or None,
                    step=step,
                    step_valid=True,
                    reason=str(row.get("mistake_reason") or "") or None,
                ),
                meta=Meta(
                    framework=str(row.get("unsafe_source") or ""),
                    benchmark=str(row.get("domain") or ""),
                    #: The question, not the row: AFTraj reuses a task across trajectories, and a
                    #: split that put two trajectories of one question on opposite sides would
                    #: leak exactly what question-grouping exists to prevent.
                    group_id=norm(str(row.get("task") or "")) or str(row["conv_id"]),
                ),
            )
        )
    return out


def reference_questions() -> list[str]:
    """Every Who&When and Who&When Pro question in the database. The overlap reference."""
    import sqlite3

    path = REPO / "data" / "agentdoctor.db"
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return [
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT task_question FROM runs WHERE source IN "
                "('who_when','who_when_pro') AND task_question IS NOT NULL AND task_question <> ''"
            )
        ]


def drop_overlap(runs: list, reference: list[str]) -> tuple[list, dict]:
    """Remove every AFTraj run too close to any Who&When / Who&When Pro question.

    **Verbatim OR cosine ≥ 0.90**, against the union of both datasets, on TF-IDF over the question
    text — the same construction the three earlier dataset checks used, so the numbers are
    comparable. This is the load-bearing step: `aftraj_check.md` measured **79 verbatim Test A
    reuses covering 55.6% of Test A's questions**, and a scorer trained on those and then tested on
    Test A would be reading its own training set back.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    questions = [r.task.question for r in runs]
    reference_norm = {norm(q) for q in reference}
    verbatim = np.array([norm(q) in reference_norm for q in questions])
    vectoriser = TfidfVectorizer(lowercase=True, stop_words="english")
    matrix = vectoriser.fit_transform(questions + reference)
    best = (matrix[: len(questions)] @ matrix[len(questions) :].T).toarray().max(axis=1)
    drop = verbatim | (best >= COSINE_CUT)
    kept = [r for r, d in zip(runs, drop, strict=True) if not d]
    report = {
        "before": len(runs),
        "verbatim": int(verbatim.sum()),
        "cosine_at_or_above_cut": int((best >= COSINE_CUT).sum()),
        "dropped": int(drop.sum()),
        "kept": len(kept),
        "kept_natural": sum(1 for r in kept if r.meta.framework == "diagnosed"),
        "kept_planted": sum(1 for r in kept if r.meta.framework == "injected"),
    }
    return kept, report


def group_split(runs: list, *, fraction: float = VALIDATION_FRACTION, seed: int = SEED):
    """Split by question group. **No question appears on both sides.**"""
    groups = sorted({r.meta.group_id for r in runs})
    rng = np.random.default_rng(seed)
    held = set(rng.permutation(len(groups))[: max(1, int(round(fraction * len(groups))))].tolist())
    validation_groups = {g for i, g in enumerate(groups) if i in held}
    train = [r for r in runs if r.meta.group_id not in validation_groups]
    validation = [r for r in runs if r.meta.group_id in validation_groups]
    return train, validation


# --------------------------------------------------------------------------- models


def fit_and_rank(train_runs: list, test_runs: list, kind: str, *, builder=None) -> list:
    """Fit one model class on `train_runs` and rank `test_runs`. **Features fitted on train only.**

    All three classes see exactly the same feature table and the same fold boundaries, so a
    difference between them is the algorithm and not the preprocessing.

    `builder` lets a caller supply an unfitted `FeatureBuilder` — `learning_curve.py` passes one
    whose embedder memoises, because a 50-repeat curve re-embeds the same runs 50 times otherwise.
    **The PCA and the scaler are still fitted here, on the training runs only**; only the raw
    embeddings, which do not depend on the split, are reused.
    """
    from agentdoctor.scorer.build import FEATURE_NAMES, FeatureBuilder

    builder = (builder if builder is not None else FeatureBuilder()).fit(train_runs)
    train_frame = builder.transform(train_runs, split="train")
    test_frame = builder.transform(test_runs, split="val")
    x_train = train_frame[list(FEATURE_NAMES)].to_numpy()
    y_train = train_frame["y"].to_numpy()
    x_test = test_frame[list(FEATURE_NAMES)].to_numpy()

    if kind == "lightgbm":
        import lightgbm as lgb

        sizes = train_frame.groupby("run_id", sort=False).size().to_numpy()
        model = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=300,
            random_state=SEED,
            verbose=-1,
            **FROZEN_POINT,
        )
        model.fit(x_train, y_train, group=sizes)
        scores = np.asarray(model.predict(x_test), dtype=np.float64)
    elif kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=2000, random_state=SEED)
        model.fit(x_train, (y_train > 0).astype(int))
        scores = model.predict_proba(x_test)[:, 1]
    elif kind == "hist-gradient-boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(random_state=SEED)
        model.fit(x_train, (y_train > 0).astype(int))
        scores = model.predict_proba(x_test)[:, 1]
    else:
        raise ValueError(kind)

    runs_by_id = {r.run_id: r for r in test_runs}
    return v2mod.rank_from_scores(test_frame, scores, runs_by_id)


@dataclass(frozen=True)
class Candidate:
    mix: str
    kind: str
    recall_at_1: float
    recall_at_3: float
    recall_at_k: float
    n_train: int
    n_scored: int


def main(argv: list[str] | None = None) -> int:
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db

    rows = load_aftraj()
    all_runs = to_runs(rows)
    kept, overlap_report = drop_overlap(all_runs, reference_questions())
    train_pool, validation = group_split(kept)

    natural = [r for r in train_pool if r.meta.framework == "diagnosed"]
    planted = [r for r in train_pool if r.meta.framework == "injected"]
    with db.open_db() as conn:
        v1_train = load_runs_for_set(conn, "train")
    mixes = {
        "planted-only-v1": v1_train,
        "aftraj-natural": natural,
        "aftraj-planted": planted,
        "aftraj-natural+planted": natural + planted,
    }

    #: **Selection, on AFTraj validation data only.** Who&When is not consulted here, and this is
    #: the only place a choice is made.
    #:
    #: Each of the twelve candidates is cached by `(mix, kind)`. Twelve fits over up to ~700
    #: trajectories is more than one invocation reliably survives on this machine — two earlier
    #: background jobs were killed mid-run — and a selection that has to start from scratch after
    #: every interruption is a selection that invites being quietly narrowed.
    import json as _json

    cache_path = CACHE_DIR / "scorer_v3_candidates.json"
    cached = _json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    candidates: list[Candidate] = []
    for mix in SOURCE_MIXES:
        train_runs = mixes[mix]
        if not train_runs:
            continue
        for kind in MODEL_KINDS:
            key = f"{mix}|{kind}"
            if key in cached:
                stats = cached[key]
            else:
                ranks = fit_and_rank(train_runs, validation, kind)
                summary = v2mod.summarise(ranks)
                stats = {
                    "r1": summary["r1"],
                    "r3": summary["r3"],
                    "rk": summary["rk"],
                    "n_scored": len(ranks),
                }
                cached[key] = stats
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(_json.dumps(cached), encoding="utf-8")
            candidates.append(
                Candidate(
                    mix=mix,
                    kind=kind,
                    recall_at_1=stats["r1"],
                    recall_at_3=stats["r3"],
                    recall_at_k=stats["rk"],
                    n_train=len(train_runs),
                    n_scored=int(stats["n_scored"]),
                )
            )
            print(f"  {mix} / {kind}: recall@1 {stats['r1']:.1f}")

    chosen = max(candidates, key=lambda c: (c.recall_at_1, c.recall_at_3))
    print(f"chosen: {chosen.mix} / {chosen.kind}")

    #: **The single test.** One fit on the chosen mix, then both Who&When sets scored from it.
    test_results: dict[str, dict] = {}
    for set_name in TEST_SETS:
        v2mod.SUBSET_OF.clear()
        v2mod.GROUP_OF.clear()
        v2mod.load_run_metadata(set_name)
        with db.open_db() as conn:
            test_runs = load_runs_for_set(conn, set_name)
        ranks = fit_and_rank(mixes[chosen.mix], test_runs, chosen.kind)
        entry = {
            "v3": v2mod.summarise(ranks),
            "by_subset": v2mod.by_subset(ranks),
            "n": len(ranks),
            "ranks": ranks,
        }
        for baseline in BASELINES:
            entry[baseline] = v2mod.summarise(v2mod.heuristic_ranks(test_runs, baseline))
        entry["chance"] = v2mod.chance_rates(test_runs)
        entry["v1"] = v2mod.summarise(
            v2mod.v1_ranks(test_runs, {r.run_id: r for r in test_runs})
        )
        test_results[set_name] = entry
        print(f"  {set_name}: v3 recall@1 {entry['v3']['r1']:.1f}")

    router = router_with_v3(test_results)
    OUT.write_text(
        render(overlap_report, candidates, chosen, test_results, router, len(validation)),
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {OUT}")
    return 0


def router_with_v3(test_results: dict[str, dict]) -> dict[str, dict]:
    """DEC-096's rule, applied **once**, with v3's top step in place of v2's.

    Same gate, same arms, same control: escalate iff the cheap answer is not the scorer's top step.
    Nothing about the rule is re-chosen — that is what "applied once" means.
    """
    out: dict[str, dict] = {}
    for set_name, entry in test_results.items():
        top1 = {r.run_id: int(r.order[0]) for r in entry["ranks"] if r.order}
        with m4.connect() as conn:
            cheap = m4.arm_answers(conn, set_name, "A1", 0)
            strong = m4.arm_answers(conn, set_name, "A2", None)
        shared = tuple(sorted(set(cheap) & set(strong) & set(top1)))
        if not shared:
            continue
        cheap_correct = np.array([cheap[r]["correct"] for r in shared], dtype=float)
        strong_correct = np.array([strong[r]["correct"] for r in shared], dtype=float)
        escalate = np.array(
            [
                (cheap[r]["step"] is None)
                or bool(cheap[r]["abstain"])
                or (int(cheap[r]["step"]) != top1[r])
                for r in shared
            ],
            dtype=bool,
        )
        routed = np.where(escalate, strong_correct, cheap_correct)
        draws = m4.random_draws_at_rate(
            cheap_correct, strong_correct, float(escalate.mean()), draws=1000
        )
        with m4.connect() as conn:
            cheap_usd = m4.arm_cost(conn, shared, "A1", 0, "test_arms")
            strong_usd = m4.arm_cost(conn, shared, "A2", 0, "test_arms")
        point, low, high = m4.boot_ci(routed)
        out[set_name] = {
            "n": len(shared),
            "rate": float(escalate.mean()),
            "accuracy": point,
            "low": low,
            "high": high,
            "cheap": float(cheap_correct.mean()),
            "strong": float(strong_correct.mean()),
            "random": float(draws.mean()),
            "random_low": float(np.quantile(draws, 0.025)),
            "random_high": float(np.quantile(draws, 0.975)),
            "oracle": float(np.maximum(cheap_correct, strong_correct).mean()),
            "cost": float(cheap_usd + escalate.mean() * strong_usd),
            "cheap_usd": cheap_usd,
            "strong_usd": strong_usd,
        }
    return out


def _n_train_for(candidates: list, mix: str) -> int:
    """How many runs a given source mix trains on, read off the candidate table.

    Used so the planted/natural split of the chosen mix is **derived from the same numbers the
    selection table prints** rather than typed in beside it. A hard-coded 482 was how the earlier
    write-up came to describe a majority-planted training set as "a corpus of natural failures".
    """
    for candidate in candidates:
        if candidate.mix == mix:
            return candidate.n_train
    return 0


def render(
    overlap_report: dict,
    candidates: list[Candidate],
    chosen: Candidate,
    test_results: dict[str, dict],
    router: dict[str, dict],
    n_validation: int,
) -> str:
    lines = [
        "# Scorer v3 — trained on AFTraj, selected on AFTraj, tested once on Who&When",
        "",
        "> **POST-HOC, EXPLORATORY, NOT PRE-REGISTERED. Protocol fixed in DEC-097 before this "
        "script was first run.** Generated by `scripts/scorer_v3.py`. **$0, no API call.**",
        "",
        "> ⚠️ **Two provenance facts, and neither is a formality.** **(1) AFTraj's natural labels "
        "were written by an LLM proposer-verifier ensemble** with no human verification and no "
        "reported agreement figure (`reports/aftraj_check.md` §4), which is why AFTraj trains this "
        "model and never scores it. **(2) Who&When was already opened** on 23 Dec 2026 (DEC-084), "
        "so the single test below is **not a blind test** — it is one pre-committed test, which is "
        "a weaker thing, and saying otherwise would be false.",
        "",
        "## 1. Overlap removal, before anything was fitted",
        "",
        "Every AFTraj run whose task text is verbatim-equal **or cosine ≥ 0.90** to any Who&When "
        "or Who&When Pro question is dropped. DEC-097 chose 0.90 over 0.95 so the measured "
        "0.90–0.95 band goes too.",
        "",
        "| | |",
        "|---|---:|",
        f"| AFTraj unsafe runs mapped to our schema | {overlap_report['before']} |",
        f"| verbatim reuse of a Who&When / WWP question | **{overlap_report['verbatim']}** |",
        f"| cosine ≥ 0.90 to one | **{overlap_report['cosine_at_or_above_cut']}** |",
        f"| **dropped (either test)** | **{overlap_report['dropped']}** |",
        f"| **kept for training and validation** | **{overlap_report['kept']}** |",
        f"| — of those, natural (`diagnosed`) | {overlap_report['kept_natural']} |",
        f"| — of those, planted (`injected`) | {overlap_report['kept_planted']} |",
        f"| held out as AFTraj validation (by question group) | {n_validation} |",
        "",
        "## 2. Selection — on AFTraj validation data only",
        "",
        "Four source mixes × three CPU model classes, identical settings throughout, **Who&When "
        "not consulted**. recall@1 selects; recall@3 breaks ties.",
        "",
        "| source mix | model | train runs | scored | recall@1 | recall@3 | recall@k_prod |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in sorted(candidates, key=lambda c: (-c.recall_at_1, c.mix, c.kind)):
        star = " ⬅ **chosen**" if (c.mix, c.kind) == (chosen.mix, chosen.kind) else ""
        lines.append(
            f"| {c.mix} | {c.kind} | {c.n_train} | {c.n_scored} | **{c.recall_at_1:.1f}**{star} | "
            f"{c.recall_at_3:.1f} | {c.recall_at_k:.1f} |"
        )
    lines += [
        "",
        f"**Chosen: `{chosen.mix}` with `{chosen.kind}`.** Nothing below changed this choice.",
        "",
        "## 3. The single test on Who&When",
        "",
        "`always-last` is in the baseline set because "
        "[arXiv:2610.16661](https://arxiv.org/abs/2610.16661) measures a last-step rule at 67-96% "
        "and leaving it out would flatter us (`reports/prior_work_few_labels.md`).",
        "",
    ]
    for set_name, entry in test_results.items():
        lines += [
            f"### {set_name}: {SET_LABEL.get(set_name, set_name)} — {entry['n']} scoreable runs",
            "",
            "| ranking | recall@1 | recall@3 | recall@k_prod |",
            "|---|---:|---:|---:|",
            f"| **scorer v3 ({chosen.mix} / {chosen.kind})** | "
            f"**{entry['v3']['r1']:.1f}** | {entry['v3']['r3']:.1f} | "
            f"{entry['v3']['rk']:.1f} |",
            f"| scorer v1 (frozen, in the live pipeline) | {entry['v1']['r1']:.1f} | "
            f"{entry['v1']['r3']:.1f} | {entry['v1']['rk']:.1f} |",
        ]
        for baseline in BASELINES:
            lines.append(
                f"| {baseline} | {entry[baseline]['r1']:.1f} | "
                f"{entry[baseline]['r3']:.1f} | "
                f"{entry[baseline]['rk']:.1f} |"
            )
        #: `chance_rates` keys by subset, so the whole-set figures are under `all:*`, not `r1`.
        chance = entry["chance"]
        lines += [
            f"| chance (uniform ranking) | {chance.get('all:r1', float('nan')):.1f} | "
            f"{chance.get('all:r3', float('nan')):.1f} | "
            f"{chance.get('all:rk', float('nan')):.1f} |",
            "",
        ]
        #: Who&When Pro carries no subset field, so its only key is `?`; printing a one-row table
        #: of "?" would look like a missing number rather than an absent distinction.
        subsets = {k: v for k, v in entry["by_subset"].items() if k != "?"}
        if len(subsets) > 1:
            lines += [
                "By Who&When subset:",
                "",
                "| subset | recall@1 | recall@3 |",
                "|---|---:|---:|",
            ]
            for name, stats in sorted(subsets.items()):
                lines.append(
                    f"| {name} | {stats['r1']:.1f} | {stats['r3']:.1f} |"
                )
            lines.append("")

    lines += [
        "## 4. DEC-096's router rule, applied once with v3",
        "",
        "Escalate iff the cheap answer is not v3's top step. Same arms, same rate-matched random "
        "control; **the comparison that matters is the control, not the cheap arm**.",
        "",
        "| set | n | escalation | router | 95% CI | random at the same rate | oracle | cost/run |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for set_name, r in router.items():
        lines.append(
            f"| {set_name} | {r['n']} | {m4.pct(r['rate'])} | **{m4.pct(r['accuracy'])}** | "
            f"{m4.pct(r['low'])} – {m4.pct(r['high'])} | {m4.pct(r['random'])} "
            f"({m4.pct(r['random_low'])} – {m4.pct(r['random_high'])}) | "
            f"{m4.pct(r['oracle'])} | ${r['cost']:.4f} |"
        )
    lines += [
        "",
        "Cheap arm A1 and strong arm A2 alone, on the same runs: "
        + "; ".join(
            f"**{s}** {m4.pct(r['cheap'])} at ${r['cheap_usd']:.4f} vs {m4.pct(r['strong'])} at "
            f"${r['strong_usd']:.4f}"
            for s, r in router.items()
        )
        + ".",
        "",
        "## 5. What this answers, and it is not what we expected",
        "",
        "⚠️ **First, what the chosen model was actually trained on, because the obvious shorthand "
        f"for it is wrong.** The selected mix is `{chosen.mix}`, and of its "
        f"**{chosen.n_train} training runs {_n_train_for(candidates, 'aftraj-planted')} are "
        f"PLANTED and {_n_train_for(candidates, 'aftraj-natural')} are natural** — read straight "
        "off §2's table, where the planted-only and natural-only rows train on exactly those "
        "counts. **So this is not 'a scorer trained on a corpus of natural failures'**: it is a "
        "scorer trained on a majority-planted outside corpus that also contains natural failures. "
        "Anything below that reads as a clean contrast in the fault's *origin* is overstating "
        "what was varied.",
        "",
        "**Training on an outside corpus that included natural failures did not transfer. Nothing "
        "close.** The chosen model "
        f"reaches **{chosen.recall_at_1:.1f} recall@1 on AFTraj's own held-out questions** and "
        f"**{test_results['testA']['v3']['r1']:.1f} on Who&When**, where a uniform ranking scores "
        f"{test_results['testA']['chance'].get('all:r1', float('nan')):.1f}. On Who&When Pro it "
        f"reaches {test_results['testB']['v3']['r1']:.1f} against a chance rate of "
        f"{test_results['testB']['chance'].get('all:r1', float('nan')):.1f} — **below chance.** A "
        "scorer can be very good on the corpus it was fitted to and carry none of it across.",
        "",
        "**It does bear on the question the appendix on scorer v2 said it could not settle, but "
        "it does not settle it either.** Three scorers, three training sources, one target:",
        "",
        "| scorer | trained on | recall@1 on Who&When |",
        "|---|---|---:|",
        "| v1 (frozen) | injected faults, **a different corpus** | 5.5 |",
        f"| **v3 (here)** | **mostly injected + some natural faults, a different corpus** | "
        f"**{test_results['testA']['v3']['r1']:.1f}** |",
        "| v2 (cross-validated) | natural faults, **the target corpus itself** | 30.7 |",
        "",
        "**What the three rows support, and nothing more: training on an outside corpus that "
        "included natural failures did not transfer, while a scorer fitted inside the target "
        "corpus does far better.** **This does not separate the fault's origin from the corpus**, "
        "for two reasons that compound. **(1)** v3's training set is "
        f"{_n_train_for(candidates, 'aftraj-planted')} planted runs to "
        f"{_n_train_for(candidates, 'aftraj-natural')} natural ones, so the step from v1 to v3 "
        "added natural failures to a planted corpus rather than replacing one origin with the "
        "other. **(2)** AFTraj differs from Who&When in log length, agent roles, task mix and "
        "harness as well as in fault origin, so every row here moves several things at once. "
        "**Separating them still needs natural and planted failures over logs matched on length "
        "and format**, which is exactly what the scorer v2 appendix said and what this experiment "
        "does not provide. An earlier version of this report read these rows as showing that the "
        "corpus and not the origin is what matters; that reading is withdrawn.",
        "",
        "**The gate built on v3 carries no information.** It escalates "
        + ", ".join(f"{m4.pct(r['rate'])} on {name}" for name, r in router.items())
        + " — v3 almost never names the step the cheap model named — and at those rates the router "
        "lands on top of its own random control ("
        + "; ".join(
            f"{name}: {m4.pct(r['accuracy'])} against {m4.pct(r['random'])}"
            for name, r in router.items()
        )
        + "). A scorer at chance makes a gate at chance. That is the expected result and is stated "
        "rather than left for a reader to work out.",
        "",
        "⚠️ **v1's 90.0 recall@1 on Who&When Pro is not a comparison with v3.** Who&When Pro's "
        "train split is what v1 was fitted on, so that row measures in-domain performance. It is "
        "in the table only to show the size of the in-domain/out-of-domain gap that frames all of "
        "this.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
