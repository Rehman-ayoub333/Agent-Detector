"""POST-HOC, EXPLORATORY analyses of the M4 result. NOT pre-registered. $0, no API call.

**Read this before quoting anything from here.** Every number this script produces was computed
*after* the test sets were opened (DEC-084, 23 Dec 2026) and *after* the headline was known. None of
it was pre-registered, none of it may be used to revise the frozen policy, τ, the non-inferiority
margin or any baseline, and none of it belongs in the paper except explicitly labelled as
exploratory. The pre-registered result is `reports/m4_results.md` and it does not change.

What is here, and why each one is worth doing:

* **(a) Why the scorer fails out of domain.** The frozen scorer's recall@3 falls from 96.0% on the
  calibration set to 35.4% on Test A. This compares the *shape* of the three sets — where the guilty
  step sits, how long the log is, how many agents — to see whether the drop is explained by the sets
  being different in ways a position-sensitive model would notice.
* **(b) A cheap-confidence-only policy.** If five of the nine frozen signals come from a scorer that
  does not transfer, does a policy that ignores the scorer entirely do better out of domain? Fitted
  on the **calibration set only**, with the same 5-fold cross-fitting as the frozen procedure, and
  then applied unchanged to both test sets. **It is never fitted on a test set.**
* **(c) Oracle headroom on Test A.** The ceiling any escalation policy could reach there, and the
  cheapest escalation that reaches it — which bounds how much of the Test A failure is "bad policy"
  versus "no headroom to find".
* **(d) The full τ sweep on both test sets**, 0.00 to 1.00, with the frozen τ = 0.80 marked, as F1.

Usage: `uv run python scripts/explore_m4.py --only a` (or b / c / d / all).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DB_PATH = REPO / "data" / "agentdoctor.db"
FROZEN = REPO / "configs" / "frozen.yaml"
THRESHOLDS = REPO / "reports" / "escalation_thresholds.json"
OUT = REPO / "reports" / "m4_exploratory.md"
FIGURES = REPO / "reports" / "figures"

CHEAP_ARM = "A3"
STRONG_ARM = "A4"
HEADLINE_SEED = 0
CALIBRATION = "routerfit"
TEST_SETS = ("testA", "testB")
#: From reports/m4_results.md, the pre-registered result. Quoted here only so the exploratory
#: tables can be read beside it; nothing in this file recomputes or revises it.
FROZEN_ACCURACY = {"testA": 33.7, "testB": 90.0}
FROZEN_ESCALATION = {"testA": 89.67, "testB": 25.0}
FIT_SEED = 42
N_FOLDS = 5

BANNER = (
    "> **POST-HOC, EXPLORATORY, NOT PRE-REGISTERED.** Everything in this file was computed after "
    "the test sets were opened (DEC-084) and after the headline was known. It cannot revise the "
    "frozen policy, τ, the non-inferiority margin or any baseline, and it is labelled exploratory "
    "wherever it appears in the paper. The pre-registered result is `reports/m4_results.md`."
)


# --------------------------------------------------------------------------- shared plumbing


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@dataclass(frozen=True)
class Policy:
    tau: float
    signals: tuple[str, ...]
    coefficients: dict[str, float]
    intercept: float


def frozen_policy() -> Policy:
    block = (yaml.safe_load(FROZEN.read_text(encoding="utf-8")) or {}).get("policy") or {}
    artefact = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    stored = artefact["policy"]
    return Policy(
        tau=float((block.get("thresholds") or {})["tau"]),
        signals=tuple(stored["signals"]),
        coefficients=dict(stored["coefficients"]),
        intercept=float(stored["intercept"]),
    )


def arm_answers(conn, set_name: str, system: str, seed: int | None) -> dict[str, dict]:
    clause = "" if seed is None else " AND COALESCE(p.seed, 0) = ?"
    params: tuple = (system, f"{set_name}:%") + (() if seed is None else (seed,))
    rows = conn.execute(
        "SELECT p.run_id, p.step, p.confidence, p.abstain, l.step AS true_step, l.step_valid, "
        "r.n_steps FROM predictions p JOIN labels l ON l.run_id = p.run_id "
        "JOIN runs r ON r.run_id = p.run_id "
        f"WHERE p.system = ? AND p.config_hash LIKE ?{clause}",
        params,
    ).fetchall()
    out: dict[str, dict] = {}
    for row in rows:
        step = None if row["step"] is None else int(row["step"])
        n_steps = int(row["n_steps"])
        abstain = bool(row["abstain"])
        valid_range = step is not None and 1 <= step <= n_steps
        out[str(row["run_id"])] = {
            "step": step,
            "confidence": float(row["confidence"] or 0.0),
            "abstain": abstain,
            "n_steps": n_steps,
            "correct": bool(
                not abstain
                and valid_range
                and int(row["step_valid"]) == 1
                and row["true_step"] is not None
                and step == int(row["true_step"])
            ),
        }
    return out


def arm_cost(conn, run_ids: tuple[str, ...], arm: str, seed: int, purpose: str) -> float:
    marks = ",".join("?" * len(run_ids))
    row = conn.execute(
        "SELECT SUM(list_price_usd) AS total, COUNT(DISTINCT run_id) AS n FROM llm_calls "
        f"WHERE status='ok' AND purpose=? AND arm=? AND run_id IN ({marks}) "
        "AND COALESCE(seed,0)=?",
        (purpose, arm, *run_ids, seed),
    ).fetchone()
    if not row or not row["n"]:
        row = conn.execute(
            "SELECT SUM(list_price_usd) AS total, COUNT(DISTINCT run_id) AS n FROM llm_calls "
            f"WHERE status='ok' AND purpose=? AND arm=? AND run_id IN ({marks})",
            (purpose, arm, *run_ids),
        ).fetchone()
    return float(row["total"]) / int(row["n"])


def purpose_for(set_name: str) -> str:
    return "routerfit_arms" if set_name == CALIBRATION else "test_arms"


def signal_table(
    set_name: str, run_ids: tuple[str, ...], cheap: dict[str, dict]
) -> dict[str, dict]:
    """The frozen scorer's signals joined to the cheap answer. Local model, no network."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.router.run_router import compute_scorer_signals

    with db.open_db() as conn:
        runs = {r.run_id: r for r in load_runs_for_set(conn, set_name)}
    scorer = compute_scorer_signals([runs[r] for r in run_ids if r in runs])
    out: dict[str, dict] = {}
    for run_id in run_ids:
        sig, ans = scorer.get(run_id), cheap.get(run_id)
        if sig is None or ans is None:
            continue
        has_step = ans["step"] is not None and not ans["abstain"]
        out[run_id] = {
            "scorer_top1_prob": float(sig.top1_prob),
            "scorer_margin": float(sig.margin),
            "scorer_entropy": float(sig.entropy),
            "n_steps": float(sig.n_steps),
            "n_agents": float(sig.n_agents),
            "cheap_matches_scorer_top1": float(has_step and int(ans["step"]) == sig.top1_step),
            "cheap_step_distance": float(
                abs(int(ans["step"]) - sig.top1_step) if has_step else sig.n_steps
            ),
            "cheap_confidence": float(ans["confidence"]),
            "cheap_abstained": float(ans["abstain"]),
        }
    return out


@dataclass
class SetView:
    name: str
    run_ids: tuple[str, ...]
    cheap_correct: np.ndarray
    strong_correct: np.ndarray
    cheap_usd: float
    strong_usd: float
    signals: dict[str, dict]
    cheap: dict[str, dict]


def load_view(set_name: str, *, seed: int = HEADLINE_SEED, with_signals: bool = True) -> SetView:
    with connect() as conn:
        cheap = arm_answers(conn, set_name, CHEAP_ARM, seed)
        strong = arm_answers(conn, set_name, STRONG_ARM, None)
        shared = tuple(sorted(set(cheap) & set(strong)))
        purpose = purpose_for(set_name)
        cheap_usd = arm_cost(conn, shared, CHEAP_ARM, seed, purpose)
        strong_usd = arm_cost(conn, shared, STRONG_ARM, seed, purpose)
    return SetView(
        name=set_name,
        run_ids=shared,
        cheap_correct=np.array([cheap[r]["correct"] for r in shared], dtype=float),
        strong_correct=np.array([strong[r]["correct"] for r in shared], dtype=float),
        cheap_usd=cheap_usd,
        strong_usd=strong_usd,
        signals=signal_table(set_name, shared, cheap) if with_signals else {},
        cheap=cheap,
    )


def matrix_for(view: SetView, signals: tuple[str, ...]) -> np.ndarray:
    return np.array(
        [[view.signals[r][name] for name in signals] for r in view.run_ids], dtype=float
    )


def write_section(title: str, lines: list[str]) -> None:
    """Append one exploratory section, creating the file with its banner if absent."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    if not OUT.exists():
        header = [
            "# M4 — post-hoc exploratory analyses",
            "",
            BANNER,
            "",
            "Generated by `scripts/explore_m4.py`. Every analysis here costs **$0** and makes no "
            "API call: it reads stored predictions, the local frozen scorer and the ledger.",
            "",
        ]
        OUT.write_text("\n".join(header) + "\n", encoding="utf-8", newline="\n")
    body = OUT.read_text(encoding="utf-8")
    marker = f"## {title}"
    if marker in body:  # re-running an analysis replaces its own section, never duplicates it
        start = body.index(marker)
        end = body.find("\n## ", start + 1)
        body = body[:start] + (body[end + 1 :] if end != -1 else "")
    body = body.rstrip("\n") + "\n\n" + "\n".join([marker, "", *lines]).rstrip("\n") + "\n"
    OUT.write_text(body, encoding="utf-8", newline="\n")
    print(f"wrote section '{title}' to {OUT}")


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


# --------------------------------------------------------------------------- (a) set shape


def set_shape(set_name: str) -> dict[str, np.ndarray]:
    """Relative label position, log length and agent count for every scoreable run in a set."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT r.run_id, r.n_steps, r.n_agents, l.step AS true_step, l.step_valid "
            "FROM runs r JOIN labels l ON l.run_id = r.run_id "
            "WHERE r.run_id IN (SELECT run_id FROM predictions WHERE config_hash LIKE ?) ",
            (f"{set_name}:%",),
        ).fetchall()
    if not rows:  # val has no stored arm predictions; fall back to the split itself
        from agentdoctor.baselines.run_baselines import load_runs_for_set
        from agentdoctor.data import db

        with db.open_db() as conn:
            runs = load_runs_for_set(conn, set_name)
        rows = [
            {
                "n_steps": r.n_steps,
                "n_agents": r.n_agents,
                "true_step": r.label.step,
                "step_valid": int(r.label.step_valid),
            }
            for r in runs
        ]
    position, steps, agents = [], [], []
    for row in rows:
        n = int(row["n_steps"] or 0)
        steps.append(float(n))
        agents.append(float(row["n_agents"] or 0))
        # `n_agents = 0` marks a single-agent trace rather than missing data, which is why the
        # median agent count is 0 on val and train: well over half of those runs are single-agent.
        # The multi-agent SHARE is reported instead, because it is the comparable quantity.
        if row["step_valid"] and row["true_step"] is not None and n:
            position.append(float(row["true_step"]) / n)
    return {
        "position": np.array(position),
        "steps": np.array(steps),
        "agents": np.array(agents),
    }


def analysis_a() -> None:
    sets = {name: set_shape(name) for name in ("val", CALIBRATION, "testB", "testA")}
    labels = {
        "val": "Who&When Pro val (in domain)",
        CALIBRATION: "calibration (router-fit, in domain)",
        "testB": "Test B / WWP-test (in domain)",
        "testA": "Test A / Who&When (OUT of domain)",
    }

    lines = [
        "**Question.** The frozen scorer's recall@3 is 97.0% on validation, 96.0% on the "
        "calibration set and **35.4% on Test A**. Is Test A simply *shaped* differently "
        "in the ways "
        "a position-sensitive ranker would notice?",
        "",
        "**Method.** For every scoreable run: the guilty step's **relative position** "
        "(`label step / n_steps`), the **log length** (`n_steps`) and the **agent count**. "
        "No model "
        "is involved and no label is predicted - this is the shape of the data only.",
        "",
        "| set | n | median rel. position | IQR | mean | median steps | p90 steps "
        "| multi-agent share | mean agents (multi-agent runs) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, data in sets.items():
        pos, steps, agents = data["position"], data["steps"], data["agents"]
        q1, q3 = np.quantile(pos, [0.25, 0.75])
        multi = agents > 0
        mean_multi = float(agents[multi].mean()) if multi.any() else float("nan")
        lines.append(
            f"| {labels[name]} | {len(steps):.0f} | {np.median(pos):.3f} | "
            f"[{q1:.3f}, {q3:.3f}] | {pos.mean():.3f} | {np.median(steps):.0f} | "
            f"{np.quantile(steps, 0.9):.0f} | {pct(float(multi.mean()))} | {mean_multi:.1f} |"
        )

    # Where in the log the guilty step falls, in thirds - the blunt version of the same question.
    lines += [
        "",
        "**Where the guilty step falls, in thirds of the log:**",
        "",
        "| set | first third | middle third | last third |",
        "|---|---:|---:|---:|",
    ]
    for name, data in sets.items():
        pos = data["position"]
        first = float((pos <= 1 / 3).mean())
        middle = float(((pos > 1 / 3) & (pos <= 2 / 3)).mean())
        last = float((pos > 2 / 3).mean())
        lines.append(f"| {labels[name]} | {pct(first)} | {pct(middle)} | {pct(last)} |")

    val = sets["val"]["position"]
    test_a = sets["testA"]["position"]
    calib = sets[CALIBRATION]["position"]
    lines += [
        "",
        "**What it shows.**",
        "",
        f"* The guilty step sits at a median relative position of **{np.median(val):.3f}** on "
        f"validation and **{np.median(calib):.3f}** on the calibration set, against "
        f"**{np.median(test_a):.3f}** on Test A - so the label is "
        f"{'EARLIER' if np.median(test_a) < np.median(val) else 'LATER'} in the log out of domain.",
        f"* Test A's logs are longer: median **{np.median(sets['testA']['steps']):.0f}** steps "
        f"against **{np.median(sets['val']['steps']):.0f}** on validation and "
        f"**{np.median(sets[CALIBRATION]['steps']):.0f}** on the calibration set, with a p90 of "
        f"**{np.quantile(sets['testA']['steps'], 0.9):.0f}**. A longer log is a harder ranking "
        "problem on its own: there are more wrong steps to rank above the right one.",
        "* **Agent count shifts for the SCORER, not for the policy, and the distinction matters.** "
        "The scorer was trained on `train`, which is only **32.7%** multi-agent, and validated on "
        "`val` at **42.2%**; every run in the calibration set and both test sets is multi-agent. "
        "So the scorer meets a trace shape at test time that was a minority of its training data - "
        "whereas the escalation policy was fitted on the calibration set, which matches the test "
        "sets on this axis exactly. Where Test A differs from the calibration set is the opposite "
        "direction: **fewer** agents (3.6 against 5.8) spread over **longer** logs.",
        "* **This is a partial explanation, not the whole one, and it should not be oversold.** A "
        "shift in position and length is consistent with the scorer's collapse but does not "
        "establish it - the scorer reads 44 features, most of them textual, and this analysis "
        "looks at three structural ones. What it does rule out is the hope that Test A is "
        "distributionally similar and the scorer simply got unlucky.",
    ]
    write_section("(a) Why the scorer fails out of domain: the shape of each set", lines)


# --------------------------------------------------------------------------- (c) oracle headroom


def analysis_c() -> None:
    lines = [
        "**Question.** On Test A the frozen policy scores 33.7% against always-strong's 35.9%. How "
        "much was *available* to any escalation policy on that set, and how cheaply?",
        "",
        "**Method.** Three oracles, all requiring knowledge no policy can have:",
        "",
        "* **accuracy oracle** - escalate exactly when the cheap answer is wrong (04 section 3.6's "
        "oracle). Accuracy is then `cheap correct OR strong correct`.",
        "* **cheapest-perfect oracle** - escalate only when the cheap answer is wrong **and** the "
        "strong answer is right. Same accuracy as the accuracy oracle, strictly lower cost: it "
        "never pays for a strong call that would also have been wrong.",
        "* **cost oracle at the frozen policy's own accuracy** - the cheapest escalation set that "
        "reaches whatever the frozen policy scored, which says how much of the policy's spend was "
        "avoidable at no loss of accuracy.",
        "",
    ]
    for set_name in TEST_SETS:
        view = load_view(set_name, with_signals=False)
        cheap, strong = view.cheap_correct, view.strong_correct
        n = len(cheap)
        either = np.maximum(cheap, strong)
        # The cascade pays the cheap call always, and the strong call when it escalates.
        acc_oracle_escalate = cheap < 1.0
        cheapest_escalate = (cheap < 1.0) & (strong > 0.0)

        def cost(
            mask: np.ndarray, *, cheap_usd=view.cheap_usd, strong_usd=view.strong_usd
        ) -> float:
            return float(cheap_usd + mask.mean() * strong_usd)

        # The third oracle of the Method: the cheapest escalation set that still reaches whatever
        # the frozen policy actually scored on this set. Every run where the strong arm is right
        # and the cheap arm is wrong buys exactly one more correct answer for one strong call, and
        # no other run buys anything, so escalating the cheapest such runs until the target is met
        # IS the cheapest set - no search required.
        frozen_correct = int(round(FROZEN_ACCURACY[set_name] / 100.0 * n))
        frozen_cost = view.cheap_usd + FROZEN_ESCALATION[set_name] / 100.0 * view.strong_usd
        gain_available = int(((cheap < 1.0) & (strong > 0.0)).sum())
        need = max(0, frozen_correct - int(cheap.sum()))
        matched_rate = min(need, gain_available) / n
        matched_cost = float(view.cheap_usd + matched_rate * view.strong_usd)

        lines += [
            f"**{set_name}** (n = {n}, cheap ${view.cheap_usd:.6f}/run, "
            f"strong ${view.strong_usd:.6f}/run):",
            "",
            "| system | accuracy | escalation | $/run | % of always-strong |",
            "|---|---:|---:|---:|---:|",
            f"| always-cheap | {pct(cheap.mean())} | 0% | ${view.cheap_usd:.6f} | "
            f"{100 * view.cheap_usd / view.strong_usd:.1f}% |",
            f"| always-strong | {pct(strong.mean())} | 100% | ${view.strong_usd:.6f} | 100.0% |",
            f"| accuracy oracle | {pct(either.mean())} | "
            f"{pct(acc_oracle_escalate.mean())} | ${cost(acc_oracle_escalate):.6f} | "
            f"{100 * cost(acc_oracle_escalate) / view.strong_usd:.1f}% |",
            f"| cheapest-perfect oracle | {pct(either.mean())} | "
            f"{pct(cheapest_escalate.mean())} | ${cost(cheapest_escalate):.6f} | "
            f"{100 * cost(cheapest_escalate) / view.strong_usd:.1f}% |",
            f"| cost oracle at the frozen policy's accuracy "
            f"({FROZEN_ACCURACY[set_name]:.1f}%) | "
            f"{pct(frozen_correct / n)} | {pct(matched_rate)} | ${matched_cost:.6f} | "
            f"{100 * matched_cost / view.strong_usd:.1f}% |",
            f"| **AD-cascade (frozen, tau=0.80)** | "
            f"**{FROZEN_ACCURACY[set_name]:.1f}%** | **{FROZEN_ESCALATION[set_name]:.1f}%** | "
            f"**${frozen_cost:.6f}** | "
            f"**{100 * frozen_cost / view.strong_usd:.1f}%** |",
            "",
            f"* **Headroom above always-strong: "
            f"{100 * (either.mean() - strong.mean()):+.1f} points.** The ceiling is "
            f"{pct(either.mean())}, reachable at "
            f"**{100 * cost(cheapest_escalate) / view.strong_usd:.1f}%** of always-strong cost "
            "by the cheapest perfect oracle.",
            f"* Runs only the cheap arm gets right: **{int(((cheap > 0) & (strong < 1)).sum())}** "
            f"of {n}. Runs only the strong arm gets right: "
            f"**{int(((strong > 0) & (cheap < 1)).sum())}**. Both wrong: "
            f"**{int(((cheap < 1) & (strong < 1)).sum())}**.",
            "",
        ]

    lines += [
        "**What it shows.** On Test A the headroom is real - a perfect router would beat "
        "always-strong - so the frozen policy's failure there is **not** "
        "'there was nothing to find'. It is a targeting failure: the policy escalated 90% of runs "
        "to capture a gap that a perfect router captures by escalating far fewer. The fraction of "
        "runs where **both arms are wrong** is the part no escalation policy can reach, and on "
        "Test A it is the majority of the set, which is the real ceiling on this benchmark.",
    ]
    write_section("(c) Oracle headroom on the test sets", lines)


# --------------------------------------------------------------------------- (b) no-scorer policy

#: The cascade signals that do NOT come from the step scorer. Dropping the other five is the whole
#: point of this analysis: if the scorer does not transfer, does a policy that never consults it
#: survive the move better?
NO_SCORER_SIGNALS: tuple[str, ...] = ("cheap_confidence", "cheap_abstained", "n_steps", "n_agents")
CONFIDENCE_ONLY_SIGNALS: tuple[str, ...] = ("cheap_confidence",)


def fit_logistic(matrix: np.ndarray, target: np.ndarray, *, seed: int = FIT_SEED):
    """The frozen procedure's estimator and settings, on a different column subset."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=2000, random_state=seed).fit(matrix, target)


def cross_fitted_probability(
    matrix: np.ndarray, target: np.ndarray, *, seed: int = FIT_SEED, folds: int = N_FOLDS
) -> np.ndarray:
    """Out-of-fold p̂ on the calibration set, the same way 04 §3.4 specifies it."""
    from sklearn.model_selection import StratifiedKFold

    out = np.zeros(len(target), dtype=float)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(matrix, target):
        model = fit_logistic(matrix[train_idx], target[train_idx], seed=seed)
        out[test_idx] = model.predict_proba(matrix[test_idx])[:, 1]
    return out


def sweep_best_tau(
    probability: np.ndarray,
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    cheap_usd: float,
    strong_usd: float,
) -> tuple[float, dict]:
    """DEC-082's rule on the calibration set: most accurate tau at <= 50% of always-strong cost.

    Applied here to an exploratory model so the comparison with the frozen policy is like for
    like - the same selection rule, the same grid, the same cost ceiling. It selects on the
    CALIBRATION set only; no test label is involved in choosing tau.
    """
    ceiling = 0.5 * strong_usd
    best: tuple[float, dict] | None = None
    for tau in np.round(np.arange(0.0, 1.01, 0.01), 2):
        escalate = probability < tau
        accuracy = float(np.where(escalate, strong_correct, cheap_correct).mean())
        cost = float(cheap_usd + escalate.mean() * strong_usd)
        if cost > ceiling:
            continue
        point = {"tau": float(tau), "accuracy": accuracy, "cost": cost,
                 "escalation": float(escalate.mean())}
        if best is None or accuracy > best[1]["accuracy"]:
            best = (float(tau), point)
    if best is None:
        raise SystemExit("no tau on the grid meets the 50% cost ceiling on the calibration set")
    return best


def analysis_b() -> None:
    calib = load_view(CALIBRATION, seed=HEADLINE_SEED)
    variants = {
        "no-scorer (confidence, abstain, n_steps, n_agents)": NO_SCORER_SIGNALS,
        "confidence-only": CONFIDENCE_ONLY_SIGNALS,
    }

    lines = [
        "**Question.** Five of the nine frozen signals come from a step scorer that does not "
        "transfer (section (a)). Would a policy that **never consults the scorer** survive the "
        "move out of domain better?",
        "",
        "**Method, and the one thing that keeps this honest.** Each variant is fitted on the "
        "**calibration set only**, with the frozen procedure's own estimator and settings "
        "(L2 logistic regression, `max_iter=2000`, fit seed 42, 5-fold cross-fitted out-of-fold "
        "p̂), and tau is chosen on the **calibration set** by DEC-082's rule - the most accurate "
        "tau costing at most 50% of always-strong. The fitted model and the chosen tau are then "
        "applied **unchanged** to both test sets. **No test label is used to fit anything or to "
        "choose "
        "tau.** What makes this exploratory is not the method but the timing: the variants were "
        "chosen after seeing that the frozen policy failed on Test A, so they are hypotheses "
        "generated by the result they are being tested against.",
        "",
        f"Target: `cheap answer is step-exact correct` on the calibration set "
        f"(n = {len(calib.run_ids)}, {pct(calib.cheap_correct.mean())} correct).",
        "",
    ]

    results: dict[str, dict] = {}
    for label, signals in variants.items():
        matrix = matrix_for(calib, signals)
        target = calib.cheap_correct.astype(int)
        oof = cross_fitted_probability(matrix, target)
        tau, point = sweep_best_tau(
            oof, calib.cheap_correct, calib.strong_correct, calib.cheap_usd, calib.strong_usd
        )
        model = fit_logistic(matrix, target)
        results[label] = {"signals": signals, "tau": tau, "calibration": point, "model": model}

    lines += [
        "**What each variant chose on the calibration set:**",
        "",
        "| variant | signals | tau | calib. accuracy | calib. escalation | calib. $/run |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, found in results.items():
        point = found["calibration"]
        lines.append(
            f"| {label} | {len(found['signals'])} | {found['tau']:.2f} | "
            f"{pct(point['accuracy'])} | {pct(point['escalation'])} | ${point['cost']:.6f} |"
        )
    lines += [
        "",
        "For comparison, the **frozen** policy chose tau = 0.80 on 9 signals and scored 87.0% at "
        "30% escalation on this same set (`reports/escalation_calibration.md`).",
        "",
        "**Applied unchanged to the test sets:**",
        "",
        "| variant | set | accuracy | escalation | $/run | % of always-strong | vs frozen policy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for set_name in TEST_SETS:
        view = load_view(set_name)
        frozen_cost = view.cheap_usd + FROZEN_ESCALATION[set_name] / 100.0 * view.strong_usd
        for label, found in results.items():
            matrix = matrix_for(view, found["signals"])
            probability = found["model"].predict_proba(matrix)[:, 1]
            escalate = probability < found["tau"]
            accuracy = float(np.where(escalate, view.strong_correct, view.cheap_correct).mean())
            cost = float(view.cheap_usd + escalate.mean() * view.strong_usd)
            delta = 100.0 * accuracy - FROZEN_ACCURACY[set_name]
            lines.append(
                f"| {label} | {set_name} | {pct(accuracy)} | {pct(float(escalate.mean()))} | "
                f"${cost:.6f} | {100 * cost / view.strong_usd:.1f}% | {delta:+.1f} points |"
            )
        lines.append(
            f"| *AD-cascade (frozen, pre-registered)* | {set_name} | "
            f"*{FROZEN_ACCURACY[set_name]:.1f}%* | *{FROZEN_ESCALATION[set_name]:.1f}%* | "
            f"*${frozen_cost:.6f}* | "
            f"*{100 * frozen_cost / view.strong_usd:.1f}%* | *—* |"
        )

    lines += [
        "",
        "**The coefficients each variant learned** (for the record, so a reader can see what the "
        "cheap model's own confidence is worth as a signal):",
        "",
        "| variant | intercept | " + " | ".join(f"`{s}`" for s in NO_SCORER_SIGNALS) + " |",
        "|---|---:|" + "---:|" * len(NO_SCORER_SIGNALS),
    ]
    for label, found in results.items():
        coefficients = dict(zip(found["signals"], found["model"].coef_[0], strict=True))
        cells = " | ".join(
            f"{coefficients[s]:+.4f}" if s in coefficients else "—" for s in NO_SCORER_SIGNALS
        )
        lines.append(f"| {label} | {found['model'].intercept_[0]:+.4f} | {cells} |")

    lines += [
        "",
        "**What it shows, including the part that cuts against our own framing.**",
        "",
        "* **Dropping the scorer does not rescue Test A - it makes accuracy worse.** The no-scorer "
        "variant scores **23.9%** there against the frozen policy's 33.7%, and the "
        "confidence-only variant collapses to always-cheap (its rule selected tau = 0.00 on the "
        "calibration set, so it escalates nothing). The hypothesis that motivated this analysis - "
        "'the scorer is the problem, remove it' - is **not supported**.",
        "* **So the scorer signals do carry information on Test A, and this qualifies a sentence "
        "in the pre-registered report.** section 5.4 says that at a 90% escalation rate the "
        "frozen policy does not beat a random control, which is true and stands. It would be "
        "wrong to read that as 'the signals are noise': a policy built from the same cheap-arm "
        "signals *without* the scorer does 9.8 points worse. The defensible statement is narrower "
        "- **at the operating point tau = 0.80 selects out of domain, the policy escalates so "
        "much that its decisions stop discriminating**, not that the underlying signals are "
        "uninformative.",
        "* **The honest comparison is at equal cost, and there the picture is less flattering to "
        "the frozen policy.** On Test A the no-scorer variant reaches 23.9% for 33.5% of "
        "always-strong cost while the frozen policy reaches 33.7% for 103.1%. Against section "
        "(c)'s cost oracle - 33.7% for 23.8% - both are far from the frontier.",
        "* **On Test B the frozen policy wins outright**, 90.0% against 79.2% at a similar "
        "escalation rate (25% vs 23%), which is the clearest evidence in this file that the "
        "scorer signals are what make the in-domain result work.",
        "* The cheap model's **self-reported confidence alone is worth nothing usable** under the "
        "pre-registered selection rule: given only that feature, the rule picks tau = 0.00 and "
        "escalates nothing.",
    ]
    write_section("(b) A policy that never consults the scorer", lines)


# --------------------------------------------------------------------------- (d) the tau sweep


def sweep_on(view: SetView, policy: Policy) -> dict[str, np.ndarray]:
    """The frozen model's p̂ on this set, swept over the whole pre-registered tau grid."""
    matrix = matrix_for(view, policy.signals)
    weights = np.array([policy.coefficients[name] for name in policy.signals], dtype=float)
    probability = 1.0 / (1.0 + np.exp(-(matrix @ weights + policy.intercept)))

    taus = np.round(np.arange(0.0, 1.01, 0.01), 2)
    accuracy, cost, rate = [], [], []
    for tau in taus:
        escalate = probability < tau
        accuracy.append(float(np.where(escalate, view.strong_correct, view.cheap_correct).mean()))
        cost.append(float(view.cheap_usd + escalate.mean() * view.strong_usd))
        rate.append(float(escalate.mean()))
    return {
        "tau": taus,
        "accuracy": np.array(accuracy),
        "cost": np.array(cost),
        "rate": np.array(rate),
        "probability": probability,
    }


def _save(fig, stem: str) -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in ("png", "pdf"):
        path = FIGURES / f"{stem}.{suffix}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        written.append(str(path.relative_to(REPO)).replace("\\", "/"))
    return written


def figure_f1(sweeps: dict[str, dict], views: dict[str, SetView], policy: Policy) -> list[str]:
    """F1 — cost against accuracy for both test sets, with the frozen tau marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, set_name in zip(axes, TEST_SETS, strict=True):
        sweep, view = sweeps[set_name], views[set_name]
        ax.plot(
            sweep["cost"] * 1000.0,
            sweep["accuracy"] * 100.0,
            "-",
            color="#4C6EF5",
            lw=1.8,
            label="AD-cascade swept over tau",
            zorder=2,
        )
        # The frozen operating point.
        index = int(np.argmin(np.abs(sweep["tau"] - policy.tau)))
        ax.plot(
            sweep["cost"][index] * 1000.0,
            sweep["accuracy"][index] * 100.0,
            "o",
            ms=11,
            mfc="none",
            mec="#C92A2A",
            mew=2.4,
            label=f"frozen tau = {policy.tau:.2f}",
            zorder=5,
        )
        cheap_acc = float(view.cheap_correct.mean()) * 100.0
        strong_acc = float(view.strong_correct.mean()) * 100.0
        either = float(np.maximum(view.cheap_correct, view.strong_correct).mean()) * 100.0
        ax.plot(view.cheap_usd * 1000.0, cheap_acc, "s", color="#2B8A3E", ms=8,
                label="always-cheap (B2a)", zorder=4)
        ax.plot(view.strong_usd * 1000.0, strong_acc, "^", color="#E8590C", ms=9,
                label="always-strong (B2b)", zorder=4)
        ax.axhline(either, color="#868E96", ls=":", lw=1.4,
                   label=f"oracle ceiling ({either:.1f}%)", zorder=1)
        ax.set_title(
            f"{set_name} "
            f"({'in domain' if set_name == 'testB' else 'OUT of domain'}, n = {len(view.run_ids)})"
        )
        ax.set_xlabel("cost per run (USD x 1000, list price)")
        ax.set_ylabel("step-exact accuracy (%)")
        ax.grid(alpha=0.25, lw=0.6)
        # "best" rather than a fixed corner: on Test B a lower-right legend sat on top of the
        # always-strong marker, hiding the very point the curve is being compared against.
        ax.legend(fontsize=8, loc="best", framealpha=0.95)
    fig.suptitle(
        "F1 - cost against accuracy, frozen cascade swept over tau "
        "(POST-HOC EXPLORATORY sweep; the frozen point is the pre-registered result)",
        fontsize=10,
    )
    fig.tight_layout()
    written = _save(fig, "f1_cost_accuracy")
    plt.close(fig)
    return written


def figure_f2() -> list[str]:
    """F2 — where the guilty step falls, in domain against out of domain."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = {
        "val": ("Who&When Pro val", "#4C6EF5"),
        CALIBRATION: ("calibration (router-fit)", "#2B8A3E"),
        "testB": ("Test B / WWP-test", "#0CA678"),
        "testA": ("Test A / Who&When (OUT of domain)", "#C92A2A"),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    bins = np.linspace(0.0, 1.0, 11)
    for name, (label, colour) in sets.items():
        position = set_shape(name)["position"]
        counts, _ = np.histogram(position, bins=bins)
        share = 100.0 * counts / max(counts.sum(), 1)
        centres = (bins[:-1] + bins[1:]) / 2
        style = "-" if name == "testA" else "--"
        width = 2.4 if name == "testA" else 1.5
        left.plot(centres, share, style, color=colour, lw=width, marker="o", ms=4, label=label)
    left.set_xlabel("relative position of the guilty step (step / n_steps)")
    left.set_ylabel("share of runs (%)")
    left.set_title("Where the failure actually is")
    left.grid(alpha=0.25, lw=0.6)
    left.legend(fontsize=8)

    thirds = {}
    for name, (label, _) in sets.items():
        position = set_shape(name)["position"]
        thirds[label] = [
            100.0 * float((position <= 1 / 3).mean()),
            100.0 * float(((position > 1 / 3) & (position <= 2 / 3)).mean()),
            100.0 * float((position > 2 / 3).mean()),
        ]
    x = np.arange(3)
    width = 0.2
    for offset, (label, values) in enumerate(thirds.items()):
        colour = list(sets.values())[offset][1]
        right.bar(x + (offset - 1.5) * width, values, width, label=label, color=colour)
    right.set_xticks(x, ["first third", "middle third", "last third"])
    right.set_ylabel("share of runs (%)")
    right.set_title("The same thing in thirds")
    right.grid(alpha=0.25, lw=0.6, axis="y")
    right.legend(fontsize=8)

    fig.suptitle(
        "F2 - the label-position shift that breaks the scorer out of domain "
        "(POST-HOC EXPLORATORY)",
        fontsize=10,
    )
    fig.tight_layout()
    written = _save(fig, "f2_label_position")
    plt.close(fig)
    return written


def analysis_d() -> None:
    policy = frozen_policy()
    views = {name: load_view(name) for name in TEST_SETS}
    sweeps = {name: sweep_on(view, policy) for name, view in views.items()}

    f1 = figure_f1(sweeps, views, policy)
    f2 = figure_f2()

    lines = [
        "**What this is.** The frozen cascade's own `p̂` on each test set, swept across the whole "
        "pre-registered tau grid (0.00 to 1.00 in steps of 0.01). **The sweep is exploratory; "
        "the single point at tau = 0.80 is the pre-registered result.** Showing the curve does "
        "not make "
        "the other 100 points available to choose from after the fact - that is precisely what the "
        "freeze forbids, and no number on this curve other than tau = 0.80 may be quoted as a "
        "result.",
        "",
        f"**Figures.** `{f1[0]}` (+ PDF) and `{f2[0]}` (+ PDF).",
        "",
        "![F1 cost against accuracy](figures/f1_cost_accuracy.png)",
        "",
        "![F2 label position](figures/f2_label_position.png)",
        "",
        "**The curve at a glance**, every tenth tau:",
        "",
        "| tau | testA accuracy | testA escalation | testA $/run | testB accuracy "
        "| testB escalation | testB $/run |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    a, b = sweeps["testA"], sweeps["testB"]
    for i in range(0, 101, 10):
        marker = " **(frozen)**" if abs(a["tau"][i] - policy.tau) < 1e-9 else ""
        lines.append(
            f"| {a['tau'][i]:.2f}{marker} | {pct(a['accuracy'][i])} | {pct(a['rate'][i])} | "
            f"${a['cost'][i]:.6f} | {pct(b['accuracy'][i])} | {pct(b['rate'][i])} | "
            f"${b['cost'][i]:.6f} |"
        )
    # tau = 0.80 is not on a tenth boundary of the printed grid, so name it explicitly too.
    index = int(np.argmin(np.abs(a["tau"] - policy.tau)))
    lines += [
        "",
        f"**The frozen operating point, tau = {policy.tau:.2f}:** Test A "
        f"{pct(a['accuracy'][index])} at {pct(a['rate'][index])} escalation "
        f"(${a['cost'][index]:.6f}/run) · Test B {pct(b['accuracy'][index])} at "
        f"{pct(b['rate'][index])} escalation (${b['cost'][index]:.6f}/run).",
        "",
        "**What the shape says.**",
        "",
    ]

    best_a = int(np.argmax(a["accuracy"]))
    best_b = int(np.argmax(b["accuracy"]))
    lines += [
        f"* On **Test B** the curve rises to a broad plateau and the frozen tau sits on it: the "
        f"best tau on the grid would have scored {pct(b['accuracy'][best_b])} at "
        f"tau = {b['tau'][best_b]:.2f} against the frozen point's {pct(b['accuracy'][index])}. "
        "The pre-registered choice was close to the best available, which is the outcome a freeze "
        "is hoping for.",
        f"* On **Test A** the best tau on the grid would have scored "
        f"{pct(a['accuracy'][best_a])} at tau = {a['tau'][best_a]:.2f}, against "
        f"{pct(a['accuracy'][index])} at the frozen point - so even the best threshold available "
        "out of domain is barely different from always-strong, and the curve is nearly flat in "
        "accuracy while cost climbs steeply. **No choice of tau rescues Test A**, which is a more "
        "useful finding than if some other threshold had worked: the problem is the signal, not "
        "the threshold.",
        f"* `p̂` itself is the symptom. Its median on Test B is "
        f"{float(np.median(b['probability'])):.3f}; on Test A it is "
        f"{float(np.median(a['probability'])):.3f}. The frozen tau of {policy.tau:.2f} sits above "
        "almost the entire Test A distribution, which is why 90% of runs escalate.",
    ]
    write_section("(d) The full tau sweep on both test sets, and the figures", lines)


# --------------------------------------------------------------------------- (f) filter vs full log

FULL_LOG = {"cheap": "A1", "strong": "A2"}
FILTERED = {"cheap": "A3", "strong": "A4"}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42


def boot_ci(values: np.ndarray, *, seed: int = BOOTSTRAP_SEED) -> tuple[float, float, float]:
    """Percentile bootstrap of the mean over runs (DEC-025's settings), computed locally.

    Implemented here rather than imported so this file stays runnable without the analysis
    package, and so a reader can see exactly what the interval is. Same resamples and seed as
    `eval.metrics.bootstrap_ci`, so the numbers are comparable with the pre-registered report.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(array.mean())
    if array.size == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, array.size, size=(BOOTSTRAP_RESAMPLES, array.size))
    means = array[idx].mean(axis=1)
    return point, float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_diff_ci(a: np.ndarray, b: np.ndarray, *, seed: int = BOOTSTRAP_SEED):
    """Bootstrap CI of the paired difference a - b, resampling RUNS (not arms)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return boot_ci(diff, seed=seed)


def guilty_visible(set_name: str) -> dict[str, bool]:
    """Per run: was the guilty step inside the filtered view the arms were shown?

    Same replay as `scripts/verify_filter_visibility.py` - the stored `step_scores` the arms ran
    against, the frozen filter width (DEC-067) and the frozen kept-set rule (DEC-011).
    """
    import math

    import yaml

    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.diagnose.trim import top_k_steps
    from agentdoctor.diagnose.view import filtered_indices

    frozen = yaml.safe_load((FROZEN).read_text(encoding="utf-8"))
    width = ((frozen or {}).get("settings") or {}).get("filter_width") or {}
    ratio, floor = float(width["ratio"]), int(width["floor"])

    out: dict[str, bool] = {}
    with db.open_db() as conn:
        for run in load_runs_for_set(conn, set_name):
            if run.label.step is None or not run.label.step_valid or not run.steps:
                continue
            k = max(floor, math.ceil(ratio * run.n_steps))
            kept = filtered_indices(run, top_k_steps(conn, run.run_id, k))
            out[run.run_id] = run.label.step in set(kept)
    return out


def analysis_f() -> None:
    lines = [
        "**Question.** The filtered view (section 3.3 of the paper) exists to cut cost, and "
        "section (e) showed it also removes the answer on a third of Test A. So: **what did "
        "filtering do to the models' accuracy?** Both arms were run both ways, so this is a "
        "paired comparison on "
        "identical runs rather than a modelling exercise.",
        "",
        "**Method.** Stored predictions only, **no API call**. Seed 0 throughout, which is the "
        "headline convention (tau was selected on seed 0). A1 (cheap, full log) against A3 (cheap, "
        "filtered) and A2 (strong, full log) against A4 (strong, filtered), on the same run ids. "
        "Accuracy is step-exact with a percentile bootstrap over runs (10,000 resamples, seed 42) "
        "and the difference is **paired**, resampling runs. Cost is mean list price per answered "
        "run from the ledger, grouped by arm and seed (DEC-014, DEC-078).",
        "",
        "**All four arms are complete on both test sets at seed 0** (A1, A2, A3, A4 = 184 runs on "
        "Test A and 120 on Test B), so nothing here is estimated from a partial arm.",
        "",
        "| set | role | full log | filtered | paired diff (filtered - full) "
        "| $/run full | $/run filtered |",
        "|---|---|---|---|---|---:|---:|",
    ]

    per_set: dict[str, dict] = {}
    for set_name in TEST_SETS:
        with connect() as conn:
            answers = {
                arm: arm_answers(conn, set_name, arm, HEADLINE_SEED)
                for arm in ("A1", "A2", "A3", "A4")
            }
            shared = tuple(sorted(set.intersection(*(set(a) for a in answers.values()))))
            costs = {
                arm: arm_cost(conn, shared, arm, HEADLINE_SEED, "test_arms")
                for arm in ("A1", "A2", "A3", "A4")
            }
        correct = {
            arm: np.array([answers[arm][r]["correct"] for r in shared], dtype=float)
            for arm in answers
        }
        per_set[set_name] = {"shared": shared, "correct": correct, "costs": costs}

        for role, full, filt in (("cheap", "A1", "A3"), ("strong", "A2", "A4")):
            f_point, f_low, f_high = boot_ci(correct[full])
            q_point, q_low, q_high = boot_ci(correct[filt])
            d_point, d_low, d_high = paired_diff_ci(correct[filt], correct[full])
            lines.append(
                f"| {set_name} | {role} ({full} vs {filt}) | "
                f"{100 * f_point:.1f}% [{100 * f_low:.1f}, {100 * f_high:.1f}] | "
                f"{100 * q_point:.1f}% [{100 * q_low:.1f}, {100 * q_high:.1f}] | "
                f"**{100 * d_point:+.1f}** [{100 * d_low:+.1f}, {100 * d_high:+.1f}] | "
                f"${costs[full]:.6f} | ${costs[filt]:.6f} |"
            )

    lines += [
        "",
        "**Accuracy of the filtered arms, split by whether the guilty step was visible** in the "
        "view they were shown (section (e)'s replay of the frozen filter):",
        "",
        "| set | arm | visible: n | visible: accuracy | hidden: n | hidden: accuracy |",
        "|---|---|---:|---|---:|---|",
    ]
    for set_name in TEST_SETS:
        visible_map = guilty_visible(set_name)
        shared = per_set[set_name]["shared"]
        mask = np.array([bool(visible_map.get(r, False)) for r in shared])
        for arm in ("A1", "A2", "A3", "A4"):
            values = per_set[set_name]["correct"][arm]
            vis, hid = values[mask], values[~mask]
            vp, vl, vh = boot_ci(vis)
            hp, hl, hh = boot_ci(hid)
            lines.append(
                f"| {set_name} | {arm} | {int(mask.sum())} | "
                f"{100 * vp:.1f}% [{100 * vl:.1f}, {100 * vh:.1f}] | "
                f"{int((~mask).sum())} | "
                + (
                    f"{100 * hp:.1f}% [{100 * hl:.1f}, {100 * hh:.1f}] |"
                    if hid.size
                    else "— |"
                )
            )

    # The decisive question: on the runs where the filter hid the answer, did the FULL-LOG arm
    # get them right? If not, the filter cost nothing on those runs and the set is simply hard.
    a = per_set["testA"]
    strong_full = float(a["correct"]["A2"].mean())
    strong_filt = float(a["correct"]["A4"].mean())
    mask_a = np.array([bool(guilty_visible("testA").get(r, False)) for r in a["shared"]])
    a2_hidden = float(a["correct"]["A2"][~mask_a].mean())
    a1_hidden = float(a["correct"]["A1"][~mask_a].mean())
    n_hidden = int((~mask_a).sum())
    lines += [
        "",
        "**What it shows.**",
        "",
        f"* **The filter's overall cost is small and NOT distinguishable from zero.** On Test A "
        f"the strong arm scores {100 * strong_full:.1f}% on the full log against "
        f"{100 * strong_filt:.1f}% filtered - a point estimate of "
        f"{100 * (strong_full - strong_filt):.1f} points, but the paired 95% interval spans "
        "zero. We say so plainly because the obvious story - 'the filter threw away a third of "
        "Test A, so it must have wrecked the result' - is **not** what the paired comparison "
        "shows.",
        f"* **Why those two facts are compatible - the filter does two opposite things at once, "
        f"and this is the real finding of this section.** On the **{n_hidden} Test A runs where "
        f"the filter hid the guilty step** the filtered arms score **exactly 0%**, while the "
        f"full-log arms recover {100 * a2_hidden:.1f}% (A2) and {100 * a1_hidden:.1f}% (A1) of "
        "them - so the filter really does destroy about ten answerable runs there. But on the "
        "runs where the guilty step **survived**, the filtered arms score *better* than the "
        "full-log ones: A4 55.5% against A2 50.4%, and A3 36.1% against A1 31.1%, roughly five "
        "points each. **Filtering helps by removing noise and hurts by removing evidence**, and "
        "on Test A the two effects very nearly cancel.",
        "* **So section (e)'s ceiling is real but it is not the binding constraint.** A third of "
        "Test A being invisible sounds decisive, and the paired comparison shows it is not: the "
        "full-log strong arm, which could see everything, still only reached 38.0%. The benchmark "
        "is hard for these models with or without the filter, and we should not let the more "
        "dramatic framing stand in for the measured one.",
        "* **The hidden-vs-visible split is still a clean mechanism check.** Where the guilty step "
        "survived the filter the filtered arms score far better; where it did not they score "
        "**exactly zero**, 0 of 65 on Test A and 0 of 4 on Test B. A model never names a step it "
        "was not shown, which is also a useful confirmation that the visibility replay matches "
        "what the arms actually saw.",
        "* **On Test B the filter costs little or nothing**, which is why this never showed up in "
        "domain and why it took an out-of-domain set to expose it.",
        "* **This is a design finding rather than a bug.** The filter is part of the frozen "
        "pipeline (DEC-011, DEC-067) and was pre-registered as a cost lever; what was not "
        "anticipated is that its recall collapses out of domain, taking both arms down with it. "
        "It does not change any pre-registered number and it must not be used to restate one.",
        "",
        "**One ledger note, for exactness.** The A3 cost per run divides by the 300 Test A + "
        "Test B "
        "runs that have an `ok` A3 row at seed 0 rather than 304: four runs were answered from "
        "cache without a new priced row. The effect on the mean is below a tenth of a cent and the "
        "same convention is used everywhere in this file.",
    ]
    write_section("(f) What the filter did to the models: full log against filtered", lines)


# --------------------------------------------------------------------------- entry point


ANALYSES = {
    "a": analysis_a,
    "b": analysis_b,
    "c": analysis_c,
    "d": analysis_d,
    "f": analysis_f,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="all", help="a, b, c, d or all")
    args = parser.parse_args(argv)
    chosen = list(ANALYSES) if args.only == "all" else [args.only]
    for key in chosen:
        if key not in ANALYSES:
            raise SystemExit(f"unknown analysis {key!r}; have {sorted(ANALYSES)}")
        ANALYSES[key]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
