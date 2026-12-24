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
* **(g) Rate-matched random escalation, and AUROC.** Sections (b) and (d) compare policies that
  escalate different shares of the set, and on Test A the strong arm is 12.5 points better than the
  cheap one, so escalation rate alone moves accuracy. (g) holds the rate fixed — 04 §3.6's random
  control, at **every** τ rather than at one — and asks separately whether `p̂` ranks runs at all.
  **It corrects (b).**

Usage: `uv run python scripts/explore_m4.py --only a` (or b / c / d / f / g / all).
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
        "> ⚠️ **CORRECTED BY SECTION (g).** An earlier version of this section read the "
        "9.8-point gap between the no-scorer variant and the frozen policy on Test A as evidence "
        "that **the scorer signals carry information out of domain**. That inference was "
        "**confounded by the escalation rate** - the no-scorer variant escalates 20.1% of Test A "
        "runs and the frozen policy 89.7% - and section (g) measures it: against random "
        "escalation **at the same rate**, both policies are at or below chance on Test A, and "
        "+8.7 of those 9.8 points are bought by the rate alone. **The claim is withdrawn.** The "
        "tables below are unchanged; only the reading of them is.",
        "",
        "**What it shows, including the part that cuts against our own framing.**",
        "",
        "* **Dropping the scorer does not rescue Test A - it makes accuracy worse.** The no-scorer "
        "variant scores **23.9%** there against the frozen policy's 33.7%, and the "
        "confidence-only variant collapses to always-cheap (its rule selected tau = 0.00 on the "
        "calibration set, so it escalates nothing). The hypothesis that motivated this analysis - "
        "'the scorer is the problem, remove it' - is **not supported as a repair**.",
        "* **But the gap is NOT evidence that the scorer signals work on Test A, and the two "
        "policies escalate at rates too different to compare.** On Test A the strong arm is 12.5 "
        "points more accurate than the cheap one, so a policy escalating 89.7% of runs beats one "
        "escalating 20.1% whether or not a single escalation decision is informative. Section (g) "
        "holds the rate fixed and finds **both** policies at or below random escalation at their "
        "own rates, at the frozen tau and at every other tau on the grid; held to the same number "
        "of escalations the two policies' Test A accuracy is **identical** (+0.0 points "
        "[-2.2, +2.2]). The pre-registered report's statement in section 5.4 - at a 90% rate the "
        "policy does not beat a random control - needed **no** qualification, and this section no "
        "longer offers one.",
        "* **The honest comparison is at equal cost, and there the picture is less flattering to "
        "the frozen policy.** On Test A the no-scorer variant reaches 23.9% for 33.5% of "
        "always-strong cost while the frozen policy reaches 33.7% for 103.1%. Against section "
        "(c)'s cost oracle - 33.7% for 23.8% - both are far from the frontier, and against "
        "section (g)'s matched random control at 89.7% (34.6%) the frozen policy is behind.",
        "* **On Test B the frozen policy wins outright and the win survives rate matching**, "
        "which is the real evidence that the scorer signals are what make the in-domain result "
        "work: 90.0% against the no-scorer variant's 79.2% at a similar rate (25% vs 23%), 88.3% "
        "against 79.2% when both are held to exactly 28 escalations (+9.2 points [+4.2, +14.2], "
        "section (g)), and +13.3 points over a matched random control.",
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


# ------------------------------------------------- (g) rate-matched random control, and AUROC

#: 04 §3.6's random-escalation control is averaged over this many draws. Same as
#: `eval.analysis.RANDOM_ROUTER_DRAWS`, so the figures here are comparable with the headline's.
RANDOM_DRAWS = 1_000

#: Where the every-tenth-τ table samples the 101-point grid. The *full* grid is always swept; this
#: only decides what gets printed, and the frozen τ is printed whatever it is.
GRID_SAMPLE = tuple(np.round(np.arange(0.0, 1.01, 0.10), 2))


def policy_probability(view: SetView, signals: tuple[str, ...], coefficients: dict[str, float],
                       intercept: float) -> np.ndarray:
    """p̂ for one linear policy on one set. No fitting happens here."""
    matrix = np.array([[view.signals[r][s] for s in signals] for r in view.run_ids], dtype=float)
    weights = np.array([coefficients[s] for s in signals], dtype=float)
    return 1.0 / (1.0 + np.exp(-(matrix @ weights + intercept)))


def random_draws_at_rate(
    cheap_correct: np.ndarray,
    strong_correct: np.ndarray,
    rate: float,
    *,
    draws: int = RANDOM_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Accuracy of escalating a uniformly random `rate` share of runs, once per draw.

    The same construction as `eval.analysis.random_router`: `k = round(rate · n)` runs chosen
    without replacement from a fresh `default_rng(seed)` per rate, so a rate's control does not
    depend on where it sits in the τ grid. Accuracy is computed from the identity
    `acc = cheap_mean + (1/n) · Σ_{escalated} (strong_i − cheap_i)`, which is exact.
    """
    n = int(cheap_correct.size)
    k = int(round(rate * n))
    gain = np.asarray(strong_correct, dtype=float) - np.asarray(cheap_correct, dtype=float)
    base = float(np.mean(cheap_correct))
    if k == 0:
        return np.full(draws, base)
    if k >= n:
        return np.full(draws, base + float(gain.sum()) / n)
    rng = np.random.default_rng(seed)
    out = np.empty(draws, dtype=float)
    for draw in range(draws):
        out[draw] = base + float(gain[rng.choice(n, size=k, replace=False)].sum()) / n
    return out


@dataclass(frozen=True)
class RateMatched:
    """One (policy, τ) point beside random escalation at that point's own realised rate."""

    tau: float
    rate: float
    accuracy: float
    accuracy_low: float
    accuracy_high: float
    random_point: float
    random_low: float
    random_high: float
    delta: float
    delta_low: float
    delta_high: float
    p_value: float

    @property
    def beats_random(self) -> bool:
        """04 §3.6's test, as `eval.analysis.beats_random` applies it: point above the control's
        upper 95% bound. Overlap is reported as no evidence, not as a tie."""
        return self.accuracy > self.random_high


def rate_matched_point(
    view: SetView, escalate: np.ndarray, *, tau: float, seed: int = BOOTSTRAP_SEED
) -> RateMatched:
    """Compare one escalation set with random escalation of the same size on the same runs.

    Two kinds of uncertainty are reported, because they answer different questions. The policy's
    own interval is a **bootstrap over runs** (the headline convention), i.e. "how precisely do we
    know this accuracy". The control's interval and the difference's are over the **1,000 draws of
    chance with the run sample held fixed**, i.e. "could this escalation set have been picked at
    random" — which is the question a matched control exists to ask, and makes `p_value` an exact
    one-sided randomisation p-value.
    """
    routed = np.where(escalate, view.strong_correct, view.cheap_correct)
    accuracy, low, high = boot_ci(routed, seed=seed)
    rate = float(escalate.mean())
    draws = random_draws_at_rate(view.cheap_correct, view.strong_correct, rate, seed=seed)
    delta = accuracy - draws
    return RateMatched(
        tau=tau,
        rate=rate,
        accuracy=accuracy,
        accuracy_low=low,
        accuracy_high=high,
        random_point=float(draws.mean()),
        random_low=float(np.quantile(draws, 0.025)),
        random_high=float(np.quantile(draws, 0.975)),
        delta=float(delta.mean()),
        delta_low=float(np.quantile(delta, 0.025)),
        delta_high=float(np.quantile(delta, 0.975)),
        p_value=float(np.mean(draws >= accuracy)),
    )


def sweep_rate_matched(view: SetView, probability: np.ndarray) -> list[RateMatched]:
    """Every τ on the pre-registered 101-point grid, each against its own matched control."""
    return [
        rate_matched_point(view, probability < tau, tau=float(tau))
        for tau in np.round(np.arange(0.0, 1.01, 0.01), 2)
    ]


def _auc_rows(scores: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """AUROC of each row of `scores` against each row of `targets`, ties averaged.

    The Mann-Whitney form, vectorised so a 10,000-resample bootstrap is affordable. Rows whose
    target is all-0 or all-1 are returned as NaN and dropped by the caller.
    """
    from scipy.stats import rankdata

    ranks = rankdata(scores, axis=1)
    n_pos = targets.sum(axis=1).astype(float)
    n_neg = float(targets.shape[1]) - n_pos
    rank_sum = (ranks * targets).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)


def auroc_ci(
    score: np.ndarray,
    target: np.ndarray,
    *,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, float, int, int]:
    """AUROC with a percentile bootstrap over runs. Returns (point, low, high, n_pos, n_neg).

    The point estimate is cross-checked against `sklearn.metrics.roc_auc_score`, so the fast
    vectorised bootstrap is only trusted where it agrees with the reference implementation.
    """
    from sklearn.metrics import roc_auc_score

    score = np.asarray(score, dtype=float)
    target = np.asarray(target, dtype=int)
    n_pos, n_neg = int(target.sum()), int(target.size - target.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan"), float("nan"), n_pos, n_neg
    point = float(roc_auc_score(target, score))
    reference = float(_auc_rows(score[None, :], target[None, :])[0])
    assert abs(point - reference) < 1e-9, f"AUC implementations disagree: {point} vs {reference}"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, target.size, size=(resamples, target.size))
    aucs = _auc_rows(score[idx], target[idx])
    aucs = aucs[~np.isnan(aucs)]
    return point, float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975)), n_pos, n_neg


def _no_scorer_policy(calib: SetView) -> tuple[dict[str, float], float, float]:
    """Refit section (b)'s no-scorer variant exactly as (b) fits it, so (g) grades the same model.

    Calibration set only, frozen estimator and settings, τ by DEC-082's rule on cross-fitted p̂.
    No test label is read here.
    """
    matrix = matrix_for(calib, NO_SCORER_SIGNALS)
    target = calib.cheap_correct.astype(int)
    oof = cross_fitted_probability(matrix, target)
    tau, _ = sweep_best_tau(
        oof, calib.cheap_correct, calib.strong_correct, calib.cheap_usd, calib.strong_usd
    )
    model = fit_logistic(matrix, target)
    coefficients = dict(zip(NO_SCORER_SIGNALS, model.coef_[0], strict=True))
    return coefficients, float(model.intercept_[0]), tau


def _matched_row(name: str, point: RateMatched) -> str:
    verdict = "**yes**" if point.beats_random else "no"
    return (
        f"| {name} | {point.tau:.2f} | {pct(point.rate)} | "
        f"{pct(point.accuracy)} [{pct(point.accuracy_low)}, {pct(point.accuracy_high)}] | "
        f"{pct(point.random_point)} [{pct(point.random_low)}, {pct(point.random_high)}] | "
        f"{100 * point.delta:+.1f} [{100 * point.delta_low:+.1f}, {100 * point.delta_high:+.1f}] | "
        f"{point.p_value:.3f} | {verdict} |"
    )


MATCHED_HEADER = [
    "| policy | tau | escalation rate | routed accuracy [95% CI over runs] | "
    "random at the same rate [95% CI over draws] | difference [95% CI over draws] | p | "
    "beats random? |",
    "|---|---:|---:|---|---|---|---:|---|",
]


def analysis_g() -> None:
    """Does the escalation *choice* beat chance at the same escalation rate, and does p̂ rank?"""
    policy = frozen_policy()
    calib = load_view(CALIBRATION, seed=HEADLINE_SEED)
    ns_coefficients, ns_intercept, ns_tau = _no_scorer_policy(calib)

    lines = [
        "**Question, and why section (b) could not answer it.** Section (b) compared the no-scorer "
        "policy's **23.9%** on Test A with the frozen policy's **33.7%** and read the 9.8-point "
        "gap as evidence that the scorer signals carry information out of domain. That reading is "
        "**confounded by the escalation rate**: the no-scorer policy escalates **20.1%** of Test A "
        "runs and the frozen policy **89.7%**, and on Test A the strong arm is 12.5 points better "
        "than the cheap one, so escalating four and a half times as often buys accuracy whether or "
        "not a single escalation decision is informative. The right control is **random "
        "escalation at the same rate**, which 04 section 3.6 already specifies and which the "
        "pre-registered report applies at one point only. Here it is applied at **every** tau.",
        "",
        "**Method.** Stored predictions only, **no API call, $0.** For each policy, p̂ is computed "
        "on each test set from the already-fitted coefficients (the frozen policy's from "
        "`reports/escalation_thresholds.json`; the no-scorer variant refitted on the calibration "
        "set exactly as section (b) fits it, with its own selection rule and no test label). At "
        "each of the 101 pre-registered tau values the policy escalates `p̂ < tau`, and the "
        "control escalates the **same number of runs chosen uniformly at random**, averaged over "
        f"**{RANDOM_DRAWS} draws** (04 section 3.6's construction, matched at the rate for the "
        "reason given in that section). Two intervals are reported because they answer different "
        "questions: the policy's accuracy carries a **bootstrap over runs** (10,000 resamples, "
        "seed 42 - the headline convention), and the control and the difference carry an interval "
        "over the **draws of chance with the run sample held fixed**, which makes `p` an exact "
        "one-sided randomisation p-value for the null that this escalation set is no better than "
        "a random set of the same size. `beats random?` applies 04 section 3.6's own test as the "
        "pre-registered code applies it: the policy's point estimate above the control's upper 95% "
        "bound.",
        "",
    ]

    summary: dict[str, dict[str, object]] = {}
    for set_name in TEST_SETS:
        view = load_view(set_name)
        frozen_p = policy_probability(
            view, policy.signals, policy.coefficients, policy.intercept
        )
        ns_p = policy_probability(view, NO_SCORER_SIGNALS, ns_coefficients, ns_intercept)
        frozen_sweep = sweep_rate_matched(view, frozen_p)
        ns_sweep = sweep_rate_matched(view, ns_p)
        summary[set_name] = {
            "view": view,
            "frozen_p": frozen_p,
            "ns_p": ns_p,
            "frozen_sweep": frozen_sweep,
            "ns_sweep": ns_sweep,
        }

        frozen_at_tau = next(p for p in frozen_sweep if abs(p.tau - policy.tau) < 1e-9)
        ns_at_tau = next(p for p in ns_sweep if abs(p.tau - ns_tau) < 1e-9)
        wins = [p for p in frozen_sweep if p.beats_random]
        ns_wins = [p for p in ns_sweep if p.beats_random]

        lines += [
            f"### {set_name} (n = {len(view.run_ids)}, cheap arm "
            f"{pct(float(view.cheap_correct.mean()))}, strong arm "
            f"{pct(float(view.strong_correct.mean()))})",
            "",
            "**The two operating points that are actually claimed anywhere:**",
            "",
            *MATCHED_HEADER,
            _matched_row("AD-cascade (frozen, pre-registered)", frozen_at_tau),
            _matched_row("no-scorer (section (b)'s variant)", ns_at_tau),
            "",
            f"**The whole grid.** Of the 101 pre-registered tau values, the frozen policy's point "
            f"estimate clears its own matched control's upper 95% bound at "
            f"**{len(wins)}** of them"
            + (
                f" (tau = {', '.join(f'{p.tau:.2f}' for p in wins[:8])}"
                + ("…" if len(wins) > 8 else "")
                + ")"
                if wins
                else ""
            )
            + f", and the no-scorer policy at **{len(ns_wins)}**.",
            "",
            "Every tenth tau, frozen policy against its matched control:",
            "",
            *MATCHED_HEADER,
        ]
        for tau in GRID_SAMPLE:
            point = next(p for p in frozen_sweep if abs(p.tau - tau) < 1e-9)
            lines.append(_matched_row("AD-cascade (frozen)", point))
        lines += ["", "Every tenth tau, no-scorer policy against its matched control:", "",
                  *MATCHED_HEADER]
        for tau in GRID_SAMPLE:
            point = next(p for p in ns_sweep if abs(p.tau - tau) < 1e-9)
            lines.append(_matched_row("no-scorer", point))
        lines.append("")

    # --- the equal-rate head-to-head section (b) should have run
    lines += [
        "### The comparison section (b) should have made: the two policies at the SAME rate",
        "",
        "Section (b)'s 9.8 points compare two policies escalating different shares of the set. "
        "Here each policy escalates **exactly the same number of runs** - the `k` runs it ranks as "
        "least likely to be answered correctly by the cheap arm - so only the *choice* of runs "
        "differs. The rate shown is the no-scorer variant's own realised rate on that set, which "
        "is the rate its 23.9% was earned at; the frozen policy is held to it instead of to its "
        "own 89.7%.",
        "",
        "| set | escalation rate (k of n) | frozen policy's choice | no-scorer policy's choice | "
        "random at the same rate | frozen - no-scorer |",
        "|---|---|---|---|---|---|",
    ]
    for set_name in TEST_SETS:
        bundle = summary[set_name]
        view: SetView = bundle["view"]  # type: ignore[assignment]
        n = len(view.run_ids)
        ns_rate = next(
            p for p in bundle["ns_sweep"] if abs(p.tau - ns_tau) < 1e-9  # type: ignore[union-attr]
        ).rate
        k = int(round(ns_rate * n))

        def lowest_k(probability: np.ndarray, size: int = k) -> np.ndarray:
            mask = np.zeros(probability.size, dtype=bool)
            if size:
                mask[np.argsort(probability, kind="stable")[:size]] = True
            return mask

        frozen_mask = lowest_k(bundle["frozen_p"])  # type: ignore[arg-type]
        ns_mask = lowest_k(bundle["ns_p"])  # type: ignore[arg-type]
        frozen_routed = np.where(frozen_mask, view.strong_correct, view.cheap_correct)
        ns_routed = np.where(ns_mask, view.strong_correct, view.cheap_correct)
        f_point, f_low, f_high = boot_ci(frozen_routed)
        n_point, n_low, n_high = boot_ci(ns_routed)
        draws = random_draws_at_rate(view.cheap_correct, view.strong_correct, k / n)
        d_point, d_low, d_high = paired_diff_ci(frozen_routed, ns_routed)
        lines.append(
            f"| {set_name} | {pct(k / n)} ({k} of {n}) | "
            f"{pct(f_point)} [{pct(f_low)}, {pct(f_high)}] | "
            f"{pct(n_point)} [{pct(n_low)}, {pct(n_high)}] | "
            f"{pct(float(draws.mean()))} [{pct(float(np.quantile(draws, 0.025)))}, "
            f"{pct(float(np.quantile(draws, 0.975)))}] | "
            f"{100 * d_point:+.1f} [{100 * d_low:+.1f}, {100 * d_high:+.1f}] |"
        )

    # --- AUROC
    lines += [
        "",
        "### Does `p̂` rank runs at all? AUROC on both sets",
        "",
        "**Why two targets.** `p̂` is fitted to predict **`cheap answer is step-exact correct`**, "
        "so that is the target it should rank well, and 0.5 is chance. But the target that "
        "decides whether escalating is *worth anything* is **`strong right and cheap wrong`** - "
        "the runs where paying for the strong model changes the answer. Both are reported, with "
        "the AUROC of `p̂` itself in each case so the orientation is unambiguous:",
        "",
        "* For **`cheap correct`** the policy wants **high** `p̂` on positives, so **above 0.5 is "
        "informative** and below 0.5 means the ordering is inverted.",
        "* For **`strong right and cheap wrong`** the policy escalates on **low** `p̂`, so "
        "**below 0.5 is informative** and above 0.5 means it escalates the wrong runs. (Read as "
        "the escalation score `1 − p̂`, subtract from 1.)",
        "",
        "Intervals are a percentile bootstrap over runs, 10,000 resamples, seed 42. The point "
        "estimate is cross-checked against `sklearn.metrics.roc_auc_score`.",
        "",
        "| set | policy | target | positives | AUROC of `p̂` [95% CI] | informative direction | "
        "informative? |",
        "|---|---|---|---:|---|---|---|",
    ]
    targets = (
        ("cheap answer is correct", "above 0.5", lambda v: v.cheap_correct.astype(int)),
        (
            "strong right and cheap wrong",
            "below 0.5",
            lambda v: ((v.strong_correct > 0) & (v.cheap_correct == 0)).astype(int),
        ),
    )
    auroc_store: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    for set_name in TEST_SETS:
        bundle = summary[set_name]
        view = bundle["view"]  # type: ignore[assignment]
        for policy_name, probability in (
            ("AD-cascade (frozen)", bundle["frozen_p"]),
            ("no-scorer", bundle["ns_p"]),
        ):
            for target_name, direction, make in targets:
                target = make(view)
                point, low, high, n_pos, _ = auroc_ci(probability, target)  # type: ignore[arg-type]
                auroc_store[(set_name, policy_name, target_name)] = (point, low, high)
                if direction == "above 0.5":
                    verdict = "**yes**" if low > 0.5 else ("no" if high < 0.5 else "no evidence")
                else:
                    verdict = "**yes**" if high < 0.5 else ("no" if low > 0.5 else "no evidence")
                lines.append(
                    f"| {set_name} | {policy_name} | {target_name} | {n_pos} | "
                    f"{point:.3f} [{low:.3f}, {high:.3f}] | {direction} | {verdict} |"
                )

    # --- the findings, written from the numbers just computed
    a_frozen = next(
        p for p in summary["testA"]["frozen_sweep"] if abs(p.tau - policy.tau) < 1e-9  # type: ignore[union-attr]
    )
    b_frozen = next(
        p for p in summary["testB"]["frozen_sweep"] if abs(p.tau - policy.tau) < 1e-9  # type: ignore[union-attr]
    )
    a_ns = next(
        p for p in summary["testA"]["ns_sweep"] if abs(p.tau - ns_tau) < 1e-9  # type: ignore[union-attr]
    )
    a_wins = sum(1 for p in summary["testA"]["frozen_sweep"] if p.beats_random)  # type: ignore[union-attr]
    b_wins = sum(1 for p in summary["testB"]["frozen_sweep"] if p.beats_random)  # type: ignore[union-attr]
    a_auc = auroc_store[("testA", "AD-cascade (frozen)", "cheap answer is correct")]
    b_auc = auroc_store[("testB", "AD-cascade (frozen)", "cheap answer is correct")]
    a_auc_help = auroc_store[("testA", "AD-cascade (frozen)", "strong right and cheap wrong")]
    b_auc_help = auroc_store[("testB", "AD-cascade (frozen)", "strong right and cheap wrong")]

    lines += [
        "",
        "**What it shows, and it corrects section (b).**",
        "",
        f"* **On Test A the frozen policy does not beat random escalation at its own rate, at the "
        f"frozen tau or at any other tau on the grid.** At tau = 0.80 it scores "
        f"{pct(a_frozen.accuracy)} against a matched control's {pct(a_frozen.random_point)} "
        f"[{pct(a_frozen.random_low)}, {pct(a_frozen.random_high)}], a difference of "
        f"{100 * a_frozen.delta:+.1f} points "
        f"[{100 * a_frozen.delta_low:+.1f}, {100 * a_frozen.delta_high:+.1f}] with a one-sided "
        f"randomisation p of {a_frozen.p_value:.3f}. Across the whole 101-point grid it clears "
        f"its control at **{a_wins} of 101** tau values. On Test B it clears it at **{b_wins} of "
        f"101**, including the frozen point ({pct(b_frozen.accuracy)} against "
        f"{pct(b_frozen.random_point)} [{pct(b_frozen.random_low)}, "
        f"{pct(b_frozen.random_high)}], {100 * b_frozen.delta:+.1f} points, p = "
        f"{b_frozen.p_value:.3f}).",
        f"* **The no-scorer policy is at or below random at its own rate on Test A too.** It "
        f"scores {pct(a_ns.accuracy)} escalating {pct(a_ns.rate)} of runs, against a matched "
        f"control's {pct(a_ns.random_point)} [{pct(a_ns.random_low)}, {pct(a_ns.random_high)}] - "
        f"a difference of {100 * a_ns.delta:+.1f} points "
        f"[{100 * a_ns.delta_low:+.1f}, {100 * a_ns.delta_high:+.1f}], p = {a_ns.p_value:.3f}. So "
        "**both** policies are indistinguishable from chance out of domain once the rate is held "
        "fixed, which is the comparison section (b) failed to make.",
        f"* **Section (b)'s 9.8 points were the escalation rate, not the scorer.** Moving a "
        f"*random* escalation rule from {pct(a_ns.rate)} to {pct(a_frozen.rate)} on Test A raises "
        f"its accuracy from {pct(a_ns.random_point)} to {pct(a_frozen.random_point)} - "
        f"**{100 * (a_frozen.random_point - a_ns.random_point):+.1f} points bought by the rate "
        f"alone**, against the {100 * (a_frozen.accuracy - a_ns.accuracy):+.1f} points section (b) "
        "attributed to the scorer signals. Held to the same number of escalations the two "
        "policies' choices are not separable at all on Test A (the equal-rate table above: "
        "+0.0 points), and both sit below the random control at that rate.",
        f"* **AUROC explains WHY, and the two targets disagree in a way that matters.** `p̂` ranks "
        f"`cheap correct` at **{b_auc[0]:.3f}** [{b_auc[1]:.3f}, {b_auc[2]:.3f}] on Test B and "
        f"**{a_auc[0]:.3f}** [{a_auc[1]:.3f}, {a_auc[2]:.3f}] on Test A - weak out of domain, but "
        "with a lower bound above 0.5, so it is **not** literally uninformative about the cheap "
        "arm's correctness. The decisive number is the other target. Escalating only pays on runs "
        "where the **strong arm is right and the cheap arm wrong**, and there the informative "
        f"direction is *below* 0.5: Test B delivers **{b_auc_help[0]:.3f}** "
        f"[{b_auc_help[1]:.3f}, {b_auc_help[2]:.3f}], while Test A delivers "
        f"**{a_auc_help[0]:.3f}** [{a_auc_help[1]:.3f}, {a_auc_help[2]:.3f}] - above 0.5, with the "
        "whole interval above 0.5. **Out of domain `p̂` is inverted on the target that decides "
        "whether escalating is worth anything**: the runs it is most confident about are "
        "disproportionately the ones where the strong model would have rescued the answer, so the "
        "policy spends its escalations on the runs least likely to benefit. That is a mechanism "
        "for being *below* random rather than merely level with it.",
        "* **Why 'ranks cheap-correct above chance' and 'no better than random' are both true.** "
        "They are different questions. Most Test A runs the cheap arm gets wrong are runs the "
        "strong arm also gets wrong (107 of 184 are wrong under both arms, section (c)), so "
        "correctly identifying a cheap-arm failure buys nothing unless the strong arm would have "
        "fixed it. A signal can therefore rank `cheap correct` slightly better than chance and "
        "still route worse than chance, which is exactly what both halves of this section measure.",
        "* **What this does and does not establish.** It does not show the scorer features are "
        "worthless in general - on Test B the same `p̂` ranks `cheap correct` at 0.973, is sharply "
        "informative on the escalation-relevant target, and the frozen policy beats its matched "
        "control by 13.3 points. It shows that **out of domain the policy's ordering of runs does "
        "not convert into any routing advantage at any rate**, and therefore that the sentence "
        "section (b) wrote - 'the scorer signals do carry information on Test A' - is **not "
        "supported by the evidence that was offered for it, and is contradicted by the "
        "rate-matched comparison**. The pre-registered report's narrower statement (section 5.4: "
        "at a 90% rate the policy does not beat a random control) was right as written, and the "
        "qualification section (b) added to it is withdrawn.",
        "* **One arithmetic caveat on '0 of 101'.** Two of the 101 grid points - tau = 0.00 and "
        "tau = 1.00 - are identical to their own control by construction (escalate nothing, "
        "escalate everything), so the honest count is 0 of the 99 points where the comparison is "
        "even meaningful. It does not change the reading.",
        "* **This is still exploratory**, like everything in this file. It changes no "
        "pre-registered number: section 5.4's random control at the frozen rate was always part "
        "of the pre-registered analysis, and this extends it to the rest of the grid and to a "
        "variant that was never pre-registered at all.",
    ]
    # The title stays cp1252-printable: `write_section` prints it, and a Windows console cannot
    # encode the combining circumflex of "p-hat". The body may use it; the heading may not.
    write_section("(g) Rate-matched random escalation, and whether p-hat ranks runs at all", lines)


# ------------------------------------- (h) an early-warning rule on the escalation RATE

#: Random run orders for the simulation. Each order is one hypothetical deployment.
N_ORDERS = 10_000
ORDER_SEED = 20261224

#: The prefix lengths the rule may fire at (the task's own 10 / 20 / 30).
PREFIX_LENGTHS: tuple[int, ...] = (10, 20, 30)

#: One-sided confidence for the stop rule. Chosen before any test number was looked at; it is the
#: usual 95%, not tuned.
STOP_CONFIDENCE = 0.95


def cost_limits(cheap_usd: float, strong_usd: float) -> dict[str, float]:
    """The escalation rates at which a cascade stops being worth it, from list price alone.

    A cascade pays the cheap call on **every** run and adds the strong call on an escalated one, so
    at rate `r` it costs `cheap + r*strong`, while always-strong costs `strong` (it never makes the
    cheap call). Setting the two equal:

        break-even   r* = 1 - cheap/strong      -> above this the cascade costs MORE than
                                                  the model it exists to avoid
        half-cost    r  = 0.5 - cheap/strong    -> above this it breaks the project's own
                                                  "<= 50% of always-strong" bar (08 section 1)

    No label is involved; these are prices.
    """
    ratio = cheap_usd / strong_usd
    return {
        "ratio": ratio,
        "break_even": 1.0 - ratio,
        "half_cost": 0.5 - ratio,
    }


def binomial_lower_bound(successes: int, trials: int, confidence: float = STOP_CONFIDENCE) -> float:
    """Exact (Clopper-Pearson) one-sided lower bound on a rate. 0.0 when nothing escalated."""
    from scipy.stats import beta

    if trials == 0 or successes == 0:
        return 0.0
    return float(beta.ppf(1.0 - confidence, successes, trials - successes + 1))


def stop_decision(escalated: int, seen: int, limit: float) -> bool:
    """Fire only when the data can RULE OUT being under the cost limit.

    The rule is deliberately conservative: it compares the one-sided 95% lower bound of the
    realised rate against the limit, so a run of bad luck early on does not stop a healthy
    deployment. The cost of that choice is a late alarm, which the simulation measures.
    """
    return binomial_lower_bound(escalated, seen) > limit


def analysis_h() -> None:  # noqa: PLR0915
    """Could a rate-only rule have stopped the Test A run before most of the money was spent?"""
    policy = frozen_policy()
    calib = load_view(CALIBRATION, seed=HEADLINE_SEED)
    calib_limits = cost_limits(calib.cheap_usd, calib.strong_usd)
    calib_probability = policy_probability(
        calib, policy.signals, policy.coefficients, policy.intercept
    )
    calib_rate = float((calib_probability < policy.tau).mean())
    limit = calib_limits["half_cost"]

    lines = [
        "**Question.** Section (c) showed the frozen policy spent 4.3x what its own accuracy "
        "needed on Test A, and section (g) showed the escalation decisions were no better than "
        "chance there. Both were computed **after** all 184 runs had been paid for. Could a rule "
        "that watches only the **escalation rate** - no labels, no accuracy - have stopped that "
        "run early?",
        "",
        "**This is not a new idea and must not be read as one.** Watching a deployed system's "
        "operating statistics and alarming on a shift is **statistical process control**, and "
        "applying it to LLM systems is already published: Xie (arXiv:2606.07624) frames LLM "
        "monitoring exactly that way, with *\"sequential alarms and change-point detection to "
        "identify shifts in calibration, hallucination rates, refusal behaviour, or other "
        "task-relevant properties\"*. Routing specifically: the meta-analysis of 2,289 studies in "
        "arXiv:2611.34112 reports that **85% of routing papers already ablate, replace or "
        "randomise the router**, and practitioner guidance for production routers routinely "
        "advises monitoring per-tier routing rates and alerting when escalation rises above a "
        "baseline. arXiv:2611.20417 audits routing policies for cost commitments, but **before** "
        "deployment rather than during it. **What is specific here is only the limit**: the "
        "threshold the rate is compared against is derived from the two arms' list prices rather "
        "than chosen, so the alarm fires exactly when the cascade stops being cheaper than the "
        "model it exists to avoid.",
        "",
        "### (h.1) The two limits, from list price alone",
        "",
        "A cascade pays the cheap call on **every** run and adds the strong call on an escalated "
        "one, so at rate `r` it costs `cheap + r x strong`. Always-strong costs `strong` - it "
        "never makes the cheap call. Equating the two gives the **break-even rate**; equating the "
        "cascade to half of always-strong gives the **half-cost rate**, which is the project's own "
        "success bar. **No label is used anywhere in this derivation.**",
        "",
        "| set | cheap $/run | strong $/run | cheap/strong | break-even rate | half-cost rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    views: dict[str, SetView] = {}
    for name, view in [(CALIBRATION, calib)] + [(s, load_view(s)) for s in TEST_SETS]:
        views[name] = view
        limits = cost_limits(view.cheap_usd, view.strong_usd)
        label = "calibration" if name == CALIBRATION else name
        lines.append(
            f"| {label} | ${view.cheap_usd:.6f} | ${view.strong_usd:.6f} | "
            f"{limits['ratio']:.4f} | **{pct(limits['break_even'])}** | "
            f"**{pct(limits['half_cost'])}** |"
        )

    lines += [
        "",
        f"**The rule uses the calibration figures only**: limit = **{pct(limit)}** (half-cost), "
        f"break-even {pct(calib_limits['break_even'])}. Applying the frozen coefficients to the "
        f"calibration set in-sample gives an escalation rate of **{pct(calib_rate)}**, comfortably "
        "under the limit, which is what made the freeze look safe. ⚠️ **That is not the 30% the "
        "calibration report quotes, and the difference is not drift:** the freeze selected tau on "
        "**cross-fitted out-of-fold** probabilities (04 section 3.4), which is the honest figure "
        "for choosing an operating point, while the number here re-applies the final in-sample "
        f"model. Both are correct for their own purpose and {pct(calib_rate)} is the one a "
        "deployment would actually see, since a deployment applies the fitted model. Either way "
        "the limit is cleared on the calibration set.",
        "",
        "### (h.2) The rule",
        "",
        "> **After the first `n` runs of a deployment, stop if the exact one-sided "
        f"{STOP_CONFIDENCE:.0%} lower confidence bound on the realised escalation rate exceeds "
        f"the half-cost limit of {pct(limit)}.**",
        "",
        "Three properties, each deliberate. **It reads no label** - only whether each run "
        "escalated, which is known the moment the decision is made and costs nothing. **The limit "
        "comes from prices, not from tuning.** And it compares the *lower bound* rather than the "
        "point estimate, so a run of bad luck in the first few runs cannot stop a healthy "
        "deployment; the price of that caution is a later alarm, which (h.3) measures rather than "
        "assumes.",
        "",
        f"### (h.3) Simulation: {N_ORDERS:,} random run orders per set",
        "",
        "Each order is one hypothetical deployment: the runs of a test set in a random sequence, "
        "with the frozen policy's stored decision for each. At each of n = "
        + ", ".join(str(n) for n in PREFIX_LENGTHS)
        + " the rule is evaluated; the first n at which it fires is the stop point. **Stored "
        "decisions only - no model was re-run and no API call was made.**",
        "",
        "| set | realised rate | n | stops | median spend at the stop | money saved if it stops | "
        "verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    rng = np.random.default_rng(ORDER_SEED)
    summary: dict[str, dict] = {}
    for set_name in TEST_SETS:
        view = views[set_name]
        probability = policy_probability(
            view, policy.signals, policy.coefficients, policy.intercept
        )
        escalate = (probability < policy.tau).astype(int)
        n_runs = escalate.size
        realised = float(escalate.mean())
        cascade_per_run = view.cheap_usd + realised * view.strong_usd
        full_cost = n_runs * cascade_per_run

        orders = np.array([rng.permutation(n_runs) for _ in range(N_ORDERS)])
        fired_at = np.full(N_ORDERS, -1, dtype=int)
        for n in PREFIX_LENGTHS:
            if n > n_runs:
                continue
            counts = escalate[orders[:, :n]].sum(axis=1)
            # The bound depends only on the count, so solve it once per possible count.
            fires = {k: stop_decision(int(k), n, limit) for k in range(n + 1)}
            hit = np.array([fires[int(k)] for k in counts])
            fired_at = np.where((fired_at < 0) & hit, n, fired_at)

        stopped = fired_at > 0
        summary[set_name] = {
            "realised": realised,
            "fired_at": fired_at,
            "stopped": stopped,
            "n_runs": n_runs,
            "full_cost": full_cost,
            "cascade_per_run": cascade_per_run,
            "escalate": escalate,
            "probability": probability,
        }

        for n in PREFIX_LENGTHS:
            if n > n_runs:
                continue
            share = float(np.mean(fired_at == n))
            spend_at_stop = n * cascade_per_run
            saved = full_cost - spend_at_stop - (n_runs - n) * view.cheap_usd
            over = realised > limit
            #: A 0% share at a later n usually means the rule had ALREADY fired, not that it
            #: missed. Saying "miss" there would be a reporting bug, not a result.
            earlier = float(np.mean((fired_at > 0) & (fired_at < n)))
            if over:
                verdict = (
                    "**correct stop**"
                    if share > 0
                    else (f"already stopped in {pct(earlier)}" if earlier > 0 else "miss")
                )
            else:
                verdict = "**FALSE ALARM**" if share > 0 else "correctly silent"
            lines.append(
                f"| {set_name} | {pct(realised)} | {n} | {pct(share)} | "
                f"${spend_at_stop:.4f} | ${saved:.4f} | {verdict} |"
            )

    a, b = summary["testA"], summary["testB"]
    lines += [
        "",
        f"**Totals.** On **Test A** the rule stops **{pct(float(a['stopped'].mean()))}** of "
        f"{N_ORDERS:,} orders, and where it stops it stops at n = "
        f"{int(np.median(a['fired_at'][a['stopped']])) if a['stopped'].any() else 0} in the median "
        f"order. On **Test B** - where the realised rate is {pct(b['realised'])}, well under the "
        f"{pct(limit)} limit - it stops **{pct(float(b['stopped'].mean()))}** of orders, which is "
        "the **false-alarm rate**.",
        "",
        "### (h.4) What stopping would have cost in accuracy",
        "",
        "Stopping is only useful if the fallback is acceptable, so both fallbacks are priced and "
        "scored. **These are the stored arms' own numbers** - the fallback is a choice between "
        "answers already in the database, not a new run.",
        "",
        "| set | frozen cascade | fall back to always-cheap | fall back to always-strong | "
        "cascade $/run | always-cheap $/run | always-strong $/run |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for set_name in TEST_SETS:
        view, info = views[set_name], summary[set_name]
        routed = np.where(info["escalate"].astype(bool), view.strong_correct, view.cheap_correct)
        lines.append(
            f"| {set_name} | {pct(float(routed.mean()))} | "
            f"{pct(float(view.cheap_correct.mean()))} | "
            f"{pct(float(view.strong_correct.mean()))} | "
            f"${info['cascade_per_run']:.6f} | ${view.cheap_usd:.6f} | ${view.strong_usd:.6f} |"
        )

    a_view = views["testA"]
    a_routed = float(
        np.where(a["escalate"].astype(bool), a_view.strong_correct, a_view.cheap_correct).mean()
    )
    lines += [
        "",
        "**Read this with (c) beside it.** On Test A falling back to **always-strong** costs "
        f"{pct(float(a_view.strong_correct.mean()))} against the cascade's {pct(a_routed)}"
        " - **more accurate and cheaper**, because the cascade was paying for the cheap call and "
        "then escalating anyway. Falling back to **always-cheap** costs "
        f"{pct(float(views['testA'].cheap_correct.mean()))}, which is the real price of stopping. "
        "On Test B stopping would be a mistake either way, which is exactly why the false-alarm "
        "rate is the number that matters.",
        "",
        "### (h.5) The simple rule: escalate when the cheap answer disagrees with the scorer",
        "",
        "No fitted model at all - escalate iff the cheap arm's step differs from the scorer's top "
        "step (`cheap_matches_scorer_top1 == 0`). It is the trigger the closest prior work uses "
        "for its own cascade (arXiv:2612.08485 section 5.5.5, where the cheap judge's step is "
        "compared with the rules' step), so it is worth reporting here on the same data.",
        "",
        "| set | escalation rate | accuracy | random at the same rate | difference | $/run | "
        "% of always-strong |",
        "|---|---:|---|---|---|---:|---:|",
    ]
    agreement: dict[str, tuple[int, int]] = {}
    for set_name in TEST_SETS:
        view = views[set_name]
        disagree = np.array(
            [1.0 - view.signals[r]["cheap_matches_scorer_top1"] for r in view.run_ids]
        ).astype(bool)
        frozen_mask = summary[set_name]["escalate"].astype(bool)
        agreement[set_name] = (
            int((frozen_mask == disagree).sum()),
            int(disagree.size),
        )
        routed = np.where(disagree, view.strong_correct, view.cheap_correct)
        point, low, high = boot_ci(routed)
        rate = float(disagree.mean())
        draws = random_draws_at_rate(view.cheap_correct, view.strong_correct, rate)
        delta = point - draws
        cost = view.cheap_usd + rate * view.strong_usd
        lines.append(
            f"| {set_name} | {pct(rate)} | {pct(point)} [{pct(low)}, {pct(high)}] | "
            f"{pct(float(draws.mean()))} [{pct(float(np.quantile(draws, 0.025)))}, "
            f"{pct(float(np.quantile(draws, 0.975)))}] | "
            f"{100 * float(delta.mean()):+.1f} [{100 * float(np.quantile(delta, 0.025)):+.1f}, "
            f"{100 * float(np.quantile(delta, 0.975)):+.1f}] | ${cost:.6f} | "
            f"{100 * cost / view.strong_usd:.1f}% |"
        )

    b_same, b_total = agreement["testB"]
    a_same, a_total = agreement["testA"]
    lines += [
        "",
        "**What it shows, and it is more than we went looking for.** Reported with its matched "
        "random control, as section (g) requires of any escalation rule on this data. But compare "
        "the rows above with section (g)'s: **on Test B this one-signal rule makes exactly the "
        f"same decisions as the frozen nine-signal policy on {b_same} of {b_total} runs — all of "
        f"them — and on Test A on {a_same} of {a_total} ({100 * a_same / a_total:.1f}%).** Same "
        "escalation rate, same accuracy, same cost, same +13.3 against the matched control.",
        "",
        "⚠️ **That deflates one of our own stated differences from the closest prior work, and we "
        "say so here rather than leave it to a reader.** Section 1.2 of the paper distinguishes "
        "this study by using a **learned** policy where arXiv:2612.08485 uses a constant plus a "
        "cheap-strong *disagreement* trigger. That remains true of the **method** — nine signals, "
        "cross-fitting, a selection rule, a hash-frozen threshold. It is **not** true of the "
        "**decisions**: on these two test sets the learned policy reduces to the disagreement "
        "signal, which is the trigger that prior work already uses. **The in-domain +10.8-point "
        "win is therefore reproducible with no fitting at all.** Whether the extra eight signals "
        "would matter on a third distribution is exactly the question this study cannot answer, "
        "and claiming they do would repeat section (b)'s mistake.",
        "",
        "### (h.6) What this does and does not establish",
        "",
        "* **It is retrospective.** The rule is evaluated on a set whose outcome we already know. "
        "It was **not** pre-specified, it did not run during the real experiment, and it changes "
        "no number in `reports/m4_results.md`.",
        "* **It reads no label, and that is the whole point.** The limit comes from two prices and "
        "the signal is the escalation rate, so nothing here needed the test labels it is "
        "evaluated against. A deployment could have run it on day one.",
        "* **The false-alarm rate is the honest cost**, and it is reported above rather than "
        "buried: a rule that stops healthy deployments is worse than no rule.",
        "* **It is standard practice applied to one quantity**, not a method. Monitoring an "
        "operating rate against a control limit is statistical process control; see "
        "arXiv:2606.07624 for the LLM framing and arXiv:2611.34112 for how common router controls "
        "already are. **Do not describe this as new in general.**",
    ]
    write_section(
        "(h) An early-warning rule on the escalation rate (post-hoc, reads no label)", lines
    )


# --------------------------------------------------------------------------- entry point


ANALYSES = {
    "a": analysis_a,
    "b": analysis_b,
    "c": analysis_c,
    "d": analysis_d,
    "f": analysis_f,
    "g": analysis_g,
    "h": analysis_h,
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
