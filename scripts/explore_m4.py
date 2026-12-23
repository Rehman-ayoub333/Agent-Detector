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


# --------------------------------------------------------------------------- entry point


ANALYSES = {"a": analysis_a, "c": analysis_c}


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
