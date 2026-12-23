"""Independently recompute M4's headline numbers and check them against the published report.

**Why this exists.** `reports/m4_results.md` is produced by `agentdoctor.eval.m4`, which leans on
`agentdoctor.eval.analysis` for every statistic. If either of those has a bug, the report and any
test that imports them share it. This script is a second opinion: it **imports neither module** and
re-derives the headline from the database, the frozen coefficients and its own arithmetic, then
compares. A disagreement larger than 0.1 point is reported as a failure and exits non-zero.

**What is genuinely independent, stated honestly.** The routing decision, the correctness rule, the
accuracy, the escalation rate and the whole cost model are reimplemented here from plain SQL and
NumPy — no code is shared with the analysis path. What is **not** re-implemented is the frozen step
scorer itself: there is one frozen LightGBM booster and one frozen feature builder, and recomputing
its signals means running them (`agentdoctor.router.*`). Re-implementing LightGBM inference would be
re-checking the model, not the analysis, so the signal *inputs* are shared and everything done with
them afterwards is not. The signal table is also rebuilt from a different direction here: this
script reads `predictions` and `labels` with its own queries rather than through
`router.run_router.cheap_answers`.

**Cost: $0.** No network call of any kind. Everything is read from `data/agentdoctor.db`, the frozen
config and the local model files.

Usage: `uv run python scripts/verify_m4.py` (add `--verbose` for the full comparison table).
"""

from __future__ import annotations

import argparse
import json
import re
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
REPORT = REPO / "reports" / "m4_results.md"

TOLERANCE_POINTS = 0.1
CHEAP_ARM = "A3"
STRONG_ARM = "A4"
HEADLINE_SEED = 0
SETS = ("testA", "testB")


# --------------------------------------------------------------------------- the frozen policy


@dataclass(frozen=True)
class Policy:
    tau: float
    signals: tuple[str, ...]
    coefficients: dict[str, float]
    intercept: float


def read_policy() -> Policy:
    """τ and `cascade` from the freeze; the coefficients from the artefact it hashes."""
    block = (yaml.safe_load(FROZEN.read_text(encoding="utf-8")) or {}).get("policy") or {}
    thresholds = block.get("thresholds") or {}
    artefact = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    stored = artefact.get("policy") or {}

    tau = float(thresholds["tau"])
    if abs(tau - float(artefact["tau"])) > 1e-12:
        raise SystemExit(f"frozen.yaml tau={tau} disagrees with the artefact {artefact['tau']}")
    if not bool(thresholds["cascade"]):
        raise SystemExit("the frozen policy is not the cascade; this script checks the cascade")

    return Policy(
        tau=tau,
        signals=tuple(stored["signals"]),
        coefficients=dict(stored["coefficients"]),
        intercept=float(stored["intercept"]),
    )


# --------------------------------------------------------------------------- the data


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def answers(conn, set_name: str, system: str, seed: int | None) -> dict[str, dict]:
    """One arm's answers on one set, joined to the labels. Own query, own correctness rule."""
    clause = "" if seed is None else " AND COALESCE(p.seed, 0) = ?"
    params: tuple = (system, f"{set_name}:%") + (() if seed is None else (seed,))
    rows = conn.execute(
        "SELECT p.run_id, p.step, p.confidence, p.abstain, l.step AS true_step, "
        "l.step_valid, r.n_steps FROM predictions p "
        "JOIN labels l ON l.run_id = p.run_id "
        "JOIN runs r ON r.run_id = p.run_id "
        f"WHERE p.system = ? AND p.config_hash LIKE ?{clause}",
        params,
    ).fetchall()

    out: dict[str, dict] = {}
    for row in rows:
        step = None if row["step"] is None else int(row["step"])
        n_steps = int(row["n_steps"])
        abstain = bool(row["abstain"])
        # The rule, re-stated rather than imported: an abstention is wrong (DEC-034), an answer
        # outside 1..n is wrong (04 §4.1), an unscoreable label is wrong for everybody (DEC-053).
        invalid = step is not None and not (1 <= step <= n_steps)
        correct = (
            not abstain
            and step is not None
            and not invalid
            and int(row["step_valid"]) == 1
            and row["true_step"] is not None
            and step == int(row["true_step"])
        )
        out[str(row["run_id"])] = {
            "step": step,
            "confidence": float(row["confidence"] or 0.0),
            "abstain": abstain,
            "correct": bool(correct),
            "n_steps": n_steps,
        }
    return out


def cost_per_run(conn, run_ids: tuple[str, ...], arm: str, seed: int) -> float:
    """Mean list price per run for one arm at one seed (DEC-014 list price, DEC-078 by arm)."""
    marks = ",".join("?" * len(run_ids))
    row = conn.execute(
        "SELECT SUM(list_price_usd) AS total, COUNT(DISTINCT run_id) AS n FROM llm_calls "
        f"WHERE status = 'ok' AND purpose = 'test_arms' AND arm = ? AND run_id IN ({marks}) "
        "AND COALESCE(seed, 0) = ?",
        (arm, *run_ids, seed),
    ).fetchone()
    if not row or not row["n"]:
        # The strong arm runs once (DEC-033 gives three seeds to the cheap arm only).
        row = conn.execute(
            "SELECT SUM(list_price_usd) AS total, COUNT(DISTINCT run_id) AS n FROM llm_calls "
            f"WHERE status = 'ok' AND purpose = 'test_arms' AND arm = ? AND run_id IN ({marks})",
            (arm, *run_ids),
        ).fetchone()
    if not row or not row["n"]:
        raise SystemExit(f"no test_arms ledger rows for {arm}")
    return float(row["total"]) / int(row["n"])


def signal_rows(set_name: str, run_ids: tuple[str, ...], cheap: dict[str, dict]) -> dict[str, dict]:
    """The frozen scorer's signals, joined to the cheap answer, rebuilt for these runs.

    Shared with the analysis only in that it runs the same frozen scorer; the join and the two
    derived columns are recomputed here from the scorer's top-1 step and this script's own reading
    of the cheap answers.
    """
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.router.run_router import compute_scorer_signals

    with db.open_db() as conn:
        runs = {r.run_id: r for r in load_runs_for_set(conn, set_name)}
    scorer = compute_scorer_signals([runs[r] for r in run_ids if r in runs])

    out: dict[str, dict] = {}
    for run_id in run_ids:
        signals = scorer.get(run_id)
        answer = cheap.get(run_id)
        if signals is None or answer is None:
            continue
        has_step = answer["step"] is not None and not answer["abstain"]
        distance = (
            abs(int(answer["step"]) - signals.top1_step) if has_step else signals.n_steps
        )
        out[run_id] = {
            "scorer_top1_prob": float(signals.top1_prob),
            "scorer_margin": float(signals.margin),
            "scorer_entropy": float(signals.entropy),
            "n_steps": float(signals.n_steps),
            "n_agents": float(signals.n_agents),
            "cheap_matches_scorer_top1": float(
                has_step and int(answer["step"]) == signals.top1_step
            ),
            "cheap_step_distance": float(distance),
            "cheap_confidence": float(answer["confidence"]),
            "cheap_abstained": float(answer["abstain"]),
        }
    return out


# --------------------------------------------------------------------------- the recomputation


def recompute(set_name: str, policy: Policy, *, seed: int = HEADLINE_SEED) -> dict[str, float]:
    with connect() as conn:
        cheap = answers(conn, set_name, CHEAP_ARM, seed)
        strong = answers(conn, set_name, STRONG_ARM, None)
        shared = tuple(sorted(set(cheap) & set(strong)))
        if not shared:
            raise SystemExit(f"{set_name}: no run has both arms stored")
        cheap_usd = cost_per_run(conn, shared, CHEAP_ARM, seed)
        strong_usd = cost_per_run(conn, shared, STRONG_ARM, seed)

    rows = signal_rows(set_name, shared, cheap)
    missing = [r for r in shared if r not in rows]
    if missing:
        raise SystemExit(f"{set_name}: {len(missing)} run(s) have no signal row")

    # p̂ = σ(b + Σ wᵢxᵢ), own dot product, columns taken in the frozen signal order.
    matrix = np.array([[rows[r][name] for name in policy.signals] for r in shared], dtype=float)
    weights = np.array([policy.coefficients[name] for name in policy.signals], dtype=float)
    p_hat = 1.0 / (1.0 + np.exp(-(matrix @ weights + policy.intercept)))
    escalate = p_hat < policy.tau

    cheap_correct = np.array([cheap[r]["correct"] for r in shared], dtype=float)
    strong_correct = np.array([strong[r]["correct"] for r in shared], dtype=float)
    routed_correct = np.where(escalate, strong_correct, cheap_correct)
    # A cascade pays the cheap call and then, when it escalates, the strong one (04 §3.6).
    routed_cost = cheap_usd + np.where(escalate, strong_usd, 0.0)

    return {
        "n": float(len(shared)),
        "cheap_accuracy": 100.0 * float(cheap_correct.mean()),
        "strong_accuracy": 100.0 * float(strong_correct.mean()),
        "cascade_accuracy": 100.0 * float(routed_correct.mean()),
        "escalation_rate": 100.0 * float(escalate.mean()),
        "cost_ratio": 100.0 * float(routed_cost.mean()) / strong_usd,
        "cheap_usd": cheap_usd,
        "strong_usd": strong_usd,
        "cascade_usd": float(routed_cost.mean()),
    }


# --------------------------------------------------------------------------- the published report


def published(set_name: str) -> dict[str, float]:
    """Scrape the headline figures for one set out of `reports/m4_results.md`."""
    text = REPORT.read_text(encoding="utf-8")
    start = text.index(f"## {set_name} (seed")
    end = text.find("\n## ", start + 1)
    section = text[start : end if end != -1 else len(text)]

    def row(label: str) -> tuple[float, float, float]:
        pattern = (
            rf"^\|\s*{re.escape(label)}\s*\|\s*([\d.]+)\s*\[[^\]]*\]\s*\|\s*\$([\d.]+)\s*\|"
            rf"\s*(\d+)%\s*\|$"
        )
        match = re.search(pattern, section, re.MULTILINE)
        if not match:
            raise SystemExit(f"{set_name}: no '{label}' row found in {REPORT.name}")
        return float(match.group(1)), float(match.group(2)), float(match.group(3))

    cheap_acc, cheap_usd, _ = row("B2a always-cheap (A3)")
    strong_acc, strong_usd, _ = row("B2b always-strong (A4)")
    cascade_acc, cascade_usd, escalation = row("AD-cascade (frozen, tau=0.80)")

    ratio = re.search(
        r"^\|\s*AD-cascade \(frozen, tau=0\.80\)\s*\|\s*([\d.]+)%\s*\|", section, re.M
    )
    if not ratio:
        raise SystemExit(f"{set_name}: no cost-ratio row found in {REPORT.name}")

    return {
        "cheap_accuracy": cheap_acc,
        "strong_accuracy": strong_acc,
        "cascade_accuracy": cascade_acc,
        "escalation_rate": escalation,
        "cost_ratio": float(ratio.group(1)),
        "cheap_usd": cheap_usd,
        "strong_usd": strong_usd,
        "cascade_usd": cascade_usd,
    }


#: (key, label, tolerance). The tolerance is set by the PUBLISHED figure's own precision, not by
#: how close we would like to be. Accuracies and cost ratios are printed to one decimal place, so
#: 0.1 point is the asked-for bar. The escalation rate is printed with `:.0%` — Test A's true
#: 89.67% renders as "90%" — so comparing it at 0.1 point would fail on the report's formatting
#: rather than on its arithmetic. It is therefore checked at half a point, which is exactly the
#: rounding width of a 0-decimal percentage, and the recomputed value is printed in full so a
#: reader can see the real number next to the rounded one.
CHECKS = (
    ("cheap_accuracy", "always-cheap accuracy (points)", TOLERANCE_POINTS),
    ("strong_accuracy", "always-strong accuracy (points)", TOLERANCE_POINTS),
    ("cascade_accuracy", "AD-cascade accuracy (points)", TOLERANCE_POINTS),
    ("escalation_rate", "escalation rate (points, 0 dp)", 0.5),
    ("cost_ratio", "cost as % of always-strong (points)", TOLERANCE_POINTS),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="print every compared figure")
    args = parser.parse_args(argv)

    policy = read_policy()
    print("=== independent recompute of reports/m4_results.md ===")
    print(f"frozen tau = {policy.tau}, cascade, {len(policy.signals)} signals, $0 spent\n")

    failures: list[str] = []
    for set_name in SETS:
        mine = recompute(set_name, policy)
        theirs = published(set_name)
        print(f"-- {set_name} (n = {mine['n']:.0f}, seed {HEADLINE_SEED})")
        print(f"   {'figure':<34} {'recomputed':>12} {'published':>12} {'diff':>8}")
        for key, label, tolerance in CHECKS:
            delta = mine[key] - theirs[key]
            ok = abs(delta) <= tolerance
            if not ok:
                failures.append(
                    f"{set_name}/{key}: {mine[key]:.4f} vs {theirs[key]:.4f} "
                    f"(tolerance {tolerance})"
                )
            if args.verbose or not ok:
                flag = "" if ok else "   <-- MISMATCH"
                print(
                    f"   {label:<34} {mine[key]:>12.2f} {theirs[key]:>12.2f} "
                    f"{delta:>+8.3f}{flag}"
                )
        if not args.verbose:
            print(f"   all {len(CHECKS)} figures agree to their published precision")
        print(
            f"   $/run cheap {mine['cheap_usd']:.6f} · strong {mine['strong_usd']:.6f} "
            f"· cascade {mine['cascade_usd']:.6f}"
        )
        print()

    if failures:
        print(f"FAILED: {len(failures)} figure(s) disagree by more than {TOLERANCE_POINTS} point:")
        for line in failures:
            print(f"  - {line}")
        return 1

    print("OK: every headline figure on both test sets agrees with the published report to its")
    print("own printed precision, recomputed without importing eval/m4.py or eval/analysis.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
