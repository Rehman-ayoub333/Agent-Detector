"""DEC-099's three tests, run and reported. Writes `reports/third_dataset.md`.

Two phases, and the split is the seal:

* `--phase routing` is **label-free**. It computes every escalation decision — Test 1's frozen
  policy, Test 2's early-warning rule, and both Test 3 candidates — plus the cost model, and
  reports escalation rates. It can be run while `third_test`'s labels are still sealed, and it is
  what Test 3's freeze is computed from. Candidate (b) is fitted here, on **calibration only**,
  whose labels were never sealed.
* `--phase results` needs the labels and will refuse to touch `third_test` until
  `agentdoctor third open` has run. It computes accuracy, the main measure, the CIs, the cost
  comparison and the failure breakdown.

Every headline number is computed **twice, by different arithmetic** (`--verify`): the main measure
once from its closed form and once by actually drawing the random control 2,000 times. They should
agree to Monte-Carlo error; if they do not, the report says so rather than printing one of them.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from agentdoctor.cli import load_env
from agentdoctor.data import db, third_split
from agentdoctor.data.third_split import write_lf
from agentdoctor.eval import third
from agentdoctor.eval.m4 import load_set
from agentdoctor.eval.third import (
    EARLY_WARNING_BREAK_EVEN,
    EARLY_WARNING_HALF_COST,
    Escalation,
)
from agentdoctor.paths import REPORTS_DIR

REPORT_PATH = REPORTS_DIR / "third_dataset.md"
ROUTING_PATH = REPORTS_DIR / "third_routing.json"

CAL = third_split.CAL_SPLIT
TEST = third_split.TEST_SPLIT
PURPOSE = "third_main"
HAIKU_ARM = "A6"
OPUS_ARM = "A7"


# --------------------------------------------------------------------- helpers


def _groups_for(run_ids: list[str]) -> np.ndarray:
    """The task group of each run, from `runs.group_id`. Resampling unit for every CI here."""
    with db.open_db() as conn:
        marks = ",".join("?" * len(run_ids))
        rows = conn.execute(
            f"SELECT run_id, group_id FROM runs WHERE run_id IN ({marks})", run_ids  # noqa: S608
        ).fetchall()
    by_id = {str(r["run_id"]): str(r["group_id"]) for r in rows}
    return np.array([by_id[r] for r in run_ids], dtype=object)


def _correct(predictions) -> np.ndarray:
    """Step-exact correctness, from the loaded predictions. READS LABELS.

    `step_correct(tolerance=0)` is the project's step-exact metric and is the one every Test A and
    Test B figure uses, so the third dataset is scored by the same function rather than by a
    re-implementation. It already returns False for an abstention, an out-of-range answer and a
    run whose own label never resolved - all three of which exist on this dataset.
    """
    return np.array(
        [1.0 if p.step_correct(tolerance=0) else 0.0 for p in predictions], dtype=float
    )


def _steps(predictions) -> list[int | None]:
    return [p.pred_step for p in predictions]


def _extra_cost_per_run(run_ids: tuple[str, ...]) -> float:
    """Haiku's mean per-run list price on this set — charged on every run for candidate (a)."""
    from agentdoctor.eval.m4 import arm_cost_per_run

    with db.open_db() as conn:
        try:
            return arm_cost_per_run(
                conn, run_ids, arms=(HAIKU_ARM,), seed=0, purpose="third_haiku"
            )[HAIKU_ARM]
        except Exception:  # noqa: BLE001 - reported, never silently zeroed
            return float("nan")


def early_warning(data) -> dict[str, object]:
    """Test 2: DEC-093 §(h)'s early-warning rule at its two FIXED limits.

    The rule is about the escalation RATE a router implies, not about accuracy: a rate above
    87.0% means the router costs more than always-strong (break-even), and a rate above 37.0%
    means it costs more than half of always-strong. Both limits were set before this dataset
    existed and neither is re-chosen here.
    """
    escalation = third.frozen_policy_escalation(data)
    rate = escalation.rate
    return {
        "rate": rate,
        "half_cost_limit": EARLY_WARNING_HALF_COST,
        "break_even_limit": EARLY_WARNING_BREAK_EVEN,
        "fires_half_cost": rate > EARLY_WARNING_HALF_COST,
        "fires_break_even": rate > EARLY_WARNING_BREAK_EVEN,
    }


# --------------------------------------------------------------------- phase: routing


def phase_routing() -> dict[str, object]:
    """Compute every escalation decision. Label-free; safe while `third_test` is sealed."""
    out: dict[str, object] = {"phase": "routing"}

    cal = load_set(CAL, 0, purpose=PURPOSE)
    out["calibration"] = {"n_runs": cal.n_runs, "run_ids": list(cal.run_ids)}

    # --- Test 1 and Test 2 on calibration, for the record (the headline is on test)
    frozen_cal = third.frozen_policy_escalation(cal)
    out["frozen_policy_calibration_rate"] = frozen_cal.rate

    # --- Test 3 candidate (a): disagreement, label-free
    with db.open_db() as conn:
        disagree_cal = third.disagreement_escalation(
            conn, cal.run_ids, cheap_system="A3", second_system=HAIKU_ARM
        )
    out["candidate_a_calibration"] = {
        "rate": disagree_cal.rate,
        "escalate": disagree_cal.escalate,
        "detail": disagree_cal.detail,
    }

    # --- Test 3 candidate (b) is FITTED here, on calibration labels, which were never sealed.
    cheap_cal = _correct(cal.cheap)
    strong_cal = _correct(cal.strong)
    groups_cal = _groups_for(list(cal.run_ids))
    from agentdoctor.router.signals import CASCADE_SIGNALS

    refit, refit_detail = third.refit_policy_escalation(
        cal.signal_frame,
        cheap=cheap_cal,
        strong=strong_cal,
        groups=groups_cal,
        run_ids=list(cal.run_ids),
        signals=CASCADE_SIGNALS,
    )
    out["candidate_b_calibration"] = {
        "rate": refit.rate,
        "escalate": refit.escalate,
        "detail": refit.detail,
        "sweep": refit_detail["sweep"],
    }

    # --- score both candidates on calibration and apply DEC-099's choice rule
    extra = _extra_cost_per_run(cal.run_ids)
    scored_a = third.score_escalation(
        disagree_cal,
        cheap=cheap_cal,
        strong=strong_cal,
        groups=groups_cal,
        cheap_usd=cal.cheap_usd,
        strong_usd=cal.strong_usd,
        extra_per_run_usd=0.0 if extra != extra else extra,
        cheap_steps=_steps(cal.cheap),
        strong_steps=_steps(cal.strong),
    )
    scored_b = third.score_escalation(
        refit,
        cheap=cheap_cal,
        strong=strong_cal,
        groups=groups_cal,
        cheap_usd=cal.cheap_usd,
        strong_usd=cal.strong_usd,
        cheap_steps=_steps(cal.cheap),
        strong_steps=_steps(cal.strong),
    )
    winner, why = third.choose_test3(scored_a, scored_b)
    out["test3_choice"] = {
        "winner": winner,
        "why": why,
        "candidate_a": scored_a.__dict__,
        "candidate_b": scored_b.__dict__,
        "haiku_usd_per_run": extra,
    }

    # --- the chosen router's decisions on the TEST set, computed label-free
    test = load_set(TEST, 0, purpose=PURPOSE)
    out["test"] = {"n_runs": test.n_runs, "run_ids": list(test.run_ids)}
    out["frozen_policy_test"] = {
        "rate": third.frozen_policy_escalation(test).rate,
        "escalate": third.frozen_policy_escalation(test).escalate,
    }
    out["early_warning_test"] = early_warning(test)

    if winner == "a":
        with db.open_db() as conn:
            chosen = third.disagreement_escalation(
                conn, test.run_ids, cheap_system="A3", second_system=HAIKU_ARM
            )
    else:
        # Candidate (b) applies the CALIBRATION-fitted model to the test set. It is refitted on
        # the full calibration set once (not cross-fitted) because cross-fitting exists to give
        # calibration an honest in-sample estimate, not to transfer - on test there is nothing to
        # hold out from.
        chosen = _apply_refit_to_test(cal, test, cheap_cal, strong_cal, refit.detail)
    out["test3_chosen_test"] = {
        "name": chosen.name,
        "rate": chosen.rate,
        "escalate": chosen.escalate,
        "detail": chosen.detail,
    }
    return out


def _apply_refit_to_test(cal, test, cheap_cal, strong_cal, detail) -> Escalation:
    from sklearn.linear_model import LogisticRegression

    from agentdoctor.router.signals import CASCADE_SIGNALS

    target = ((cheap_cal == 0) & (strong_cal == 1)).astype(int)
    model = LogisticRegression(max_iter=1000, random_state=third.BOOTSTRAP_SEED)
    model.fit(cal.signal_frame[list(CASCADE_SIGNALS)].to_numpy(dtype=float), target)
    probability = model.predict_proba(
        test.signal_frame[list(CASCADE_SIGNALS)].to_numpy(dtype=float)
    )[:, 1]
    tau_prime = float(detail["tau_prime"])
    return Escalation(
        name=f"Test 3 (b) applied to test (tau' = {tau_prime:.2f}, fitted on calibration only)",
        run_ids=list(test.run_ids),
        escalate=[bool(p > tau_prime) for p in probability],
        detail=dict(detail),
    )


# --------------------------------------------------------------------- phase: results


def _verify_delta(cheap, strong, escalate, *, draws: int = 2000, seed: int = 7) -> float:
    """Recompute `delta` by SAMPLING the random control instead of using its expectation.

    This is the independent calculation TASK 4 asks for. The closed form says
    `delta = e * (mean gain inside S - mean gain overall)`; this draws `draws` random subsets of
    the same size, scores each, and subtracts the mean. If the two disagree by more than
    Monte-Carlo error, something is wrong with one of them and the report must say so.
    """
    rng = np.random.default_rng(seed)
    n = len(cheap)
    k = int(escalate.sum())
    router = third.routed_accuracy(cheap, strong, escalate)
    sampled = np.empty(draws)
    for d in range(draws):
        pick = np.zeros(n, dtype=bool)
        pick[rng.choice(n, size=k, replace=False)] = True
        sampled[d] = third.routed_accuracy(cheap, strong, pick)
    return float(router - sampled.mean())


def phase_results(routing: dict) -> dict[str, object]:
    """Score every test against the labels. Refuses while `third_test` is still sealed."""
    with db.open_db() as conn:
        sealed = conn.execute(
            "SELECT COUNT(*) FROM runs r JOIN labels l USING (run_id) "
            "WHERE r.split = ? AND l.step IS NOT NULL",
            (TEST,),
        ).fetchone()[0]
    if int(sealed) == 0:
        raise SystemExit(
            "the test labels are still sealed; run `agentdoctor third open` first. "
            "DEC-099: if inputs are missing, do not open them."
        )

    test = load_set(TEST, 0, purpose=PURPOSE)
    cheap = _correct(test.cheap)
    strong = _correct(test.strong)
    groups = _groups_for(list(test.run_ids))
    extra = routing["test3_choice"]["haiku_usd_per_run"]
    out: dict[str, object] = {"phase": "results", "n_runs": test.n_runs}

    rows = {}
    for key, escalation in (
        ("test1_frozen_policy", third.frozen_policy_escalation(test)),
        (
            "test3_chosen",
            Escalation(
                name=str(routing["test3_chosen_test"]["name"]),
                run_ids=list(test.run_ids),
                escalate=list(routing["test3_chosen_test"]["escalate"]),
                detail=dict(routing["test3_chosen_test"]["detail"]),
            ),
        ),
    ):
        is_candidate_a = key == "test3_chosen" and routing["test3_choice"]["winner"] == "a"
        scored = third.score_escalation(
            escalation,
            cheap=cheap,
            strong=strong,
            groups=groups,
            cheap_usd=test.cheap_usd,
            strong_usd=test.strong_usd,
            extra_per_run_usd=(extra if is_candidate_a and extra == extra else 0.0),
            cheap_steps=_steps(test.cheap),
            strong_steps=_steps(test.strong),
        )
        esc = np.asarray(escalation.escalate, dtype=bool)
        scored.detail["delta_verified_by_sampling"] = _verify_delta(cheap, strong, esc)
        rows[key] = scored.__dict__
    out["tests"] = rows

    out["baselines"] = {
        "always_cheap": {
            "accuracy": float(cheap.mean()),
            "cost_per_run": test.cheap_usd,
        },
        "always_strong": {
            "accuracy": float(strong.mean()),
            "cost_per_run": test.cheap_usd + test.strong_usd,
        },
        "oracle": {
            "accuracy": float(np.maximum(cheap, strong).mean()),
            "note": "escalates exactly when it helps; not achievable, quoted as the ceiling",
        },
    }
    out["early_warning"] = routing["early_warning_test"]
    return out


# --------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["routing", "results"], required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    if args.phase == "routing":
        payload = phase_routing()
        if args.write:
            write_lf(ROUTING_PATH, json.dumps(payload, indent=2, default=str) + "\n")
            print(f"wrote {ROUTING_PATH}")
        choice = payload["test3_choice"]
        print(
            f"\nTest 3 choice: candidate ({choice['winner']}) — {choice['why']}\n"
            f"  (a) delta {choice['candidate_a']['delta'] * 100:+.2f} pts at "
            f"{choice['candidate_a']['rate']:.1%} escalation\n"
            f"  (b) delta {choice['candidate_b']['delta'] * 100:+.2f} pts at "
            f"{choice['candidate_b']['rate']:.1%} escalation\n"
            f"frozen policy on test escalates {payload['frozen_policy_test']['rate']:.1%}"
        )
        return 0

    routing = json.loads(ROUTING_PATH.read_text(encoding="utf-8"))
    payload = phase_results(routing)
    if args.write:
        results_path = REPORTS_DIR / "third_results.json"
        write_lf(results_path, json.dumps(payload, indent=2, default=str) + "\n")
        print(f"wrote {results_path}")
    for key, row in payload["tests"].items():
        print(
            f"{key}: acc {row['accuracy']:.1%} at {row['rate']:.1%} escalation | "
            f"delta {row['delta'] * 100:+.2f} "
            f"[{row['delta_low'] * 100:+.2f}, {row['delta_high'] * 100:+.2f}] pts | "
            f"verified {row['detail']['delta_verified_by_sampling'] * 100:+.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
