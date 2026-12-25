"""TASK 3 of the third-dataset brief (DEC-099): the paid runs, with the gate in code.

For each group, in the order DEC-099 fixes:

1. a **5-run smoke test** against the group's own cap;
2. a projection of the whole group **from the smoke test's MEASURED tokens**, reported beside the
   worst case;
3. if the measured projection exceeds the group's limit, **that group stops and is reported** —
   the sample is never shrunk to fit.

**Why the projection is measured and not worst-case.** The worst case assumes every answer fills
the whole output budget; measured, these answers use roughly a tenth of it (the project has seen
~152 tokens against a 1,600-token budget). Both figures are printed, and the measured one is what
the gate uses, because a gate on the worst case would stop a group that is comfortably affordable
and that would be its own kind of dishonesty. **What stops an overrun is not the projection**: it
is `BudgetGuard.check`, which refuses the individual call that would breach the cap, so a wrong
projection costs an incomplete group and never an overspend.

Resuming is free: every call is cached by `(model, messages, schema, params, seed)`, so the smoke
test's five calls are already paid for when the full group runs, and a re-run after an interruption
replays the cache at $0.0000.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

from agentdoctor.cli import load_env
from agentdoctor.data import db
from agentdoctor.data.third_split import write_lf
from agentdoctor.diagnose.arms import dry_run_arm, run_arm
from agentdoctor.llm.budget import read_spend
from agentdoctor.llm.pricing import experiment_caps, model_for_role, project_cost
from agentdoctor.paths import REPORTS_DIR

SMOKE_RUNS = 5
REPORT_PATH = REPORTS_DIR / "third_runs.md"


@dataclass(frozen=True)
class Group:
    """One spending group from DEC-099: a set of (arm, set) pairs sharing one cap."""

    name: str
    purpose: str
    members: tuple[tuple[str, str], ...]  # (arm, set)
    note: str

    @property
    def cap(self) -> float:
        return experiment_caps()[self.purpose]


#: DEC-099's groups, in DEC-099's order. A3 and A4 share one cap, as Rehman set it.
GROUPS: tuple[Group, ...] = (
    Group(
        name="A3 + A4 (the two main arms)",
        purpose="third_main",
        members=(
            ("A3", "third_cal"),
            ("A3", "third_test"),
            ("A4", "third_cal"),
            ("A4", "third_test"),
        ),
        note="Groq first, then the Claude batch, which is the order DEC-099 fixes.",
    ),
    Group(
        name="A6 Haiku 5.5 (Test 3 candidate (a))",
        purpose="third_haiku",
        members=(("A6", "third_cal"), ("A6", "third_test")),
        note="Called on EVERY run, because a disagreement needs both answers.",
    ),
    Group(
        name="A7 Opus 5.6 (side comparison)",
        purpose="third_opus",
        members=(("A7", "third_cal"),),
        note="Calibration only. Never enters a router or the main result.",
    ),
)


@dataclass
class GroupOutcome:
    """What happened to one group."""

    group: str
    cap: float
    smoke_usd: float = 0.0
    measured_input_per_call: float = 0.0
    measured_output_per_call: float = 0.0
    measured_output_max: int = 0
    estimated_input_per_call: float = 0.0
    metered_ratio: float = 1.0
    projected_usd: float = 0.0
    worst_case_usd: float = 0.0
    proceeded: bool = False
    stopped_reason: str = ""
    actual_usd: float = 0.0
    n_calls: int = 0
    members: list[dict[str, object]] = field(default_factory=list)


def _smoke_tokens(conn, *, purpose: str, model: str, limit: int) -> dict[str, float]:
    """Read back the MEASURED tokens of the most recent `limit` calls for this model/purpose.

    Read from the ledger rather than from the arm result, so the figures are the provider's own
    metered counts: our local estimate is what the projection needs to be corrected *against*.
    """
    rows = list(
        conn.execute(
            "SELECT input_tokens, output_tokens, thinking_tokens FROM llm_calls "
            "WHERE purpose = ? AND model = ? AND status = 'ok' "
            "ORDER BY created_at DESC LIMIT ?",
            (purpose, model, limit),
        )
    )
    if not rows:
        return {}
    inputs = [int(r["input_tokens"] or 0) for r in rows]
    outputs = [int(r["output_tokens"] or 0) + int(r["thinking_tokens"] or 0) for r in rows]
    return {
        "n": len(rows),
        "input_mean": sum(inputs) / len(inputs),
        "output_mean": sum(outputs) / len(outputs),
        "output_max": max(outputs),
    }


#: Which role each third-dataset arm uses. Mirrors `arms.ARMS` for the arms this script drives,
#: and is written out rather than imported so that adding an arm to `ARMS` does not silently add
#: it to a spending group.
ROLE_OF_ARM = {"A3": "cheap", "A4": "strong", "A6": "cheap_haiku", "A7": "side_opus"}


def run_group(group: Group, *, approve: bool, dry_only: bool) -> GroupOutcome:
    outcome = GroupOutcome(group=group.name, cap=group.cap)

    with db.open_db() as conn:
        # --- worst case over the whole group, before anything is called
        worst = 0.0
        estimated_inputs: list[tuple[float, int]] = []
        for member_arm, member_set in group.members:
            projection = dry_run_arm(conn, arm=member_arm, dataset=member_set)
            worst += projection.list_usd
            estimated_inputs.append((projection.mean_input_tokens, projection.n_calls))
            outcome.members.append(
                {
                    "arm": member_arm,
                    "set": member_set,
                    "n_calls": projection.n_calls,
                    "mean_input_tokens": round(projection.mean_input_tokens, 1),
                    "worst_case_usd": round(projection.list_usd, 4),
                }
            )
        outcome.worst_case_usd = worst
        total_calls = sum(n for _, n in estimated_inputs)
        outcome.estimated_input_per_call = (
            sum(mean * n for mean, n in estimated_inputs) / total_calls if total_calls else 0.0
        )
        outcome.n_calls = total_calls

        spent = read_spend(conn).by_purpose.get(group.purpose, (0.0, 0.0, 0))[0]
        headroom = group.cap - spent
        print(
            f"\n=== {group.name} ===\n"
            f"cap ${group.cap:.2f}, spent ${spent:.4f}, headroom ${headroom:.4f}\n"
            f"worst case over {total_calls} calls: ${worst:.4f}\n"
            f"{group.note}"
        )
        if dry_only:
            outcome.stopped_reason = "--dry-run: nothing was called"
            return outcome

        # --- 1. a smoke test for EVERY distinct arm in the group, not just the first.
        #
        # DEC-099 and the brief both ask for a smoke test before each group, and a group that
        # spans two providers has two unmeasured things in it. Smoking only the Groq arm would
        # leave the Claude batch - which is 90% of this group's cost - projected on an assumption.
        per_arm: dict[str, dict[str, float]] = {}
        for member_arm in dict.fromkeys(arm for arm, _ in group.members):
            smoke_set = next(s for a, s in group.members if a == member_arm)
            model = model_for_role(ROLE_OF_ARM[member_arm])[0]
            print(f"\n-- smoke test: {member_arm} ({model}) on {smoke_set}, first "
                  f"{SMOKE_RUNS} runs --")
            smoke = run_arm(
                conn,
                arm=member_arm,
                dataset=smoke_set,
                limit=SMOKE_RUNS,
                purpose=group.purpose,
                approve_over_limit=True,  # the cap, not this flag, is what guards the spend
            )
            outcome.smoke_usd += smoke.list_usd
            measured = _smoke_tokens(
                conn, purpose=group.purpose, model=model, limit=SMOKE_RUNS
            )
            if not measured:
                outcome.stopped_reason = (
                    f"{member_arm}'s smoke test produced no successful ledgered call, so the "
                    "group cannot be projected"
                )
                print(f"STOP: {outcome.stopped_reason}")
                return outcome
            per_arm[member_arm] = measured
            print(
                f"   measured over {int(measured['n'])} calls: "
                f"input {measured['input_mean']:.0f}/call, "
                f"output mean {measured['output_mean']:.0f}, max {measured['output_max']:.0f}"
            )

        # Reported at group level from the arm that dominates the cost (the last one listed).
        dominant = per_arm[group.members[-1][0]]
        outcome.measured_input_per_call = dominant["input_mean"]
        outcome.measured_output_per_call = dominant["output_mean"]
        outcome.measured_output_max = int(dominant["output_max"])

        # --- 2. project the whole group from what was measured, per arm
        #
        # Input: our own per-run estimate, corrected by that arm's measured metered/estimated
        # ratio. The estimate is per-run and deterministic, so this is close to exact.
        # Output: that arm's measured MAXIMUM of five, not its mean - a projection built on a mean
        # is wrong half the time by construction, and the max of five is the cheapest honest upper
        # bound available before the group runs.
        projected = 0.0
        for member_arm, member_set in group.members:
            projection = dry_run_arm(conn, arm=member_arm, dataset=member_set)
            if projection.n_calls == 0:
                continue
            measured = per_arm[member_arm]
            ratio = (
                measured["input_mean"] / projection.mean_input_tokens
                if projection.mean_input_tokens
                else 1.0
            )
            cost = project_cost(
                projection.model,
                n_calls=projection.n_calls,
                input_tokens_per_call=projection.mean_input_tokens * ratio,
                output_tokens_per_call=measured["output_max"],
                free_tier=projection.free_tier,
                batch=_member_uses_batch(member_arm),
            )
            projected += cost.list_usd
            outcome.metered_ratio = ratio
        outcome.projected_usd = projected

        spent = read_spend(conn).by_purpose.get(group.purpose, (0.0, 0.0, 0))[0]
        print(
            f"\nPROJECTED for the rest of the group: ${projected:.4f}\n"
            f"already spent ${spent:.4f} -> total ${spent + projected:.4f} against "
            f"cap ${group.cap:.2f}  (worst case was ${worst:.4f})"
        )

        # --- 3. the gate
        if spent + projected > group.cap:
            outcome.stopped_reason = (
                f"the measured projection puts this group at ${spent + projected:.4f} against its "
                f"${group.cap:.2f} cap. DEC-099 stops the group and reports rather than shrinking "
                f"the sample."
            )
            print(f"\n*** STOP: {outcome.stopped_reason} ***")
            return outcome
        if not approve:
            outcome.stopped_reason = "projection fits, but --approve was not passed"
            print(f"\n{outcome.stopped_reason}")
            return outcome

        # --- 4. run the rest of the group
        outcome.proceeded = True
        for member_arm, member_set in group.members:
            print(f"\n-- {member_arm} on {member_set} --")
            result = run_arm(
                conn,
                arm=member_arm,
                dataset=member_set,
                purpose=group.purpose,
                approve_over_limit=True,
            )
            outcome.actual_usd += result.list_usd
            print(
                f"   {result.n_calls} calls, {result.n_cached} cached, "
                f"{result.n_abstain} abstain, ${result.list_usd:.4f}"
            )
    return outcome


def _member_uses_batch(arm: str) -> bool:
    from agentdoctor.diagnose.arms import ARMS, uses_batch

    return uses_batch(ARMS[arm][0])


def main(argv: list[str] | None = None) -> int:
    # The CLI entry point loads `.env`; a script run as `python scripts/...` does not, and the
    # keys then look missing even though `agentdoctor keys` reports them set. That exact mistake
    # cost the 24 Dec session 100 bogus abstention rows (recorded in PROGRESS), and it cost this
    # one five more before the import below was added. Loading it here makes the script's
    # behaviour identical to the CLI's instead of relying on how it happens to be invoked.
    load_env()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        default="",
        help="run only this purpose (third_main / third_haiku / third_opus)",
    )
    parser.add_argument("--approve", action="store_true", help="actually run the full groups")
    parser.add_argument("--dry-run", action="store_true", help="project only, call nothing")
    args = parser.parse_args(argv)

    groups = [g for g in GROUPS if not args.group or g.purpose == args.group]
    outcomes = [run_group(g, approve=args.approve, dry_only=args.dry_run) for g in groups]

    print("\n=== SUMMARY ===")
    for outcome in outcomes:
        state = "ran" if outcome.proceeded else f"did not run ({outcome.stopped_reason})"
        print(
            f"{outcome.group}: cap ${outcome.cap:.2f} | worst ${outcome.worst_case_usd:.4f} | "
            f"projected ${outcome.projected_usd:.4f} | actual ${outcome.actual_usd:.4f} | {state}"
        )
    # LF, like everything else in this repository (`.gitattributes`).
    write_lf(
        REPORTS_DIR / "third_runs.json",
        json.dumps([o.__dict__ for o in outcomes], indent=2, default=str) + "\n",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
