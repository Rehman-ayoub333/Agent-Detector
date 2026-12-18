"""DEC-078: attribute existing `llm_calls` rows to a diagnosis arm, deterministically.

The ledger recorded the model and not the arm. That was unambiguous only while each role had one
arm with data, and A4 completing on the calibration set on 18 Dec 2026 ended it: A2 and A4 are both
`claude-sonnet-5-5`, both under `purpose = 'routerfit_arms'`, both over the same 100 runs.

**Nothing here guesses.** Attribution comes from the `experiments` table, which records one row per
finished arm run as `<ARM>:<dataset>:seed<N>` with the timestamp it finished. Two rules, applied in
order:

1. **One candidate.** If only one arm could have produced a (purpose, model) group — the arms whose
   role maps to that model, restricted to those with an `experiments` row for a dataset in that
   group — every row in the group is that arm's.
2. **Several candidates, disjoint days.** If two arms share the group, each call is assigned by
   matching its UTC **date** to the date of exactly one candidate's experiment row. This is applied
   only when the candidates' dates do not overlap, so a call can never match two arms.

Anything left over stays **NULL** and is counted in the report. A NULL is not a failure to be
tidied away: `arm_costs` refuses to price a group containing one, so an unattributed call can never
quietly become part of a published number. That is the whole point of the column.

Run with `agentdoctor data backfill-arm`. It makes no API call and costs nothing.
"""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field

from agentdoctor.data import db
from agentdoctor.diagnose.arms import ARMS
from agentdoctor.llm.pricing import model_for_role
from agentdoctor.logging_setup import get_logger

log = get_logger("data.arm_backfill")

#: `experiments.exp_id` for an arm run, e.g. `A2:routerfit:seed0`. The `batch:msgbatch_...` rows
#: are a different kind of record and are deliberately not matched.
EXP_ID = re.compile(r"^(?P<arm>A\d+):(?P<dataset>[^:]+):seed(?P<seed>\d+)$")

#: Which evaluation sets a budget purpose covers. A purpose is how the ledger groups spend; a
#: dataset is what an experiment row names, and the two are not the same word.
PURPOSE_DATASETS: dict[str, tuple[str, ...]] = {
    "routerfit_arms": ("routerfit",),
    "test_arms": ("testA", "testB"),
    "promptdev": ("promptdev",),
    "pilot": ("promptdev", "val"),
}


@dataclass
class BackfillReport:
    """What the backfill did, in enough detail to check it."""

    assigned: dict[str, int] = field(default_factory=dict)
    unattributed: int = 0
    unattributed_groups: list[str] = field(default_factory=list)
    already_set: int = 0

    @property
    def total_assigned(self) -> int:
        return sum(self.assigned.values())

    def describe(self) -> str:
        lines = ["=== DEC-078 arm backfill ==="]
        if self.already_set:
            lines.append(f"already attributed : {self.already_set}")
        for arm in sorted(self.assigned):
            lines.append(f"{arm:<19}: {self.assigned[arm]}")
        lines.append(f"{'unattributed':<19}: {self.unattributed}")
        for group in self.unattributed_groups:
            lines.append(f"  - {group}")
        if self.unattributed:
            lines.append(
                "\nNULL is deliberate, not a gap to be filled by hand: `arm_costs` refuses to "
                "price a group containing one rather than averaging it in."
            )
        return "\n".join(lines)


def arm_models() -> dict[str, str]:
    """arm -> the model its role currently maps to."""
    return {arm: model_for_role(role)[0] for arm, (role, _view) in ARMS.items()}


def experiment_arms(conn: sqlite3.Connection) -> dict[tuple[str, str], set[str]]:
    """(arm, dataset) -> the UTC dates on which that arm run was recorded."""
    dates: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in conn.execute("SELECT exp_id, finished_at, started_at FROM experiments").fetchall():
        match = EXP_ID.match(str(row["exp_id"]))
        if not match:
            continue
        stamp = str(row["finished_at"] or row["started_at"] or "")
        if len(stamp) >= 10:
            dates[(match["arm"], match["dataset"])].add(stamp[:10])
    return dates


def backfill(conn: sqlite3.Connection, *, dry_run: bool = False) -> BackfillReport:
    """Attribute every `llm_calls` row it can, and report what it could not."""
    report = BackfillReport()
    report.already_set = int(
        conn.execute("SELECT COUNT(*) FROM llm_calls WHERE arm IS NOT NULL").fetchone()[0]
    )

    models = arm_models()
    exp_dates = experiment_arms(conn)

    groups = conn.execute(
        "SELECT purpose, model, COUNT(*) AS n FROM llm_calls WHERE arm IS NULL "
        "GROUP BY purpose, model"
    ).fetchall()

    for group in groups:
        purpose, model, n = str(group["purpose"]), str(group["model"]), int(group["n"])
        datasets = PURPOSE_DATASETS.get(purpose, ())

        # The arms that (a) use this model and (b) have a recorded run on one of this purpose's
        # datasets. Both halves matter: (a) alone would offer A4 for every claude group, including
        # the test sets it never completed.
        candidates = sorted(
            arm
            for arm, arm_model in models.items()
            if arm_model == model and any((arm, ds) in exp_dates for ds in datasets)
        )

        if len(candidates) == 1:
            _assign(conn, purpose, model, candidates[0], dry_run=dry_run)
            report.assigned[candidates[0]] = report.assigned.get(candidates[0], 0) + n
            continue

        if len(candidates) > 1:
            by_date: dict[str, str] = {}
            overlapping = False
            for arm in candidates:
                for dataset in datasets:
                    for day in exp_dates.get((arm, dataset), set()):
                        if by_date.setdefault(day, arm) != arm:
                            overlapping = True
            if not overlapping and by_date:
                moved = _assign_by_date(conn, purpose, model, by_date, dry_run=dry_run)
                for arm, count in moved.items():
                    report.assigned[arm] = report.assigned.get(arm, 0) + count
                left = n - sum(moved.values())
                if left:
                    report.unattributed += left
                    report.unattributed_groups.append(
                        f"{purpose} / {model}: {left} row(s) on a date no experiment covers"
                    )
                continue
            report.unattributed += n
            report.unattributed_groups.append(
                f"{purpose} / {model}: {n} row(s), candidates {' and '.join(candidates)} "
                f"{'ran on the same day' if overlapping else 'have no dated experiment row'}"
            )
            continue

        report.unattributed += n
        report.unattributed_groups.append(
            f"{purpose} / {model}: {n} row(s), no arm has a recorded run on this purpose's sets"
        )

    if not dry_run:
        conn.commit()
    log.info(
        "backfilled %d row(s), %d left NULL",
        report.total_assigned,
        report.unattributed,
        extra={"event": "arm_backfill"},
    )
    return report


def _assign(
    conn: sqlite3.Connection, purpose: str, model: str, arm: str, *, dry_run: bool
) -> None:
    if dry_run:
        return
    conn.execute(
        "UPDATE llm_calls SET arm = ? WHERE arm IS NULL AND purpose = ? AND model = ?",
        (arm, purpose, model),
    )


def _assign_by_date(
    conn: sqlite3.Connection,
    purpose: str,
    model: str,
    by_date: dict[str, str],
    *,
    dry_run: bool,
) -> dict[str, int]:
    moved: dict[str, int] = {}
    for day, arm in by_date.items():
        count = int(
            conn.execute(
                "SELECT COUNT(*) FROM llm_calls WHERE arm IS NULL AND purpose = ? "
                "AND model = ? AND created_at LIKE ?",
                (purpose, model, f"{day}%"),
            ).fetchone()[0]
        )
        if not count:
            continue
        moved[arm] = moved.get(arm, 0) + count
        if not dry_run:
            conn.execute(
                "UPDATE llm_calls SET arm = ? WHERE arm IS NULL AND purpose = ? "
                "AND model = ? AND created_at LIKE ?",
                (arm, purpose, model, f"{day}%"),
            )
    return moved


def main(dry_run: bool = False) -> BackfillReport:  # pragma: no cover - CLI glue
    with db.open_db() as conn:
        report = backfill(conn, dry_run=dry_run)
    print(report.describe())
    return report
