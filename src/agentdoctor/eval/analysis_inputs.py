"""`agentdoctor analysis --dry`: what M4's pre-registered analysis still needs.

Reads nothing but counts. **No label is read, no metric is computed, no test-set answer is
scored** — DEC-060 holds every test-set metric until after the router freeze (7 Feb 2027), and the
point of this command is to rehearse M4 while that is still true.

It answers one question: *if the analysis of `eval/analysis.py` were run today, which inputs are
present and which are missing?*
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from agentdoctor.data import db
from agentdoctor.logging_setup import get_logger

log = get_logger("eval.analysis_inputs")

#: (system, evaluation set) pairs the frozen plan needs. Seeds: 3 for the cheap arms, 1 for the
#: strong arms (04 §6.4).
REQUIRED = (
    ("A1", "testA", 3),
    ("A1", "testB", 3),
    ("A2", "testA", 1),
    ("A2", "testB", 1),
    ("A3", "testA", 3),
    ("A3", "testB", 3),
    ("A4", "testA", 1),
    ("A4", "testB", 1),
    # Router-fit is where tau is fitted, so its arms are required too (08 §11, M3).
    ("A1", "routerfit", 3),
    ("A2", "routerfit", 1),
    ("A3", "routerfit", 3),
    ("A4", "routerfit", 1),
)

SET_SIZES = {"testA": 184, "testB": 120, "routerfit": 100}


@dataclass(frozen=True)
class InputStatus:
    """How much of one (system, set, seeds) requirement exists."""

    system: str
    dataset: str
    seeds_required: int
    n_runs: int
    n_stored: int
    seeds_present: int

    @property
    def expected(self) -> int:
        return self.n_runs * self.seeds_required

    @property
    def complete(self) -> bool:
        return self.expected > 0 and self.n_stored >= self.expected

    @property
    def state(self) -> str:
        if self.complete:
            return "ready"
        return "partial" if self.n_stored else "missing"

    def line(self) -> str:
        return (
            f"| {self.system} | {self.dataset} | {self.seeds_required} | "
            f"{self.n_stored}/{self.expected} | {self.seeds_present} | {self.state} |"
        )


def _stored(conn: sqlite3.Connection, system: str, dataset: str) -> tuple[int, int]:
    """(prediction rows, distinct seeds) for one arm on one set."""
    row = conn.execute(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT seed) AS seeds FROM predictions "
        "WHERE system = ? AND config_hash LIKE ?",
        (system, f"{dataset}:%"),
    ).fetchone()
    return int(row["n"] or 0), int(row["seeds"] or 0)


def collect(db_path: Path | None = None) -> list[InputStatus]:
    """One row per requirement in `REQUIRED`."""
    statuses: list[InputStatus] = []
    with db.open_db(db_path) as conn:
        for system, dataset, seeds in REQUIRED:
            n_stored, seeds_present = _stored(conn, system, dataset)
            statuses.append(
                InputStatus(
                    system=system,
                    dataset=dataset,
                    seeds_required=seeds,
                    n_runs=SET_SIZES.get(dataset, 0),
                    n_stored=n_stored,
                    seeds_present=seeds_present,
                )
            )
    return statuses


def describe(statuses: list[InputStatus]) -> str:
    """The dry-run report: a table, then what is blocking, in plain words."""
    lines = [
        "=== agentdoctor analysis --dry (03 section 8.1 / 04 section 6.6) ===",
        "No label read, no metric computed, no call made. DEC-060's gate was every input "
        "existing, not a date (DEC-080); the test sets were opened on 23 Dec 2026 under DEC-084 "
        "and the results are in reports/m4_results.md.",
        "",
        "| system | set | seeds | stored/expected | seeds present | state |",
        "|---|---|---:|---:|---:|---|",
    ]
    lines += [status.line() for status in statuses]

    ready = [s for s in statuses if s.complete]
    partial = [s for s in statuses if s.state == "partial"]
    missing = [s for s in statuses if s.state == "missing"]
    def names(group: list[InputStatus]) -> str:
        return ", ".join(f"{s.system}/{s.dataset}" for s in group) or "-"

    lines += [
        "",
        f"ready   : {len(ready)} of {len(statuses)}",
        f"partial : {len(partial)}  ({names(partial)})",
        f"missing : {len(missing)}  ({names(missing)})",
        "",
    ]

    blockers: list[str] = []
    if any(s.system in {"A3", "A4"} and not s.complete for s in statuses):
        blockers.append(
            "A3/A4 have not run: the filtered arms are built and tested but need the router-fit "
            "answers (A3: free-tier days) and the Anthropic credit (A4: ~$1.62 measured, "
            "reports/m3_readiness.md)."
        )
    if any(s.system == "A1" and not s.complete for s in statuses):
        blockers.append(
            "A1 is still running one free-tier day at a time (DEC-070); see "
            "`python -m agentdoctor.run_a1_daily --status`."
        )
    if not blockers:
        blockers.append("None: every required arm is stored. The analysis can be run.")
    lines += ["what is blocking:", *[f"  - {b}" for b in blockers], ""]
    lines.append(
        "T1/T2/T6 need no arm: they come from the data summary, the scorer report and the shift "
        "checks, all of which exist."
    )
    return "\n".join(lines)


def main_analysis_dry(db_path: Path | None = None) -> str:
    text = describe(collect(db_path))
    log.info("analysis dry run reported", extra={"event": "analysis_dry"})
    return text
