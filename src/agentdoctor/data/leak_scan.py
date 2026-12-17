"""The `leak_marker` flag and the split-level scan (DEC-072).

**What this is.** On 15 Dec 2026 the string `'is_injected': True` was found inside the step text
that the scorer and both LLM arms are shown, on the labelled step, in the `debate` and `dylan`
frameworks — those serialise the injection harness's own per-agent flags into a step's `content`.
That is not a stylistic cue, it is the ground-truth label in the model's input (DEC-071, and
`reports/rq1_baselines.md` §3).

**What DEC-072 decided.** Report every affected metric twice — all runs, and leak-free runs only —
and **do not strip the marker**: stripping changes the text a DEC-069-frozen prompt renders and
would invalidate $3.10 of completed strong-arm runs. So the marker stays, and this module's job is
to make the leak-free subset computable and auditable.

**Why the flag is broader than the DEC-071 detector.** `cue_controls.LEAK_PATTERN` is
`'is_injected': True` exactly, because that row measures *the oracle a cheat would use*. The
`leak_marker` here fires on **`is_injected` or `is_replayed` anywhere in a step's text**, because
the question it answers is different: *can this run's text be trusted at all?* A run whose flags
all read `False` still leaks by elimination — it tells a reader which agents were **not** injected,
in a trace where exactly one was. Being wrong in the safe direction costs a few runs from the
leak-free subset; being wrong the other way would quietly put contaminated runs in the clean
column.

**Why this may touch the test sets.** It reads step text and nothing else — no label, no
prediction, no accuracy. DEC-060 forbids *metrics* on the test sets, not knowing whether their
inputs are contaminated, and not knowing would be the worse failure.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from agentdoctor.baselines.rules import step_text
from agentdoctor.logging_setup import get_logger
from agentdoctor.schema import Run

log = get_logger("data.leak_scan")

# Both halves of the harness's serialised flag pair. Matched case-sensitively and without the
# value, so `'is_injected': False` fires too — see the module docstring for why that is wanted.
LEAK_MARKERS: tuple[str, ...] = ("is_injected", "is_replayed")

#: Printed under every leak-free table in every report. `leak_marker` covers the two markers above
#: and nothing else, and a second, weaker annotation leak is known to exist but is deliberately not
#: folded into the flag yet (Q-N, M4 — changing the flag would move a DEC-072 quantity that four
#: reports and the paper draft quote). Saying so under each table is the point: nobody may read
#: that column as "clean of everything we know about".
LEAK_FOOTNOTE = (
    "† **\"Leak-free\" means free of the `is_injected` / `is_replayed` marker only.** A second, "
    "weaker leak is known and **not** covered by `runs.leak_marker`: the trace harness writes "
    "*\"Repetitive loop: repeating …\"* into the observation text, so those runs are counted as "
    "leak-free above — **5 of 839 decisive leak-free validation steps (0.6%) against 0 of 5,453 "
    "others, and both test sets are unaffected** (`reports/rq1_surface_cues.md`). Scheduled for "
    "the M4 leak-free refit (Q-N), flagged rather than changed here."
)

SCANNED_SETS: tuple[str, ...] = (
    "train",
    "val",
    "test",
    "routerfit",
    "promptdev",
    "testB",
    "testA",
)


def run_has_leak_marker(run: Run) -> bool:
    """True if any step's text carries a harness flag. Reads text only, never a label."""
    return any(
        marker in step_text(step) for step in run.steps for marker in LEAK_MARKERS
    )


def marked_steps(run: Run) -> list[int]:
    """The indices of the steps that carry a marker. For auditing, not for metrics."""
    return [
        step.idx
        for step in run.steps
        if any(marker in step_text(step) for marker in LEAK_MARKERS)
    ]


@dataclass
class SplitLeakCount:
    """How much of one set carries the marker."""

    set_name: str
    n_runs: int = 0
    n_marked: int = 0
    frameworks: dict[str, int] = field(default_factory=dict)

    @property
    def share(self) -> float:
        return self.n_marked / self.n_runs if self.n_runs else 0.0

    @property
    def n_clean(self) -> int:
        return self.n_runs - self.n_marked


def count_split(runs: list[Run], set_name: str) -> SplitLeakCount:
    """Count marked runs in one set, broken down by framework."""
    count = SplitLeakCount(set_name=set_name, n_runs=len(runs))
    for run in runs:
        if not run_has_leak_marker(run):
            continue
        count.n_marked += 1
        framework = run.meta.framework or "<unknown>"
        count.frameworks[framework] = count.frameworks.get(framework, 0) + 1
    return count


def store_flags(conn: sqlite3.Connection, runs: list[Run]) -> int:
    """Write `runs.leak_marker` for these runs. Idempotent; returns how many were marked."""
    rows = [(int(run_has_leak_marker(run)), run.run_id) for run in runs]
    conn.executemany("UPDATE runs SET leak_marker = ? WHERE run_id = ?", rows)
    conn.commit()
    marked = sum(flag for flag, _ in rows)
    log.info(
        "flagged %d of %d runs", marked, len(rows), extra={"event": "leak_flags_stored"}
    )
    return marked


def clean_run_ids(conn: sqlite3.Connection) -> set[str]:
    """Run ids whose text is free of the marker, read from the stored flag.

    Only `leak_marker = 0` counts as clean. A NULL means the run has not been scanned, and
    treating "unknown" as "clean" is exactly the mistake this whole module exists to avoid.
    """
    return {
        str(row["run_id"])
        for row in conn.execute("SELECT run_id FROM runs WHERE leak_marker = 0")
    }


def counts_from_db(
    conn: sqlite3.Connection, *, splits_dir=None, sets: tuple[str, ...] = SCANNED_SETS
) -> dict[str, SplitLeakCount]:
    """Per-split counts read from the **stored** `leak_marker` flag.

    Used by reports that only load some splits into memory. `count_split` needs the parsed `Run`
    objects, so a report that loads train/val/routerfit could only ever tabulate those three — and
    `reports/rq1_baselines.md` was asserting the test sets were clean in prose while its own table
    showed three rows. Reading the stored flag covers every split for the price of one query, so
    the table now carries the numbers the prose depends on.

    A split whose runs have never been scanned (`leak_marker IS NULL`) is reported with
    `n_runs = 0` rather than as clean, which is the same three-state rule as `clean_run_ids`.
    """
    from agentdoctor.data.splits import read_split

    out: dict[str, SplitLeakCount] = {}
    for name in sets:
        if name in {"train", "val", "test"}:
            rows = conn.execute(
                "SELECT framework, leak_marker FROM runs WHERE split = ?", (name,)
            ).fetchall()
        else:
            run_ids = read_split(name, splits_dir)
            if not run_ids:
                continue
            placeholders = ",".join("?" * len(run_ids))
            rows = conn.execute(
                f"SELECT framework, leak_marker FROM runs WHERE run_id IN ({placeholders})",  # noqa: S608
                tuple(run_ids),
            ).fetchall()

        scanned = [row for row in rows if row["leak_marker"] is not None]
        count = SplitLeakCount(set_name=name, n_runs=len(scanned))
        for row in scanned:
            if not row["leak_marker"]:
                continue
            count.n_marked += 1
            framework = str(row["framework"] or "<unknown>")
            count.frameworks[framework] = count.frameworks.get(framework, 0) + 1
        if count.n_runs:
            out[name] = count
    return out


def scan_all(
    conn: sqlite3.Connection, *, splits_dir=None, sets: tuple[str, ...] = SCANNED_SETS
) -> dict[str, SplitLeakCount]:
    """Flag and count every set, test sets included. Text only — no label is read."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set

    counts: dict[str, SplitLeakCount] = {}
    for name in sets:
        runs = load_runs_for_set(conn, name, splits_dir=splits_dir)
        if not runs:
            continue
        store_flags(conn, runs)
        counts[name] = count_split(runs, name)
    return counts
