"""SQLite storage (06 §4), file `data/agentdoctor.db`.

Milestone 1 creates `runs`, `steps`, `labels`, `llm_calls`, `predictions` and `experiments`.
Two additions to 06 §4, both required by DEC-053: `labels` gains `step_valid`, `raw_step` and
`reason`, and `runs` gains `label_route`, so an unresolvable or out-of-range step label is
recorded rather than silently dropped or clamped.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import DB_PATH
from agentdoctor.schema import Label, Meta, Run, Step, Task

log = get_logger("data.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           TEXT PRIMARY KEY,
    source           TEXT NOT NULL,
    subset           TEXT,
    framework        TEXT,
    benchmark        TEXT,
    group_id         TEXT,
    task_question    TEXT,
    reference_answer TEXT,
    n_steps          INTEGER NOT NULL,
    n_agents         INTEGER NOT NULL,
    is_multi_agent   INTEGER NOT NULL,
    agents_json      TEXT NOT NULL,
    split            TEXT,
    excluded_reason  TEXT,
    label_route      TEXT,
    raw_hash         TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    run_id    TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    idx       INTEGER NOT NULL,
    agent     TEXT,
    kind      TEXT NOT NULL,
    content   TEXT,
    tool_name TEXT,
    tool_args TEXT,
    reasoning TEXT,
    PRIMARY KEY (run_id, idx)
);

CREATE TABLE IF NOT EXISTS labels (
    run_id     TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    agent      TEXT,
    step       INTEGER,
    mode       TEXT,
    family     TEXT,
    step_valid INTEGER NOT NULL DEFAULT 1,
    raw_step   TEXT,
    reason     TEXT
);

CREATE TABLE IF NOT EXISTS step_scores (
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    idx            INTEGER NOT NULL,
    scorer_version TEXT NOT NULL,
    score          REAL,
    rank           INTEGER,
    PRIMARY KEY (run_id, idx, scorer_version)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id         TEXT PRIMARY KEY,
    cache_key       TEXT UNIQUE,
    provider        TEXT,
    model           TEXT,
    purpose         TEXT,
    run_id          TEXT,
    seed            INTEGER,
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    thinking_tokens INTEGER,
    list_price_usd  REAL,
    billed_usd      REAL,
    free_tier       INTEGER,
    latency_ms      INTEGER,
    status          TEXT,
    created_at      TEXT,
    response_json   TEXT,
    trimmed         INTEGER DEFAULT 0,
    n_trimmed       INTEGER DEFAULT 0,
    arm             TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    pred_id     TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    system      TEXT NOT NULL,
    seed        INTEGER,
    agent       TEXT,
    step        INTEGER,
    family      TEXT,
    confidence  REAL,
    abstain     INTEGER,
    call_ids    TEXT,
    cost_usd    REAL,
    latency_ms  INTEGER,
    config_hash TEXT
);

CREATE TABLE IF NOT EXISTS experiments (
    exp_id      TEXT PRIMARY KEY,
    config_yaml TEXT,
    git_commit  TEXT,
    started_at  TEXT,
    finished_at TEXT,
    paid_usd    REAL,
    notes       TEXT
);

CREATE INDEX IF NOT EXISTS idx_scores_version  ON step_scores(scorer_version, run_id);
CREATE INDEX IF NOT EXISTS idx_runs_split      ON runs(split);
CREATE INDEX IF NOT EXISTS idx_runs_group      ON runs(group_id);
CREATE INDEX IF NOT EXISTS idx_runs_source     ON runs(source);
CREATE INDEX IF NOT EXISTS idx_preds_system    ON predictions(system, run_id, seed);
CREATE INDEX IF NOT EXISTS idx_calls_purpose   ON llm_calls(purpose);
"""


def connect(path: Path | None = None, *, create: bool = True) -> sqlite3.Connection:
    """Open the database. `path=":memory:"` is honoured for tests."""
    path = DB_PATH if path is None else path
    if path != Path(":memory:") and str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if create:
        create_tables(conn)
    return conn


@contextmanager
def open_db(path: Path | None = None, *, create: bool = True) -> Iterator[sqlite3.Connection]:
    conn = connect(path, create=create)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


#: Columns added after the first database was created, so an existing file gains them in place
#: rather than being rebuilt (the ledger is the one table that must never be recreated: it is the
#: record of money spent). `(table, column, definition)`.
ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    # DEC-065: whether this call's prompt was trimmed to the token cap, and by how many steps.
    ("llm_calls", "trimmed", "INTEGER DEFAULT 0"),
    ("llm_calls", "n_trimmed", "INTEGER DEFAULT 0"),
    # DEC-072: does this run's step text carry the injection harness's own flags? A pure string
    # match over text the model is shown — it reads **no label**, which is what lets it be
    # computed on the test sets without breaching DEC-060. NULL means "not scanned yet", which is
    # deliberately distinct from 0 ("scanned, clean").
    ("runs", "leak_marker", "INTEGER"),
    # DEC-078: which diagnosis arm a call belongs to. The ledger recorded the model and not the
    # arm, which was unambiguous only while each role had one arm with data. A4 completing on the
    # calibration set on 18 Dec 2026 made it false — A2 and A4 are both `claude-sonnet-5-5`, both
    # under `purpose = 'routerfit_arms'`, both over the same runs — and a per-model cost mean then
    # priced the full-log strong arm at nearly twice its real cost. NULL means "not attributed",
    # which is deliberately distinct from any arm name: `arm_costs` refuses to price a NULL rather
    # than averaging it in, so an unattributed call can never quietly become part of a result.
    ("llm_calls", "arm", "TEXT"),
)


def add_missing_columns(conn: sqlite3.Connection) -> list[str]:
    """Add any `ADDED_COLUMNS` the database does not have yet. Returns what was added."""
    added: list[str] = []
    for table, column, definition in ADDED_COLUMNS:
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if not existing:  # the table itself does not exist yet; SCHEMA will create it
            continue
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
            added.append(f"{table}.{column}")
    if added:
        conn.commit()
        log.info(
            "added %d column(s): %s",
            len(added),
            ", ".join(added),
            extra={"event": "schema_migrated"},
        )
    return added


def create_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
    add_missing_columns(conn)


def run_hash(run: Run) -> str:
    """Content hash of the parsed run, so parser drift is visible."""
    payload = run.model_dump_json(exclude={"meta": {"split", "excluded_reason"}})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _run_row(run: Run) -> tuple[Any, ...]:
    return (
        run.run_id,
        run.source,
        run.meta.subset,
        run.meta.framework,
        run.meta.benchmark,
        run.meta.group_id,
        run.task.question,
        run.task.reference_answer,
        run.n_steps,
        run.n_agents,
        int(run.is_multi_agent),
        json.dumps(run.agents, ensure_ascii=False),
        run.meta.split,
        run.meta.excluded_reason,
        run.meta.label_route,
        run_hash(run),
    )


def write_runs(conn: sqlite3.Connection, runs: Iterable[Run], *, batch: int = 500) -> int:
    """Insert or replace runs with their steps and labels. Returns the number written."""
    run_rows: list[tuple] = []
    step_rows: list[tuple] = []
    label_rows: list[tuple] = []
    written = 0

    def flush() -> None:
        nonlocal written
        if not run_rows:
            return
        # The columns are **named**, not positional. A bare `INSERT INTO runs VALUES (...)` broke
        # the moment DEC-072 added `runs.leak_marker`, because the placeholder count no longer
        # matched the table — and `data build` would have failed on any fresh database. Naming
        # them survives every future column that arrives with a default or a NULL.
        #
        # `leak_marker` is deliberately **not** written here: `data build` parses runs, it does
        # not scan them, and leaving the column NULL is what makes "not scanned yet" distinct from
        # "scanned, clean". `agentdoctor leak-scan` fills it in.
        conn.executemany(
            "INSERT OR REPLACE INTO runs (run_id, source, subset, framework, benchmark, "
            "group_id, task_question, reference_answer, n_steps, n_agents, is_multi_agent, "
            "agents_json, split, excluded_reason, label_route, raw_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            run_rows,
        )
        # Named for the same reason, before they become the next thing a migration breaks.
        conn.executemany(
            "INSERT OR REPLACE INTO steps (run_id, idx, agent, kind, content, tool_name, "
            "tool_args, reasoning) VALUES (?,?,?,?,?,?,?,?)",
            step_rows,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO labels (run_id, agent, step, mode, family, step_valid, "
            "raw_step, reason) VALUES (?,?,?,?,?,?,?,?)",
            label_rows,
        )
        written += len(run_rows)
        run_rows.clear()
        step_rows.clear()
        label_rows.clear()

    for run in runs:
        run_rows.append(_run_row(run))
        for step in run.steps:
            step_rows.append(
                (
                    run.run_id,
                    step.idx,
                    step.agent,
                    step.kind,
                    step.content,
                    step.tool_name,
                    None if step.tool_args is None else json.dumps(step.tool_args, default=str),
                    step.reasoning,
                )
            )
        label_rows.append(
            (
                run.run_id,
                run.label.agent,
                run.label.step,
                run.label.mode,
                run.label.family,
                int(run.label.step_valid),
                run.label.raw_step,
                run.label.reason,
            )
        )
        if len(run_rows) >= batch:
            flush()
            conn.commit()

    flush()
    conn.commit()
    log.info("wrote %d runs", written, extra={"event": "db_write", "n_runs": written})
    return written


def read_run(conn: sqlite3.Connection, run_id: str) -> Run:
    """Read one run back as a `Run`, so the round trip is lossless."""
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)

    steps = [
        Step(
            idx=step["idx"],
            agent=step["agent"],
            kind=step["kind"],
            content=step["content"] or "",
            tool_name=step["tool_name"],
            tool_args=None if step["tool_args"] is None else json.loads(step["tool_args"]),
            reasoning=step["reasoning"],
        )
        for step in conn.execute(
            "SELECT * FROM steps WHERE run_id = ? ORDER BY idx", (run_id,)
        )
    ]

    label_row = conn.execute("SELECT * FROM labels WHERE run_id = ?", (run_id,)).fetchone()
    label = (
        Label()
        if label_row is None
        else Label(
            agent=label_row["agent"],
            step=label_row["step"],
            mode=label_row["mode"],
            family=label_row["family"] or "unknown",
            step_valid=bool(label_row["step_valid"]),
            raw_step=label_row["raw_step"],
            reason=label_row["reason"],
        )
    )

    return Run(
        run_id=row["run_id"],
        source=row["source"],
        task=Task(question=row["task_question"] or "", reference_answer=row["reference_answer"]),
        agents=json.loads(row["agents_json"]),
        steps=steps,
        label=label,
        meta=Meta(
            framework=row["framework"] or "",
            benchmark=row["benchmark"] or "",
            group_id=row["group_id"] or "",
            subset=row["subset"],
            split=row["split"],
            excluded_reason=row["excluded_reason"],
            label_route=row["label_route"],
        ),
    )


def iter_runs(
    conn: sqlite3.Connection, *, split: str | None = None, source: str | None = None
) -> Iterator[Run]:
    """Stream runs back, one at a time, so a whole split never sits in memory at once."""
    for run_id in run_ids(conn, split=split, source=source):
        yield read_run(conn, run_id)


def run_ids(
    conn: sqlite3.Connection, *, split: str | None = None, source: str | None = None
) -> list[str]:
    """Sorted run ids, optionally filtered by split and/or source."""
    clauses: list[str] = []
    params: list[Any] = []
    if split is not None:
        clauses.append("split = ?")
        params.append(split)
    if source is not None:
        clauses.append("source = ?")
        params.append(source)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(f"SELECT run_id FROM runs{where} ORDER BY run_id", params)
    return [row["run_id"] for row in rows]


def set_split(
    conn: sqlite3.Connection, run_id: str, split: str | None, *, excluded_reason: str | None = None
) -> None:
    conn.execute(
        "UPDATE runs SET split = ?, excluded_reason = ? WHERE run_id = ?",
        (split, excluded_reason, run_id),
    )


def set_splits(conn: sqlite3.Connection, assignments: Iterable[tuple[str, str | None]]) -> int:
    """Bulk split assignment: an iterable of (run_id, split)."""
    rows = [(split, run_id) for run_id, split in assignments]
    conn.executemany("UPDATE runs SET split = ? WHERE run_id = ?", rows)
    conn.commit()
    return len(rows)


def counts_by(conn: sqlite3.Connection, column: str) -> dict[str, int]:
    """`SELECT <column>, COUNT(*) FROM runs GROUP BY <column>`, for reports."""
    if column not in {
        "split",
        "source",
        "framework",
        "benchmark",
        "subset",
        "is_multi_agent",
        "excluded_reason",
        "label_route",
    }:
        raise ValueError(f"column not allowed: {column}")
    rows = conn.execute(f"SELECT {column} AS key, COUNT(*) AS n FROM runs GROUP BY {column}")
    return {str(row["key"]): row["n"] for row in rows}
