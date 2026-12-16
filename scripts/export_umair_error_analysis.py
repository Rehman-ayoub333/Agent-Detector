"""Export the cheap arm's mistakes for manual error analysis (Umair's task, proposal §10).

    uv run python scripts/export_umair_error_analysis.py

READ-ONLY on the database, no API call, $0. Writes `data/exports/umair_error_analysis.csv`:
one row per router-fit or prompt-dev run where the **cheap arm at seed 0** named the wrong step
(or abstained), with the strong arm's answer beside it and an empty `reason_category` column to
fill in.

The file carries raw trace text (task and step content), so `data/exports/` is git-ignored and the
CSV is shared with Umair directly. Only sets that DEC-060 allows us to look at are included:
router-fit and prompt-dev. **No test-set run appears in it**, which the script asserts.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "agentdoctor.db"
OUT = ROOT / "data" / "exports" / "umair_error_analysis.csv"
SPLITS = ROOT / "data" / "splits"

CHEAP, STRONG = "A1", "A2"
SEED = 0
FORBIDDEN = ("testA", "testB")

COLUMNS = [
    "run_id",
    "set",
    "framework",
    "benchmark",
    "n_steps",
    "task",
    "true_agent",
    "true_step",
    "true_failure_type",
    "guilty_step_text",
    "cheap_agent",
    "cheap_step",
    "cheap_confidence",
    "cheap_abstained",
    "cheap_explanation",
    "strong_agent",
    "strong_step",
    "strong_confidence",
    "strong_explanation",
    "strong_correct",
    "reason_category",
]


def short(text: object, limit: int) -> str:
    """Truncate and flatten to one line — a cell with newlines is a CSV nobody can read."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def read_split(name: str) -> list[str]:
    path = SPLITS / f"{name}.txt"
    if not path.exists():
        raise SystemExit(f"missing split file: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def explanation_of(conn: sqlite3.Connection, run_id: str, provider: str) -> str:
    """The model's own reason, from the stored response of its most recent successful call."""
    # Pinned to the arm purposes on purpose: a `pilot` or `smoke` call on the same run would
    # otherwise be picked up as the arm's reason if it happened to be the most recent one.
    row = conn.execute(
        "SELECT response_json FROM llm_calls WHERE run_id = ? AND provider = ? AND status = 'ok' "
        "AND purpose IN ('routerfit_arms', 'promptdev') ORDER BY created_at DESC LIMIT 1",
        (run_id, provider),
    ).fetchone()
    if row is None:
        return ""
    try:
        return str(json.loads(row["response_json"]).get("explanation", ""))
    except (TypeError, ValueError):
        return ""


def prediction(conn: sqlite3.Connection, run_id: str, system: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT agent, step, confidence, abstain FROM predictions "
        "WHERE run_id = ? AND system = ? AND (seed = ? OR seed IS NULL) ORDER BY seed LIMIT 1",
        (run_id, system, SEED),
    ).fetchone()


def main() -> int:
    if not DB.exists():
        raise SystemExit(f"no database at {DB}; run `agentdoctor data build` first")
    conn = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    forbidden: set[str] = set()
    for name in FORBIDDEN:
        path = SPLITS / f"{name}.txt"
        if path.exists():
            forbidden |= set(read_split(name))

    rows: list[dict[str, object]] = []
    n_seen = n_no_pred = 0
    for set_name in ("routerfit", "promptdev"):
        for run_id in read_split(set_name):
            run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run is None:
                continue
            n_seen += 1
            cheap = prediction(conn, run_id, CHEAP)
            if cheap is None:
                n_no_pred += 1
                continue
            label = conn.execute(
                "SELECT * FROM labels WHERE run_id = ?", (run_id,)
            ).fetchone()
            if label is None:
                continue
            cheap_wrong = bool(cheap["abstain"]) or cheap["step"] != label["step"]
            if not cheap_wrong:
                continue

            guilty = conn.execute(
                "SELECT content FROM steps WHERE run_id = ? AND idx = ?",
                (run_id, label["step"]),
            ).fetchone()
            strong = prediction(conn, run_id, STRONG)
            strong_ok = (
                ""
                if strong is None
                else (
                    "yes"
                    if not strong["abstain"] and strong["step"] == label["step"]
                    else "no"
                )
            )
            rows.append(
                {
                    "run_id": run_id,
                    "set": set_name,
                    "framework": run["framework"],
                    "benchmark": run["benchmark"],
                    "n_steps": run["n_steps"],
                    "task": short(run["task_question"], 300),
                    "true_agent": label["agent"],
                    "true_step": label["step"],
                    "true_failure_type": label["family"],
                    "guilty_step_text": short(guilty["content"] if guilty else "", 400),
                    "cheap_agent": cheap["agent"],
                    "cheap_step": cheap["step"],
                    "cheap_confidence": cheap["confidence"],
                    "cheap_abstained": "yes" if cheap["abstain"] else "no",
                    "cheap_explanation": short(explanation_of(conn, run_id, "groq"), 600),
                    "strong_agent": "" if strong is None else strong["agent"],
                    "strong_step": "" if strong is None else strong["step"],
                    "strong_confidence": "" if strong is None else strong["confidence"],
                    "strong_explanation": short(explanation_of(conn, run_id, "anthropic"), 600),
                    "strong_correct": strong_ok,
                    "reason_category": "",
                }
            )
    conn.close()

    leaked = sorted({str(row["run_id"]) for row in rows} & forbidden)
    if leaked:  # DEC-060: no test-set run may reach a file anyone reads by hand
        raise SystemExit(
            f"refusing to write: {len(leaked)} test-set run(s) present, e.g. {leaked[:3]}"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    both_wrong = sum(1 for row in rows if row["strong_correct"] == "no")
    strong_right = sum(1 for row in rows if row["strong_correct"] == "yes")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  runs considered        : {n_seen} (router-fit + prompt-dev)")
    print(f"  no cheap prediction yet: {n_no_pred}")
    print(f"  cheap arm wrong        : {len(rows)}")
    print(f"  strong arm got it right: {strong_right}   both wrong: {both_wrong}")
    print("  test-set runs included : 0 (asserted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
