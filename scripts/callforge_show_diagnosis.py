"""CallForge demo helper: show one trace and the diagnoses AgentDoctor already produced for it.

READ-ONLY. It opens data/agentdoctor.db in read-only mode, makes NO API calls, costs $0 and
changes nothing. Uses only the Python standard library.

Usage (from the repository root):
    uv run python scripts/callforge_show_diagnosis.py
    uv run python scripts/callforge_show_diagnosis.py bigcodebench_macnet_0005
"""

from __future__ import annotations

import json
import sqlite3
import sys
import textwrap
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data" / "agentdoctor.db"
DEFAULT_RUN = "gaia_magentic-one_0257"
ARMS = {"A1": ("groq", "cheap model: Groq openai/gpt-oss-20b"),
        "A2": ("anthropic", "strong model: Claude Sonnet 5.5 (Batch API)")}


def short(text: str | None, width: int = 110) -> str:
    one_line = " ".join((text or "").split())
    return one_line if len(one_line) <= width else one_line[: width - 3] + "..."


def main(run_id: str) -> int:
    if not DB.is_file():
        print(f"database not found: {DB}")
        return 1
    conn = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if run is None:
        print(f"no run called {run_id!r} in the database")
        return 1
    label = conn.execute("SELECT * FROM labels WHERE run_id = ?", (run_id,)).fetchone()

    print("=" * 78)
    print(f"TRACE  {run_id}   ({run['n_steps']} steps, framework {run['framework']}, "
          f"benchmark {run['benchmark']})")
    print("=" * 78)
    print("TASK:")
    print(textwrap.fill(short(run["task_question"], 600), 78))
    print()
    print("STEPS (first 110 characters of each):")
    for step in conn.execute(
        "SELECT idx, agent, content FROM steps WHERE run_id = ? ORDER BY idx", (run_id,)
    ):
        print(f"  step {step['idx']:>2}  [{step['agent'] or 'user'}]  {short(step['content'])}")
    print()
    print(f"TRUE ANSWER (dataset label): agent = {label['agent']}, step = {label['step']}, "
          f"type = {label['family']}")
    print()

    for arm, (provider, name) in ARMS.items():
        pred = conn.execute(
            "SELECT agent, step, confidence, abstain FROM predictions "
            "WHERE run_id = ? AND system = ? ORDER BY seed LIMIT 1",
            (run_id, arm),
        ).fetchone()
        call = conn.execute(
            "SELECT response_json, input_tokens, output_tokens, list_price_usd, created_at "
            "FROM llm_calls WHERE run_id = ? AND provider = ? AND status = 'ok' "
            "ORDER BY created_at DESC LIMIT 1",
            (run_id, provider),
        ).fetchone()
        print(f"--- {arm}  {name}")
        if pred is None:
            print("    no stored prediction for this arm")
            continue
        correct = (pred["step"] == label["step"]) and not pred["abstain"]
        print(f"    diagnosis : agent = {pred['agent']}, step = {pred['step']}, "
              f"confidence = {pred['confidence']}")
        print(f"    result    : {'CORRECT step' if correct else 'WRONG step'}")
        if call is not None:
            try:
                explanation = json.loads(call["response_json"]).get("explanation", "")
            except (TypeError, ValueError):
                explanation = ""
            if explanation:
                print("    reason    : " + textwrap.fill(
                    explanation, 70, subsequent_indent=" " * 16))
            print(f"    tokens    : {call['input_tokens']} in / {call['output_tokens']} out, "
                  f"list price ${call['list_price_usd']:.4f}  (logged {call['created_at']})")
        print()
    conn.close()
    print("Read-only: no API call was made, nothing was changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN))
