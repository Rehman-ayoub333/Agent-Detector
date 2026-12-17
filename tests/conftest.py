"""Tiny hand-made fixtures. No real dataset rows, so nothing here needs the downloads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[1]

# The trained scorer is frozen by hash (DEC-073) but **not committed**: `models/*` is git-ignored
# on purpose, and the four artefacts are 6.7 MB of binary. So a fresh clone — continuous
# integration, or anyone before their first `agentdoctor scorer run` — genuinely cannot run the
# freeze checks, and neither can any test that calls `require_frozen()` before spending.
#
# Those tests are skipped with this marker rather than weakened, because the alternative is worse
# in both directions: committing the binaries contradicts a deliberate .gitignore rule, and
# letting the assertions fail would make a red build the normal state and train everyone to
# ignore it. On a developer machine the artefacts are present and every one of these runs.
SCORER_ARTEFACTS = (
    "models/scorer_lgbm_v1.txt",
    "models/scorer_lgbm_v1.json",
    "models/scorer_logreg_v1.pkl",
    "models/scorer_logreg_v1.json",
)

needs_scorer_artefacts = pytest.mark.skipif(
    not all((REPO_ROOT / name).exists() for name in SCORER_ARTEFACTS),
    reason=(
        "the frozen scorer artefacts are not in this checkout (models/ is git-ignored); "
        "run `uv run agentdoctor scorer run` to build them"
    ),
)


# --------------------------------------------------------------------------- Who&When Pro

# Three traces, one per label-addressing style, mirroring the real frameworks.
WWP_ROWS: list[dict] = [
    {
        # smolagents / alfagent style: integer gt.step matching `step_number`
        "id": "alfworld_alfagent_0001",
        "framework": "alfagent",
        "benchmark": "alfworld",
        "task": {"query": "Find two pencils and put them in a drawer.", "answer": None},
        "trajectory": [
            {"kind": "user", "content": "Find two pencils and put them in a drawer."},
            {
                "kind": "action",
                "step_number": 1,
                "reasoning": "Desks hold stationery.",
                "action": "go to desk 1",
                "observation": "On the desk 1 you see a pencil 1.",
                "is_final_answer": False,
            },
            {
                "kind": "action",
                "step_number": 2,
                "reasoning": "Take it.",
                "action": "take pencil 1",
                "observation": "You pick up the pencil 1.",
                "is_final_answer": False,
            },
        ],
        "ground_truth": {"agent": None, "step": 2, "mode": "A.4"},
        "extras": {},
    },
    {
        # magentic-one style: gt.step is the string "round.position"
        "id": "gaia_magentic-one_0007",
        "framework": "magentic-one",
        "benchmark": "gaia",
        "task": {"query": "How many crocodiles were found in Florida?", "answer": "3"},
        "trajectory": [
            {"kind": "user", "content": "How many crocodiles were found in Florida?"},
            {
                "kind": "agent",
                "agent": "orchestrator",
                "role": "Orchestrator",
                "round": "0",
                "position": "0",
                "output": "Navigate to the USGS database.",
                "phase": "['replayed']",
            },
            {
                "kind": "agent",
                "agent": "websurfer",
                "role": "WebSurfer",
                "round": "0",
                "position": "1",
                "output": "I typed the URL into the address bar.",
                "phase": "['live']",
            },
        ],
        "ground_truth": {"agent": "websurfer", "step": "0.1", "mode": "R.1"},
        "extras": {"agents": ["orchestrator", "websurfer"]},
    },
    {
        # macnet / metagpt style: no gt.step at all; the injected entry is the label
        "id": "humaneval_macnet_0003",
        "framework": "macnet",
        "benchmark": "humaneval",
        "task": {"query": "Complete the function according to its signature.", "answer": None},
        "trajectory": [
            {"kind": "user", "content": "Complete the function according to its signature."},
            {
                "agent_id": "node_0",
                "role": "author",
                "stage": "source_generate_code",
                "output": "```python\nreturn df\n```",
                "is_injected": "True",
                "is_replayed": "False",
            },
            {
                "agent_id": "node_1",
                "role": "critic",
                "stage": "critic",
                "output": "The conversion is wrong.",
                "is_injected": "False",
                "is_replayed": "False",
            },
        ],
        "ground_truth": {"agent": "node_0", "round": 0, "position": 0, "mode": "R.4"},
        "extras": {"agents": ["node_0", "node_1"]},
    },
]


@pytest.fixture
def wwp_jsonl(tmp_path: Path) -> Path:
    """A 3-row text.jsonl with the JSON-in-string encoding the real file uses."""
    path = tmp_path / "text.jsonl"
    lines = []
    for row in WWP_ROWS:
        encoded = dict(row)
        for key in ("task", "trajectory", "ground_truth", "extras"):
            encoded[key] = json.dumps(row[key])
        lines.append(json.dumps(encoded))
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return path


# --------------------------------------------------------------------------- Who&When

# Algorithm-Generated: history messages carry `name`; mistake_step is a 0-based string.
WW_AG_ROWS: list[dict] = [
    {
        "is_correct": False,
        "question": "How much did I save with a season pass?",
        "question_ID": "a" * 64,
        "ground_truth": "$55",
        "history": [
            {"role": "user", "name": "Manager", "content": "Plan the price comparison."},
            {"role": "assistant", "name": "WebServing_Expert", "content": "Daily tickets cost $X."},
            {
                "role": "assistant",
                "name": "Verification_Expert",
                "content": "I could not collect price data.",
            },
        ],
        "mistake_agent": "Verification_Expert",
        "mistake_step": "2",
        "mistake_reason": "The agent failed to collect price data.",
    },
    {
        "is_correct": False,
        "question": "Which paper was published first?",
        "question_ID": "b" * 64,
        "ground_truth": "1998",
        "history": [
            {"role": "user", "name": "Manager", "content": "Search for both papers."},
            {"role": "assistant", "name": "Computer_terminal", "content": "exitcode: 1 (error)"},
        ],
        "mistake_agent": "Manager",
        "mistake_step": "0",
        "mistake_reason": "The plan omitted the second paper.",
    },
]

# Hand-Crafted: no `name`; `role` is the speaker. Extra columns, and `mistake_type`.
WW_HC_ROWS: list[dict] = [
    {
        "history": [
            {"role": "human", "content": "I read a paper about fast radio bursts."},
            {"role": "Orchestrator (thought)", "content": "Initial plan: search Arxiv."},
            {"role": "Orchestrator (-> WebSurfer)", "content": "Please open the paper."},
            {"role": "WebSurfer", "content": "I could not access the document."},
        ],
        "question": "I read a paper about fast radio bursts.",
        "groundtruth": "0.2",
        "is_corrected": False,
        "mistake_agent": "WebSurfer",
        "mistake_step": "3",
        "mistake_reason": "WebSurfer could not access the requested documents.",
        "question_ID": "5f982798-16b9-4051-ab57-cfc7ebdb2a91",
        "mistake_type": "Tool failure",
    },
    {
        # a deliberately out-of-range label, like the 3 real Hand-Crafted rows
        "history": [
            {"role": "human", "content": "What is the highest rated restaurant?"},
            {"role": "Orchestrator (thought)", "content": "Updated Ledger: not satisfied."},
        ],
        "question": "What is the highest rated restaurant?",
        "groundtruth": "Cafe",
        "is_corrected": False,
        "mistake_agent": "Assistant",
        "mistake_step": "8",
        "mistake_reason": "The assistant never ran.",
        "question_ID": "c" * 64,
        "mistake_type": "nan",
    },
]


@pytest.fixture
def who_when_dir(tmp_path: Path) -> Path:
    """A directory holding the two Who&When parquet files, with the real column differences."""
    import pandas as pd

    directory = tmp_path / "who_when"
    directory.mkdir()
    pd.DataFrame(WW_AG_ROWS).to_parquet(directory / "Algorithm-Generated.parquet")
    pd.DataFrame(WW_HC_ROWS).to_parquet(directory / "Hand-Crafted.parquet")
    return directory
