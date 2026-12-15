"""Shared test helpers.

Imported as `from helpers import ...`: pytest's default import mode puts the tests directory on
`sys.path`, so this works without making `tests` a package. Importing one test module from another
does not work, which is why these live here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentdoctor.scorer.build import FEATURE_NAMES
from agentdoctor.scorer.evaluate import RunRanking


def toy_frame(
    n_runs: int = 40, n_steps: int = 6, split: str = "train", seed: int = 0
) -> pd.DataFrame:
    """A feature frame where `rel_pos` and `n_hedging` carry the signal.

    Random noise everywhere else, so a model has something learnable but nothing trivial.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for run in range(n_runs):
        label_step = int(rng.integers(1, n_steps + 1))
        for idx in range(1, n_steps + 1):
            row: dict[str, object] = {
                "run_id": f"{split}_{run:04d}",
                "idx": idx,
                "split": split,
                "benchmark": "toy",
                "framework": "toy",
                "step_agent": f"agent{idx % 2}",
                "y": int(idx == label_step),
                "label_step": label_step,
                "label_agent": f"agent{label_step % 2}",
                "step_valid": 1,
                "is_multi_agent": 1,
                "n_steps_run": n_steps,
            }
            for name in FEATURE_NAMES:
                row[name] = float(rng.normal())
            row["rel_pos"] = idx / n_steps
            row["n_hedging"] = 5.0 if idx == label_step else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def seed_runs(conn, frame: pd.DataFrame) -> int:
    """Insert minimal `runs` rows for a toy frame.

    `step_scores` has a foreign key to `runs`, so scores cannot be stored for a run that does not
    exist — which is the behaviour we want, and means a test has to create the runs first.

    The columns are **named** rather than positional. A bare `INSERT INTO runs VALUES (...)` broke
    the moment DEC-072 added `runs.leak_marker`, because the placeholder count no longer matched
    the table — and it would break again on the next migration. Naming them costs four lines and
    survives any column that is added with a default or a NULL.
    """
    rows = []
    for run_id, group in frame.groupby("run_id", sort=False):
        rows.append(
            (
                str(run_id),
                "who_when_pro",
                "text",
                "toy",
                "toy",
                "g",
                "q",
                int(group["n_steps_run"].iloc[0]),
                1,
                int(group["is_multi_agent"].iloc[0]),
                "[]",
                str(group["split"].iloc[0]),
            )
        )
    conn.executemany(
        "INSERT OR REPLACE INTO runs (run_id, source, subset, framework, benchmark, group_id, "
        "task_question, n_steps, n_agents, is_multi_agent, agents_json, split) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    return len(rows)


def ranking(label_rank: int, n_steps: int = 10, run_id: str = "r") -> RunRanking:
    """A ranking in which the labelled step sits at 1-based position `label_rank`."""
    steps = list(range(1, n_steps + 1))
    label_step = steps.pop(label_rank - 1)
    ordered = list(steps)
    ordered.insert(label_rank - 1, label_step)
    return RunRanking(
        run_id=run_id,
        n_steps=n_steps,
        label_step=label_step,
        ranked_steps=ordered,
    )
