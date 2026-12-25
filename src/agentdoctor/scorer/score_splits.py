"""Repopulate `step_scores` for every split by **loading** the frozen scorer (DEC-073).

Why this exists as its own path rather than being a flag on `scorer run`:

`run_scorer_v1` trains, gates, scores and reports in one go. That is right for producing a scorer,
but it is the wrong tool for rebuilding a table — it retrains the model, which overwrites
`models/scorer_lgbm_v1.*`, and DEC-073 freezes those bytes because the recall they produced is
quoted in four reports and in the paper draft. So this module loads the stored booster and scores
with it. The frozen artefact is read, never written.

Why the table needed rebuilding at all: `store_scores` used to delete by `scorer_version` and is
called once per split, so each split wiped the one before it and the table held only the last
(`testA`, 184 runs, found 15 Dec 2026). `trim.py` reads this table to build the filtered view, so
A3/A4 would have broken in M3 with no error pointing at the cause.

Costs nothing: no LLM call, no network. The feature builder's PCA and scaler are re-fitted on the
**train split only**, exactly as when the model was trained, because the scaler is not part of the
stored booster.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agentdoctor.data import db
from agentdoctor.logging_setup import get_logger

log = get_logger("scorer.score_splits")

# Every set the router, the filtered view or a report may ask about. `train` is included because
# the router's signals are fitted on it; the test sets are included because `trim.py` needs a
# ranking to build their filtered view — storing a score is not computing a metric, which is the
# distinction DEC-060 draws and the reason step 5 of `run_scorer_v1` was always allowed to do it.
SCORED_SETS: tuple[str, ...] = (
    "train",
    "val",
    "test",
    "routerfit",
    "promptdev",
    "testB",
    "testA",
    # DEC-099's third dataset. Both are scored for the same reason `testA` and `testB` are:
    # `trim.py` reads this table to decide which steps the filtered view keeps, so A3/A4 cannot
    # run on a set with no ranking. **Scoring `third_test` reads no label** - the features are
    # built from trace text and shape - which is the distinction DEC-060 drew and the reason this
    # is allowed on a sealed set. The seal is on the labels, not on the trajectory.
    "third_cal",
    "third_test",
)


@dataclass
class ScoringRun:
    """What was written, per set."""

    version: str = "v1"
    rows: dict[str, int] = field(default_factory=dict)
    runs: dict[str, int] = field(default_factory=dict)
    total_seconds: float = 0.0

    @property
    def total_rows(self) -> int:
        return sum(self.rows.values())


def score_all_splits(
    *,
    version: str = "v1",
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    sets: tuple[str, ...] = SCORED_SETS,
) -> ScoringRun:
    """Score every set with the frozen booster and write `step_scores`. $0, no API call."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.baselines.run_cue_controls import load_frozen_scorer
    from agentdoctor.scorer.build import FeatureBuilder
    from agentdoctor.scorer.run_scorer import store_scores

    started = time.perf_counter()
    result = ScoringRun(version=version)

    booster, features = load_frozen_scorer()
    log.info(
        "loaded the frozen scorer (%d features)",
        len(features),
        extra={"event": "frozen_scorer_loaded"},
    )

    with db.open_db(db_path) as conn:
        train_runs = load_runs_for_set(conn, "train", splits_dir=splits_dir)
        builder = FeatureBuilder(version=version).fit(train_runs)

        for name in sets:
            runs = (
                train_runs
                if name == "train"
                else load_runs_for_set(conn, name, splits_dir=splits_dir)
            )
            if not runs:
                continue
            frame = builder.transform(runs, split=name)
            if frame.empty:
                continue
            scores = np.asarray(
                booster.predict(frame[list(features)].to_numpy()), dtype=np.float64
            )
            result.rows[name] = store_scores(conn, frame, scores, version)
            result.runs[name] = int(frame["run_id"].nunique())
            log.info(
                "%s: %d step rows for %d runs",
                name,
                result.rows[name],
                result.runs[name],
                extra={"event": "split_scored"},
            )

    result.total_seconds = time.perf_counter() - started
    return result


def main_score_splits(
    *,
    version: str = "v1",
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    sets: tuple[str, ...] = SCORED_SETS,
) -> ScoringRun:
    result = score_all_splits(
        version=version, db_path=db_path, splits_dir=splits_dir, sets=sets
    )
    print(f"\nstep_scores rebuilt with the frozen scorer ({version}), $0.00\n")
    print("| set | runs | step rows |")
    print("|---|---:|---:|")
    for name, rows in result.rows.items():
        print(f"| {name} | {result.runs[name]} | {rows} |")
    print(f"\ntotal {result.total_rows:,} rows in {result.total_seconds:.1f} s")
    return result
