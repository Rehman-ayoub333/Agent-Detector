"""Assemble the full feature table and cache it to Parquet (M2 E1).

`FeatureBuilder` owns the two things that must be fit on the **train split only** — the PCA inside
`SemanticFeaturiser` and the scaler the logistic-regression model needs. Everything else is a pure
function of a single run, so it can be computed for any split at any time.

Runs whose step label cannot be scored (`step_valid = 0`, DEC-053) are kept in the feature table
but excluded from training, and counted, so the exclusion is visible rather than silent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from agentdoctor.data import db
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import DATA_DIR
from agentdoctor.schema import Run
from agentdoctor.scorer.embed import SEMANTIC_FEATURE_NAMES, SemanticFeaturiser
from agentdoctor.scorer.features import BASE_FEATURE_NAMES, run_features

log = get_logger("scorer.build")

FEATURES_DIR = DATA_DIR / "features"

FEATURE_NAMES: tuple[str, ...] = (*BASE_FEATURE_NAMES, *SEMANTIC_FEATURE_NAMES)

# Columns that identify a row but are not features. `step_agent` is carried so agent recall@1
# can be computed from the ranking without going back to the database.
ID_COLUMNS = ("run_id", "idx", "split", "benchmark", "framework", "step_agent")
LABEL_COLUMNS = ("y", "label_step", "label_agent", "step_valid", "is_multi_agent", "n_steps_run")


@dataclass
class FeatureBuilder:
    """Builds the feature table. Fit on train, then transform any split."""

    semantic: SemanticFeaturiser = field(default_factory=SemanticFeaturiser)
    scaler: object | None = None
    version: str = "v1"
    n_train_runs: int = 0
    n_excluded_unscoreable: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.semantic.is_fitted

    def fit(self, train_runs: list[Run]) -> FeatureBuilder:
        """Fit the PCA and the scaler on the **train** runs only."""
        self.semantic.fit(train_runs, split_name="train")
        self.n_train_runs = len(train_runs)

        frame = self.transform(train_runs, split="train")
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler().fit(frame[list(FEATURE_NAMES)].to_numpy())
        log.info(
            "feature builder fitted on %d train runs (%d step rows)",
            len(train_runs),
            len(frame),
            extra={"event": "features_fit"},
        )
        return self

    def rows_for_run(self, run: Run) -> list[dict[str, float | str | int]]:
        """One row per step: ids, features, label."""
        base = run_features(run)
        semantic = self.semantic.transform(run)
        label_step = run.label.step if run.label.step_valid else None

        rows: list[dict[str, float | str | int]] = []
        for position, step in enumerate(run.steps):
            row: dict[str, float | str | int] = {
                "run_id": run.run_id,
                "idx": step.idx,
                "split": run.meta.split or "",
                "benchmark": run.meta.benchmark,
                "framework": run.meta.framework,
                "step_agent": step.agent or "",
            }
            row.update(base[position])
            row.update(semantic[position])
            # 04 §2.1: one positive per run, every other step is a negative.
            row["y"] = int(label_step is not None and step.idx == label_step)
            row["label_step"] = label_step if label_step is not None else -1
            row["label_agent"] = run.label.agent or ""
            row["step_valid"] = int(run.label.step_valid)
            row["is_multi_agent"] = int(run.is_multi_agent)
            row["n_steps_run"] = run.n_steps
            rows.append(row)
        return rows

    def transform(self, runs: list[Run], *, split: str = "") -> pd.DataFrame:
        """Feature table for these runs. Requires `fit` to have run first."""
        if not self.is_fitted:
            raise RuntimeError("call fit(train_runs) before transform()")

        rows: list[dict] = []
        for run in runs:
            if not run.steps:
                continue
            rows.extend(self.rows_for_run(run))

        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        missing = [name for name in FEATURE_NAMES if name not in frame.columns]
        if missing:
            raise AssertionError(f"features missing from the table: {missing}")
        ordered = [*ID_COLUMNS, *FEATURE_NAMES, *LABEL_COLUMNS]
        if len(set(ordered)) != len(ordered):
            duplicates = sorted({name for name in ordered if ordered.count(name) > 1})
            raise AssertionError(f"duplicate column names in the feature table: {duplicates}")
        return frame[ordered]

    def scale(self, frame: pd.DataFrame) -> np.ndarray:
        """Scaled feature matrix, for the logistic-regression model."""
        if self.scaler is None:
            raise RuntimeError("call fit(train_runs) before scale()")
        return self.scaler.transform(frame[list(FEATURE_NAMES)].to_numpy())


def trainable(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop runs whose label cannot be scored (DEC-053) and runs with no positive step.

    A run with no positive is useless to a ranker: there is nothing to rank above anything else,
    and a lambdarank group with no relevant document contributes no gradient.
    """
    scoreable = frame[frame["step_valid"] == 1]
    positives = scoreable.groupby("run_id")["y"].transform("sum")
    return scoreable[positives > 0]


def feature_path(version: str, split: str) -> Path:
    return FEATURES_DIR / f"{version}_{split}.parquet"


def write_features(frame: pd.DataFrame, version: str, split: str) -> Path:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    path = feature_path(version, split)
    frame.to_parquet(path, index=False)
    log.info(
        "wrote %d feature rows to %s",
        len(frame),
        path.name,
        extra={"event": "features_written"},
    )
    return path


def read_features(version: str, split: str) -> pd.DataFrame | None:
    path = feature_path(version, split)
    if not path.is_file():
        return None
    return pd.read_parquet(path)


def build_features(
    *,
    version: str = "v1",
    splits: tuple[str, ...] = ("train", "val", "test"),
    db_path: Path | None = None,
    splits_dir: Path | None = None,
    limit: int | None = None,
    cache: bool = True,
) -> tuple[FeatureBuilder, dict[str, pd.DataFrame]]:
    """Fit on train, then build and cache a feature table per split."""
    from agentdoctor.baselines.run_baselines import load_runs_for_set

    tables: dict[str, pd.DataFrame] = {}
    with db.open_db(db_path) as conn:
        train_runs = load_runs_for_set(conn, "train", splits_dir=splits_dir)
        if limit is not None:
            train_runs = train_runs[:limit]

        builder = FeatureBuilder(version=version).fit(train_runs)
        builder.n_excluded_unscoreable = sum(
            1 for run in train_runs if not run.label.step_valid
        )

        for split in splits:
            runs = (
                train_runs
                if split == "train"
                else load_runs_for_set(conn, split, splits_dir=splits_dir)
            )
            if limit is not None and split != "train":
                runs = runs[:limit]
            frame = builder.transform(runs, split=split)
            tables[split] = frame
            if cache and not frame.empty:
                write_features(frame, version, split)
            print(
                f"{split:10s} {len(runs):5d} runs  {len(frame):7d} step rows  "
                f"{int(frame['y'].sum()) if not frame.empty else 0:5d} positives"
            )

    return builder, tables
