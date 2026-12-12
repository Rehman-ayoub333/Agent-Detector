"""Train the step scorer: logistic regression and a LightGBM ranker (04 §2.3-2.4, M2 E2).

Two models, simplest first (04 §2.3):

* **LogReg** — pointwise on scaled features. The honest "is a linear model enough?" check.
* **LGBMRanker** — `lambdarank`, one query group per run. A ranking objective is the right shape
  for the question: we need the decisive step ranked above the others *within its own run*, and we
  do not care what score it gets relative to a different run's steps.

Only the **train** split is used for fitting, and only **val** for model selection (DEC-002,
DEC-060). Runs whose label cannot be scored are excluded and counted (DEC-053).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import MODELS_DIR
from agentdoctor.scorer.build import FEATURE_NAMES, trainable

log = get_logger("scorer.train")

SEED = 42
NDCG_AT = 3  # early stopping watches val NDCG@3 (E2)
MAX_ESTIMATORS = 500

# The grid, exactly as specified: 2 x 2 x 2 = 8 settings, well inside the 12 allowed.
GRID_NUM_LEAVES = (15, 31)
GRID_LEARNING_RATE = (0.05, 0.1)
GRID_MIN_CHILD_SAMPLES = (10, 30)


@dataclass
class GridPoint:
    """One LightGBM setting."""

    num_leaves: int
    learning_rate: float
    min_child_samples: int

    def as_params(self) -> dict[str, Any]:
        return {
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_child_samples": self.min_child_samples,
        }

    def label(self) -> str:
        return (
            f"leaves={self.num_leaves} lr={self.learning_rate} "
            f"min_child={self.min_child_samples}"
        )


def grid() -> list[GridPoint]:
    return [
        GridPoint(leaves, rate, min_child)
        for leaves in GRID_NUM_LEAVES
        for rate in GRID_LEARNING_RATE
        for min_child in GRID_MIN_CHILD_SAMPLES
    ]


@dataclass
class TrainedScorer:
    """A fitted model plus everything needed to reproduce and report it."""

    kind: str  # "logreg" | "lgbm"
    model: Any = None
    params: dict[str, Any] = field(default_factory=dict)
    best_iteration: int | None = None
    val_ndcg: float | None = None
    train_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    n_train_runs: int = 0
    n_train_rows: int = 0
    n_excluded_unscoreable: int = 0
    feature_names: tuple[str, ...] = FEATURE_NAMES
    version: str = "v1"

    def predict(self, frame: pd.DataFrame, scaler: Any = None) -> np.ndarray:
        """Score every row. Higher means more likely to be the decisive step."""
        matrix = frame[list(self.feature_names)].to_numpy()
        if self.kind == "logreg":
            if scaler is None:
                raise ValueError("logreg needs the train-fitted scaler")
            return self.model.predict_proba(scaler.transform(matrix))[:, 1]
        return np.asarray(self.model.predict(matrix), dtype=np.float64)

    def importances(self, top: int = 15) -> list[tuple[str, float]]:
        """Top features by importance (LightGBM gain, or |coefficient| for LogReg)."""
        if self.kind == "lgbm":
            values = np.asarray(
                self.model.booster_.feature_importance(importance_type="gain"), dtype=np.float64
            )
        else:
            values = np.abs(np.asarray(self.model.coef_, dtype=np.float64).ravel())
        order = np.argsort(values)[::-1][:top]
        return [(self.feature_names[i], float(values[i])) for i in order]

    def metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("model", None)
        data["feature_names"] = list(self.feature_names)
        return data


def _group_sizes(frame: pd.DataFrame) -> np.ndarray:
    """Rows per run, in table order. LightGBM's `group` argument wants exactly this."""
    return frame.groupby("run_id", sort=False).size().to_numpy()


def _peak_rss_mb() -> float:
    """Peak resident memory in MB. Reported in scorer_v1.md as an NFR check (06 §7.2).

    Returns 0.0 if it cannot be read, which is why the report shows the number rather than an
    assertion: a missing measurement should be visible, not silently pass a memory budget.
    """
    try:
        import resource  # POSIX only

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        return _peak_rss_mb_windows()


def _peak_rss_mb_windows() -> float:
    """Windows peak working set via psapi.

    The handle types must be declared. `GetCurrentProcess` returns a HANDLE, and with ctypes'
    default `c_int` restype it is truncated on 64-bit Windows, so `GetProcessMemoryInfo` fails and
    returns 0 — which is exactly what the first scorer report showed (peak RSS 0 MB).
    """
    try:
        import ctypes
        import ctypes.wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GetCurrentProcess.argtypes = []
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Counters),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return 0.0
        return counters.PeakWorkingSetSize / (1024 * 1024)
    except Exception:  # pragma: no cover - non-Windows or a locked-down host
        return 0.0


def train_logreg(
    train: pd.DataFrame, scaler: Any, *, version: str = "v1", seed: int = SEED
) -> TrainedScorer:
    """Pointwise logistic regression on scaled features (04 §2.3's simple baseline).

    `class_weight="balanced"` matters here: there is one positive step per run against six or
    more negatives, so an unweighted fit would do well by predicting "not the decisive step"
    everywhere.
    """
    from sklearn.linear_model import LogisticRegression

    usable = trainable(train)
    started = time.perf_counter()
    model = LogisticRegression(
        max_iter=2000, random_state=seed, class_weight="balanced"
    ).fit(scaler.transform(usable[list(FEATURE_NAMES)].to_numpy()), usable["y"].to_numpy())
    elapsed = time.perf_counter() - started

    return TrainedScorer(
        kind="logreg",
        model=model,
        params={"max_iter": 2000, "class_weight": "balanced", "random_state": seed},
        train_seconds=elapsed,
        peak_rss_mb=_peak_rss_mb(),
        n_train_runs=int(usable["run_id"].nunique()),
        n_train_rows=len(usable),
        n_excluded_unscoreable=int((train["step_valid"] == 0).sum()),
        version=version,
    )


def train_ranker(
    train: pd.DataFrame,
    val: pd.DataFrame,
    point: GridPoint,
    *,
    version: str = "v1",
    seed: int = SEED,
    n_estimators: int = MAX_ESTIMATORS,
) -> TrainedScorer:
    """One LGBMRanker fit, with early stopping on val NDCG@3."""
    import lightgbm as lgb

    train_rows = trainable(train)
    val_rows = trainable(val)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=n_estimators,
        random_state=seed,
        verbose=-1,
        **point.as_params(),
    )

    started = time.perf_counter()
    # lightgbm 4.7 deprecates `eval_set` in favour of `eval_X` / `eval_y`.
    model.fit(
        train_rows[list(FEATURE_NAMES)].to_numpy(),
        train_rows["y"].to_numpy(),
        group=_group_sizes(train_rows),
        eval_X=val_rows[list(FEATURE_NAMES)].to_numpy(),
        eval_y=val_rows["y"].to_numpy(),
        eval_group=[_group_sizes(val_rows)],
        eval_at=[NDCG_AT],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    elapsed = time.perf_counter() - started

    score = model.best_score_.get("valid_0", {}).get(f"ndcg@{NDCG_AT}")
    return TrainedScorer(
        kind="lgbm",
        model=model,
        params={**point.as_params(), "objective": "lambdarank", "random_state": seed},
        best_iteration=model.best_iteration_,
        val_ndcg=float(score) if score is not None else None,
        train_seconds=elapsed,
        peak_rss_mb=_peak_rss_mb(),
        n_train_runs=int(train_rows["run_id"].nunique()),
        n_train_rows=len(train_rows),
        n_excluded_unscoreable=int((train["step_valid"] == 0).sum()),
        version=version,
    )


def train_ranker_on_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    point: GridPoint,
    features: tuple[str, ...],
    *,
    version: str = "v1",
    seed: int = SEED,
    n_estimators: int = MAX_ESTIMATORS,
) -> TrainedScorer:
    """Same ranker, restricted to a subset of the features (M2 S1).

    Used for the shift-risk check: a model given only the length features shows how much of the
    full model's score is explained by trace shape rather than by what the steps say.
    """
    import lightgbm as lgb

    train_rows = trainable(train)
    val_rows = trainable(val)
    columns = list(features)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=n_estimators,
        random_state=seed,
        verbose=-1,
        **point.as_params(),
    )
    started = time.perf_counter()
    model.fit(
        train_rows[columns].to_numpy(),
        train_rows["y"].to_numpy(),
        group=_group_sizes(train_rows),
        eval_X=val_rows[columns].to_numpy(),
        eval_y=val_rows["y"].to_numpy(),
        eval_group=[_group_sizes(val_rows)],
        eval_at=[NDCG_AT],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    elapsed = time.perf_counter() - started

    score = model.best_score_.get("valid_0", {}).get(f"ndcg@{NDCG_AT}")
    return TrainedScorer(
        kind="lgbm",
        model=model,
        params={**point.as_params(), "objective": "lambdarank", "features": columns},
        best_iteration=model.best_iteration_,
        val_ndcg=float(score) if score is not None else None,
        train_seconds=elapsed,
        n_train_runs=int(train_rows["run_id"].nunique()),
        n_train_rows=len(train_rows),
        feature_names=features,
        version=version,
    )


@dataclass
class GridResult:
    """The whole sweep, so the report can show what was tried, not just what won."""

    rows: list[tuple[GridPoint, float | None, int | None, float]] = field(default_factory=list)
    best: TrainedScorer | None = None

    def table(self) -> list[tuple[str, str, str, str]]:
        return [
            (
                point.label(),
                "n/a" if score is None else f"{score:.4f}",
                "n/a" if iteration is None else str(iteration),
                f"{seconds:.1f}",
            )
            for point, score, iteration, seconds in self.rows
        ]


def sweep_ranker(
    train: pd.DataFrame, val: pd.DataFrame, *, version: str = "v1", seed: int = SEED
) -> GridResult:
    """Fit every grid point and keep the best by val NDCG@3."""
    result = GridResult()
    best_score = -np.inf

    for point in grid():
        scorer = train_ranker(train, val, point, version=version, seed=seed)
        result.rows.append(
            (point, scorer.val_ndcg, scorer.best_iteration, scorer.train_seconds)
        )
        log.info(
            "grid %s -> val ndcg@%d %s (best iter %s, %.1fs)",
            point.label(),
            NDCG_AT,
            "n/a" if scorer.val_ndcg is None else f"{scorer.val_ndcg:.4f}",
            scorer.best_iteration,
            scorer.train_seconds,
            extra={"event": "grid_point"},
        )
        if scorer.val_ndcg is not None and scorer.val_ndcg > best_score:
            best_score = scorer.val_ndcg
            result.best = scorer

    return result


def save_scorer(scorer: TrainedScorer, *, directory: Path | None = None) -> Path:
    """Save the model and its metadata under `models/`."""
    directory = MODELS_DIR if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)

    stem = f"scorer_{scorer.kind}_{scorer.version}"
    if scorer.kind == "lgbm":
        model_path = directory / f"{stem}.txt"
        scorer.model.booster_.save_model(str(model_path))
    else:
        import pickle

        model_path = directory / f"{stem}.pkl"
        model_path.write_bytes(pickle.dumps(scorer.model))

    (directory / f"{stem}.json").write_text(
        json.dumps(scorer.metadata(), indent=2, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("saved %s", model_path.name, extra={"event": "scorer_saved"})
    return model_path
