"""The escalation model, exactly as frozen in 04 §3.4-3.5.

* **Model:** L2-regularised logistic regression giving `p̂ = P(the cheap answer is step-exact
  correct)`.
* **Pre-router:** fitted on `PRE_ROUTER_SIGNALS`. **Cascade:** fitted on `CASCADE_SIGNALS`.
* **Rule:** escalate to the strong arm when `p̂ < τ`; otherwise keep the cheap answer.
* **Fitting:** 5-fold cross-fitting on the router-fit set, so every trace gets an **out-of-fold**
  `p̂`.

Cross-fitting is not cross-validation for model selection here. Its job is that the τ sweep never
sees a `p̂` the model produced for a run it was trained on; an in-fold `p̂` would make the curve
look better than the router can ever be, and τ is chosen off that curve.

**Nothing in this module freezes anything.** `configs/frozen.yaml` carries no τ and this code does
not write one. The freeze gate is 7 Feb 2027 (DEC-045) and is Rehman's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentdoctor.logging_setup import get_logger
from agentdoctor.router.signals import (
    CASCADE_SIGNALS,
    PRE_ROUTER_SIGNALS,
    SignalTable,
)

log = get_logger("router.escalation")

SEED = 42
N_FOLDS = 5
ROUTERS: dict[str, tuple[str, ...]] = {
    "pre": PRE_ROUTER_SIGNALS,
    "cascade": CASCADE_SIGNALS,
}


class NotEnoughDataError(RuntimeError):
    """Raised when cross-fitting cannot give every run an out-of-fold prediction."""


@dataclass
class EscalationModel:
    """A fitted escalation model plus the out-of-fold p̂ the τ sweep is allowed to use."""

    router: str
    signals: tuple[str, ...]
    oof_probability: np.ndarray = field(default_factory=lambda: np.zeros(0))
    run_ids: list[str] = field(default_factory=list)
    target: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    full_model: Any = None
    n_folds: int = N_FOLDS
    coefficients: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0

    @property
    def n_runs(self) -> int:
        return len(self.run_ids)

    def predict_probability(self, matrix: np.ndarray) -> np.ndarray:
        """p̂ from the model fitted on **all** runs. For applying, never for choosing τ."""
        if self.full_model is None:
            raise RuntimeError(f"{self.router} router is not fitted")
        return np.asarray(self.full_model.predict_proba(matrix)[:, 1], dtype=np.float64)


def _logistic(seed: int = SEED):
    from sklearn.linear_model import LogisticRegression

    # 04 §3.4 specifies L2, which is sklearn's default. It is deliberately **not** passed as
    # `penalty="l2"`: scikit-learn 1.8 deprecates that argument and warns on every fit, and it is
    # removed in 1.10. Leaving the default is the same model and keeps the pinned dependency
    # working through that change.
    return LogisticRegression(max_iter=2000, random_state=seed)


def fit_escalation_model(
    table: SignalTable,
    router: str,
    *,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
) -> EscalationModel:
    """Cross-fit one escalation model on the router-fit set (04 §3.5)."""
    from sklearn.model_selection import StratifiedKFold

    if router not in ROUTERS:
        raise KeyError(f"unknown router {router!r}; expected one of {sorted(ROUTERS)}")

    signals = ROUTERS[router]
    matrix = table.matrix(signals)
    target = table.target
    run_ids = [str(value) for value in table.frame["run_id"]]

    classes, counts = np.unique(target, return_counts=True)
    if len(classes) < 2:
        raise NotEnoughDataError(
            f"{router}: the cheap arm is {'always' if classes[0] else 'never'} correct on this "
            "set, so there is nothing to learn about when to escalate"
        )
    if counts.min() < n_folds:
        raise NotEnoughDataError(
            f"{router}: the smaller class has {counts.min()} runs, below {n_folds} folds"
        )

    oof = np.zeros(len(target), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(matrix, target):
        fold = _logistic(seed).fit(matrix[train_idx], target[train_idx])
        oof[test_idx] = fold.predict_proba(matrix[test_idx])[:, 1]

    full = _logistic(seed).fit(matrix, target)
    model = EscalationModel(
        router=router,
        signals=signals,
        oof_probability=oof,
        run_ids=run_ids,
        target=target,
        full_model=full,
        n_folds=n_folds,
        coefficients={
            name: float(value)
            for name, value in zip(signals, full.coef_.ravel(), strict=True)
        },
        intercept=float(full.intercept_[0]),
    )
    log.info(
        "%s router cross-fitted on %d runs (%d correct), %d folds",
        router,
        model.n_runs,
        int(target.sum()),
        n_folds,
        extra={"event": "escalation_fitted"},
    )
    return model
