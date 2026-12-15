"""Router signals, exactly as frozen in 04 §3.3.

| Signal                                                   | pre-router | cascade |
|----------------------------------------------------------|---|---|
| scorer softmax top-1 probability, margin (top1 - top2), entropy | yes | yes |
| run length n, number of agents                            | yes | yes |
| cheap step == scorer top-1?, \\|cheap step - scorer top-1\\|  | --  | yes |
| cheap self-reported confidence (0-1)                      | --  | yes |
| cheap abstained / invalid JSON                            | --  | yes (forces escalation) |

The split matters and is the point of having two routers: the **pre-router** may only look at
things known *before* paying for the cheap call, so it can skip the cheap call entirely; the
**cascade** has already paid for it and may read the answer. Mixing the two would make the
pre-router's cost model a lie, so the column lists are data here rather than a comment.

The scorer signals are a softmax over one run's raw LambdaRank scores. LambdaRank scores are not
probabilities and the softmax does not make them calibrated ones — it makes them *comparable
within a run*, which is all three signals need: how peaked is this ranking, and by how much.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PRE_ROUTER_SIGNALS: tuple[str, ...] = (
    "scorer_top1_prob",
    "scorer_margin",
    "scorer_entropy",
    "n_steps",
    "n_agents",
)

CASCADE_ONLY_SIGNALS: tuple[str, ...] = (
    "cheap_matches_scorer_top1",
    "cheap_step_distance",
    "cheap_confidence",
    "cheap_abstained",
)

CASCADE_SIGNALS: tuple[str, ...] = (*PRE_ROUTER_SIGNALS, *CASCADE_ONLY_SIGNALS)


def softmax(scores: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over one run's step scores."""
    shifted = np.asarray(scores, dtype=np.float64) - np.max(scores)
    exponentiated = np.exp(shifted)
    total = exponentiated.sum()
    if total <= 0:  # pragma: no cover - only reachable with non-finite scores
        return np.full(len(shifted), 1.0 / len(shifted))
    return exponentiated / total


@dataclass(frozen=True)
class ScorerSignals:
    """The three ranking-shape signals for one run, plus its top-1 step."""

    run_id: str
    top1_step: int
    top1_prob: float
    margin: float
    entropy: float
    n_steps: int
    n_agents: int


def scorer_signals_for_run(
    run_id: str, steps: list[int], scores: np.ndarray, *, n_steps: int, n_agents: int
) -> ScorerSignals:
    """Softmax top-1 probability, top1-top2 margin and entropy for one run.

    A one-step run has no second place, so its margin is its whole probability mass (1.0) and its
    entropy is 0. Both are the right answers rather than edge cases: a ranking with one candidate
    is maximally confident.
    """
    probabilities = softmax(scores)
    order = np.argsort(probabilities)[::-1]
    top = int(order[0])
    top1 = float(probabilities[top])
    second = float(probabilities[int(order[1])]) if len(order) > 1 else 0.0
    entropy = float(-np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, None))))

    return ScorerSignals(
        run_id=run_id,
        top1_step=int(steps[top]),
        top1_prob=top1,
        margin=top1 - second,
        entropy=entropy,
        n_steps=n_steps,
        n_agents=n_agents,
    )


def scorer_signals(frame: pd.DataFrame, scores: np.ndarray) -> dict[str, ScorerSignals]:
    """One `ScorerSignals` per run, from a feature frame and the scorer's raw scores."""
    working = frame.copy()
    working["_score"] = np.asarray(scores, dtype=np.float64)

    out: dict[str, ScorerSignals] = {}
    for run_id, group in working.groupby("run_id", sort=False):
        ordered = group.sort_values("idx")
        n_agents = (
            int(ordered["n_agents"].iloc[0]) if "n_agents" in ordered.columns else 1
        )
        out[str(run_id)] = scorer_signals_for_run(
            str(run_id),
            [int(value) for value in ordered["idx"]],
            ordered["_score"].to_numpy(dtype=np.float64),
            n_steps=int(ordered["n_steps_run"].iloc[0]),
            n_agents=n_agents,
        )
    return out


@dataclass
class CheapAnswer:
    """What the cheap arm returned for one run, as the router sees it."""

    run_id: str
    step: int | None = None
    confidence: float = 0.0
    abstained: bool = False
    correct: bool = False


@dataclass
class SignalTable:
    """The router's design matrix: one row per run, every signal named."""

    frame: pd.DataFrame = field(default_factory=pd.DataFrame)

    def matrix(self, signals: tuple[str, ...]) -> np.ndarray:
        missing = [name for name in signals if name not in self.frame.columns]
        if missing:
            raise KeyError(f"signal table is missing {missing}")
        return self.frame[list(signals)].to_numpy(dtype=np.float64)

    @property
    def target(self) -> np.ndarray:
        """"Is the cheap answer step-exact correct" - the frozen target of 04 §3.4."""
        return self.frame["cheap_correct"].to_numpy(dtype=np.int64)


def build_signal_table(
    scorer: dict[str, ScorerSignals], cheap: dict[str, CheapAnswer]
) -> SignalTable:
    """Join the scorer signals to the cheap answers, one row per run present in both.

    An abstained or invalid cheap answer has no step, so `cheap_step_distance` cannot be a real
    distance. It is set to the run's own length — the largest distance possible in that run —
    rather than to 0 or to NaN: 0 would read as perfect agreement with the scorer, and NaN would
    have to be imputed by something. `cheap_abstained` is in the table anyway and 04 §3.3 says
    that signal forces escalation, so nothing rests on the fill value alone.
    """
    rows = []
    for run_id in sorted(set(scorer) & set(cheap)):
        signals = scorer[run_id]
        answer = cheap[run_id]
        has_step = answer.step is not None and not answer.abstained
        distance = (
            abs(int(answer.step) - signals.top1_step) if has_step else signals.n_steps
        )
        rows.append(
            {
                "run_id": run_id,
                "scorer_top1_prob": signals.top1_prob,
                "scorer_margin": signals.margin,
                "scorer_entropy": signals.entropy,
                "n_steps": float(signals.n_steps),
                "n_agents": float(signals.n_agents),
                "cheap_matches_scorer_top1": float(
                    has_step and int(answer.step) == signals.top1_step
                ),
                "cheap_step_distance": float(distance),
                "cheap_confidence": float(answer.confidence),
                "cheap_abstained": float(answer.abstained),
                "cheap_correct": int(answer.correct),
            }
        )
    return SignalTable(frame=pd.DataFrame(rows))
