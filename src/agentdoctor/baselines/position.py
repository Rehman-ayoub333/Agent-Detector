"""B0 (position) and B0r (random) baselines — no LLM, $0 (04 §1 M4; task 9).

**B0** predicts the step at the most common *relative* position in the **train** split, mapped onto
each run's own length. Fitting on train only is the point: the position prior is learned data, so
fitting it on a test set would be tuning on test (DEC-002).

**B0r** picks a uniform random step, seed 42, averaged over 100 draws for the metric, so the
number is stable rather than one lucky draw.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from agentdoctor.schema import Run

N_BINS = 20  # relative-position bins; 20 gives 5%-wide bins
RANDOM_SEED = 42
N_RANDOM_DRAWS = 100


@dataclass
class PositionPrior:
    """The modal relative position learned from the train split."""

    relative_position: float
    n_train_runs: int
    histogram: dict[int, int]
    n_bins: int = N_BINS

    def predict_step(self, n_steps: int) -> int | None:
        """Map the prior onto a run of `n_steps`, clamped into 1..n."""
        if n_steps <= 0:
            return None
        step = int(round(self.relative_position * n_steps))
        return max(1, min(step, n_steps))


def fit_position_prior(runs: list[Run], *, n_bins: int = N_BINS) -> PositionPrior:
    """Learn the modal relative position of the labelled step.

    Relative position is `label.step / n_steps`, so it is comparable across run lengths. Runs
    without a scoreable step label contribute nothing (DEC-053).
    """
    histogram: Counter[int] = Counter()
    used = 0
    for run in runs:
        if not run.label.step_valid or run.label.step is None or run.n_steps <= 0:
            continue
        used += 1
        relative = run.label.step / run.n_steps
        bin_index = min(n_bins - 1, max(0, int(relative * n_bins)))
        histogram[bin_index] += 1

    if not histogram:
        # Nothing to learn from: fall back to the middle of the run and say so via n_train_runs=0.
        return PositionPrior(0.5, 0, {}, n_bins=n_bins)

    # Ties break towards the earlier bin, matching "the earliest decisive step" convention.
    best_bin = min(histogram.items(), key=lambda item: (-item[1], item[0]))[0]
    centre = (best_bin + 0.5) / n_bins
    return PositionPrior(centre, used, dict(sorted(histogram.items())), n_bins=n_bins)


def b0_predict(run: Run, prior: PositionPrior) -> tuple[int | None, str | None]:
    """B0: (step, agent). The agent is whoever owns the predicted step."""
    step = prior.predict_step(run.n_steps)
    if step is None:
        return None, None
    predicted = run.step_at(step)
    return step, (predicted.agent if predicted else None)


def b0r_predict(run: Run, rng: random.Random) -> tuple[int | None, str | None]:
    """B0r: a uniform random step, with the agent that owns it."""
    if run.n_steps <= 0:
        return None, None
    step = rng.randint(1, run.n_steps)
    predicted = run.step_at(step)
    return step, (predicted.agent if predicted else None)


def b0r_draws(
    runs: list[Run], *, n_draws: int = N_RANDOM_DRAWS, seed: int = RANDOM_SEED
) -> list[list[tuple[str, int | None, str | None]]]:
    """`n_draws` independent random predictions per run, deterministic for a given seed."""
    draws: list[list[tuple[str, int | None, str | None]]] = []
    for draw in range(n_draws):
        rng = random.Random(f"{seed}:{draw}")
        draws.append([(run.run_id, *b0r_predict(run, rng)) for run in runs])
    return draws
