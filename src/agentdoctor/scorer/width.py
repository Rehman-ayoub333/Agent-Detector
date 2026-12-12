"""The filter width `k` (DEC-067).

`k` used to be the constant 2. That was never a decision — it was a *measurement*: the smallest k
reaching the recall target on the WWP validation set, whose step-count median is 6
(`reports/scorer_v1.md`). The S3 shift check showed what that costs out of domain: Who&When
Hand-Crafted has a median of 32 steps and a p90 of 123, so a fixed k = 2 keeps **8.3%** of such a
trace against **38.2%** on validation — the width was tuned on traces an order of magnitude
shorter than the ones it is used on.

So the width becomes relative, with a floor that preserves today's behaviour on short traces:

    k = max(2, ceil(0.10 * n_steps))

`0.10` is S2's measured answer: the smallest relative window that holds recall (94.7%).
"""

from __future__ import annotations

import math

K_RATIO = 0.10  # S2: the smallest relative window that holds recall
K_FLOOR = 2  # keeps short traces identical to the old fixed width


def relative_k(n_steps: int, *, ratio: float = K_RATIO, floor: int = K_FLOOR) -> int:
    """`k` for a trace of `n_steps` steps, never below `floor` and never above `n_steps`."""
    if n_steps <= 0:
        return 0
    return min(n_steps, max(floor, math.ceil(ratio * n_steps)))
