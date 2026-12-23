"""Check the advisor's §4 claim with the FROZEN scorer and the exact filter the arms used. $0.

**The claim being checked** (`reports/scorer_shift_diagnosis.md` §4): the top-k filtered view hides
the guilty step from *both* LLM arms in roughly 38% of Test A runs — 62.4% visible, against 96.0%
on Who&When Pro validation. The advisor computed it with a 24-feature proxy scorer, because no
embedder was available, and asked for it to be re-checked against the frozen 44-feature model.

**Why it matters more than a diagnostic usually would.** A3 and A4 both answer from the filtered
view. If the guilty step is not in that view, *neither arm can be right*, so the ceiling on Test A
is set by the filter and not by either model — and the always-strong reference that the whole
non-inferiority comparison is measured against is capped the same way.

**This is not the proxy repeated.** It reads the **stored `step_scores`** the arms actually ran
against, applies the **frozen filter width** (DEC-067: `k = max(2, ceil(0.10 n))`) and the **frozen
kept-set rule** (`diagnose.view.filtered_indices`, DEC-011: step 1, the last step, each top-k step
and its ±1 neighbours). So it answers "what did the models actually see", not "what would a
re-ranked scorer have shown".

POST-HOC, EXPLORATORY, NOT PRE-REGISTERED. $0, no API call. Revises nothing.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

SETS = ("val", "routerfit", "testB", "testA")


def filter_width() -> tuple[float, int]:
    """DEC-067's ratio and floor, read from the freeze rather than restated."""
    import yaml

    frozen = yaml.safe_load((REPO / "configs" / "frozen.yaml").read_text(encoding="utf-8"))
    width = ((frozen or {}).get("settings") or {}).get("filter_width") or {}
    return float(width["ratio"]), int(width["floor"])


def main() -> int:
    from agentdoctor.baselines.run_baselines import load_runs_for_set
    from agentdoctor.data import db
    from agentdoctor.diagnose.trim import top_k_steps
    from agentdoctor.diagnose.view import filtered_indices

    ratio, floor = filter_width()
    print("=== is the guilty step even visible to the arms? ===")
    print(f"frozen filter width: k = max({floor}, ceil({ratio:g} * n_steps)); $0, no API call\n")
    header = (
        f"{'set':<12} {'n scoreable':>12} {'guilty visible':>15} "
        f"{'steps kept':>12} {'no scores':>10}"
    )
    print(header)

    for name in SETS:
        with db.open_db() as conn:
            runs = load_runs_for_set(conn, name)
            visible = kept_total = steps_total = scoreable = unscored = 0
            for run in runs:
                if run.label.step is None or not run.label.step_valid or not run.steps:
                    continue
                scoreable += 1
                k = max(floor, math.ceil(ratio * run.n_steps))
                top_k = top_k_steps(conn, run.run_id, k)
                if not top_k:
                    unscored += 1
                kept = filtered_indices(run, top_k)
                visible += int(run.label.step in set(kept))
                kept_total += len(kept)
                steps_total += len(run.steps)

        if not scoreable:
            print(f"{name:<12} {'—':>12} {'no labelled runs':>15}")
            continue
        print(
            f"{name:<12} {scoreable:>12} "
            f"{100.0 * visible / scoreable:>14.1f}% "
            f"{100.0 * kept_total / max(steps_total, 1):>11.1f}% "
            f"{unscored:>10}"
        )

    print(
        "\nIf 'guilty visible' is well below 100%, that share of runs is unanswerable by BOTH\n"
        "arms, so it caps the always-strong reference too, not just the cheap arm."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
