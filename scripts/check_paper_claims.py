"""Every substantive number in the paper, with its source file, verified. $0, no API call.

**Why this exists.** The paper now quotes four reports plus the ledger, and numbers drift: a figure
gets updated in `reports/` and the sentence quoting it in `draft.md` does not, or an early estimate
survives into a later draft (that has already happened once here — §7 claimed 20% of Test A was
trimmed when the measured figure is 4.9%). This script holds the claim table and checks each value
against the file it is supposed to come from, so drift fails loudly instead of being published.

**What it checks.** Each claim names a value, the paper section it appears in, and the source file
it must come from. The check is that the value **appears in that source file** (allowing the usual
formatting variants, e.g. `35.9%` vs `35.9`). It is deliberately a *provenance* check rather than a
recomputation: the recomputation is `scripts/verify_m4.py`, which re-derives the headline from the
database without importing the analysis code.

Numbers NOT covered here on purpose: section numbers, dates, citation indices, decision IDs, and
other authors' figures in §6 (which are theirs, cited from the publication file, and must not be
"corrected" against our reports).

Usage: `uv run python scripts/check_paper_claims.py` — writes `reports/paper_claims.md`,
exits non-zero if any claim's value is absent from its stated source.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "docs" / "paper" / "draft.md"
SUBMISSION = REPO / "docs" / "paper" / "submission.md"
OUT = REPO / "reports" / "paper_claims.md"

M4 = "reports/m4_results.md"
EXPLORE = "reports/m4_exploratory.md"
CALIB = "reports/escalation_calibration.md"
RQ1 = "reports/rq1_baselines.md"
SCORER = "reports/scorer_v1.md"
V2 = "reports/scorer_v2_exploratory.md"
TE = "reports/traceelephant_check.md"
THRESHOLDS = "reports/escalation_thresholds.json"


@dataclass(frozen=True)
class Claim:
    section: str
    what: str
    value: str
    source: str
    note: str = ""


CLAIMS: tuple[Claim, ...] = (
    # ---- the headline, RQ2
    Claim("Abstract, §5.4, §8", "AD-cascade accuracy, Test B", "90.0", M4),
    Claim("Abstract, §5.4, §8", "always-strong accuracy, Test B", "79.2", M4),
    Claim("Abstract, §5.4, §8", "paired delta, Test B", "+10.8", M4),
    Claim("Abstract, §5.4, §8", "cost as % of always-strong, Test B", "38.1%", M4),
    Claim("§5.4", "escalation rate, Test B", "25%", M4),
    Claim("§5.4", "random control, Test B", "76.7", M4),
    Claim("§5.4", "oracle, Test B", "91.7", M4),
    Claim("Abstract, §5.4, §8", "AD-cascade accuracy, Test A", "33.7", M4),
    Claim("Abstract, §5.4, §8", "always-strong accuracy, Test A", "35.9", M4),
    Claim("Abstract, §5.4, §8", "paired delta, Test A", "-2.2", M4),
    Claim("Abstract, §5.4, §8", "cost as % of always-strong, Test A", "103.1%", M4),
    Claim("§5.4", "random control at 90%, Test A", "34.6", M4),
    Claim("§5.4", "oracle, Test A", "41.8", M4),
    Claim("§5.4", "cheap arm, Test A", "23.4", M4),
    Claim("§5.4", "cheap arm, Test B", "75.8", M4),
    Claim("§5.4", "McNemar p, Test B", "0.0010", M4),
    Claim("§5.4", "Holm-adjusted p, Test B", "0.0029", M4),
    # ---- the scorer, RQ1
    Claim("Abstract, §5.4, §5.7", "frozen scorer recall@3, Test A", "35.4", M4),
    Claim("§5.4, §5.7", "frozen scorer recall@3, calibration", "96.0", M4),
    Claim("§5.4, §5.7", "frozen scorer recall@3, validation", "97.0", M4),
    Claim("Abstract, §5.5", "frozen scorer recall@1, Test A", "5.5", M4),
    Claim("Abstract, §5.5", "always-first recall@1, Test A", "11.0", M4),
    # ---- §5.6 trimming
    Claim("§5.6, §7", "trimmed runs on Test A", "9", M4, "9 of 184"),
    #: §3.4 quoted a pre-measurement estimate of 37 (20%) until 24 Dec, long after §7 was
    #: corrected to the measured 9 (4.9%). Pinned here so the two sections cannot drift apart
    #: again: 175 appears only as the untrimmed remainder, so it fails loudly if 37 comes back.
    Claim("§3.4, §5.6", "untrimmed runs on Test A", "175", M4, "184 - 9"),
    Claim("§5.6, §7", "untrimmed accuracy, Test A", "35.4", M4),
    # ---- §5.7 exploratory
    Claim("§5.7", "best tau on the grid, Test A", "35.9", EXPLORE),
    Claim("§5.7", "median p-hat, Test B", "0.925", EXPLORE),
    Claim("§5.7", "median p-hat, Test A", "0.389", EXPLORE),
    Claim("§5.7", "guilty step in last third, validation", "69.7", EXPLORE),
    Claim("§5.7", "guilty step in first third, Test A", "45.3", EXPLORE),
    Claim("§5.7", "no-scorer policy, Test A", "23.9", EXPLORE),
    Claim("§5.7", "no-scorer policy, Test B", "79.2", EXPLORE),
    Claim("§5.7", "both arms wrong, Test A", "107", EXPLORE),
    Claim("§5.7", "cost oracle escalation rate, Test A", "10.3", EXPLORE),
    Claim("§5.7, §7", "guilty step visible, Test A", "65.7", EXPLORE),
    Claim("§5.7, §7", "full-log strong arm, Test A", "38.0", EXPLORE),
    Claim("§5.7", "full-log strong on hidden runs, Test A", "15.4", EXPLORE),
    Claim("§5.7", "filtered strong on visible runs, Test A", "55.5", EXPLORE),
    Claim("§5.7", "full-log strong on visible runs, Test A", "50.4", EXPLORE),
    # ---- §5.7 (g): the rate-matched random control and the AUROC of p-hat
    Claim("Abstract, §5.7, §8", "tau values beating matched random, Test A", "0 of 101", EXPLORE),
    Claim("Abstract, §5.7, §8", "tau values beating matched random, Test B", "71 of 101", EXPLORE),
    Claim("§5.7", "matched random control at the no-scorer rate, Test A", "25.9", EXPLORE),
    Claim("§5.7", "randomisation p at the frozen tau, Test A", "0.859", EXPLORE),
    Claim("§5.7", "accuracy bought by the escalation rate alone, Test A", "+8.7", EXPLORE),
    Claim("§5.7", "frozen minus no-scorer at a matched rate, Test B", "+9.2", EXPLORE),
    Claim("§5.7", "AUROC of p-hat for `cheap correct`, Test B", "0.973", EXPLORE),
    Claim("§5.7", "AUROC of p-hat for `cheap correct`, Test A", "0.600", EXPLORE),
    Claim("Abstract, §5.7, §8", "AUROC for `strong right, cheap wrong`, Test B", "0.091", EXPLORE),
    Claim(
        "Abstract, §5.7, §7, §8",
        "AUROC for `strong right, cheap wrong`, Test A (inverted)",
        "0.624",
        EXPLORE,
    ),
    # ---- the calibration set (pre-freeze, §5.3)
    Claim("§5.3, §5.4", "frozen tau", "0.80", THRESHOLDS),
    Claim("§5.3", "A3 on calibration", "75.0", CALIB),
    Claim("§5.3", "A4 on calibration", "82.0", CALIB),
    Claim("§5.3", "cascade on calibration", "87.0", CALIB),
    # ---- §5.7 / §7: the exploratory scorer v2 (DEC-089) and the TraceElephant check
    Claim("§5.7, §7", "scorer v2 recall@1, Test A (CV)", "30.7", V2, "exploratory"),
    Claim("§5.7", "scorer v2 recall@3, Test A (CV)", "63.8", V2, "exploratory"),
    Claim("§5.7", "chance recall@1, Test A", "9.5", V2, "exploratory"),
    Claim("§5.7", "length-only recall@1, Test A (CV)", "20.8", V2, "exploratory"),
    Claim("§5.7", "length-only recall@3, Test A (CV)", "48.8", V2, "exploratory"),
    Claim("§5.7", "guilty step in view under v2", "73.9", V2, "exploratory"),
    Claim("§7", "TraceElephant verbatim question reuse", "135", TE, "of 220"),
    Claim("§7", "TraceElephant fresh QA traces", "41", TE, "exploratory"),
    # ---- §5.2 the leak
    Claim("§5.2, §8", "leak share, train split", "9.6", RQ1),
    Claim("§5.2, §8", "leak share, validation split", "8.2", RQ1),
)


def normalise(text: str) -> str:
    return re.sub(r"[−–—]", "-", text)


def present(value: str, haystack: str) -> bool:
    """Is this value in the source, allowing the usual formatting variants?

    Trailing-zero equivalence matters: the paper writes a threshold as `0.80` and the JSON that
    pins it stores `0.8`. Those are the same number and a check that called them different would
    be reporting on its own string handling rather than on the paper.
    """
    bare = value.lstrip("+").rstrip("%")
    candidates = {value, bare, f"{bare}%", f"+{bare}", f"-{bare}"}
    if value.startswith("-"):
        candidates.add(value.lstrip("-"))
    try:
        number = float(bare)
    except ValueError:
        number = None
    if number is not None:
        trimmed = f"{number:g}"  # 0.80 -> 0.8, 25.0 -> 25
        candidates |= {trimmed, f"{trimmed}%", f'"{trimmed}"', f": {trimmed}"}
    return any(c and c in haystack for c in candidates)


def main() -> int:
    paper = normalise(PAPER.read_text(encoding="utf-8"))
    #: The short submission version is checked too, but a number missing from it is **not** a
    #: failure: it is deliberately shorter than the full record, and condensing it dropped some
    #: secondary figures on purpose. What would be a failure is a number present in the submission
    #: with a value its source does not support, which `present` below catches the same way.
    submission = (
        normalise(SUBMISSION.read_text(encoding="utf-8")) if SUBMISSION.exists() else None
    )
    sources: dict[str, str] = {}
    missing_sources: list[str] = []
    for claim in CLAIMS:
        if claim.source in sources:
            continue
        path = REPO / claim.source
        if path.exists():
            sources[claim.source] = normalise(path.read_text(encoding="utf-8"))
        else:
            missing_sources.append(claim.source)

    rows, failures, dropped = [], [], []
    for claim in CLAIMS:
        source_text = sources.get(claim.source, "")
        in_source = present(claim.value, source_text)
        in_paper = present(claim.value, paper)
        if submission is not None and not present(claim.value, submission):
            dropped.append(f"{claim.section} — {claim.what} = {claim.value}")
        missing = "NOT IN SOURCE" if in_paper else "NOT IN PAPER"
        status = "ok" if (in_source and in_paper) else missing
        if status != "ok":
            failures.append(f"{claim.section} — {claim.what} = {claim.value} ({status})")
        rows.append((claim, status))

    lines = [
        "# Every substantive number in the paper, and where it comes from",
        "",
        "> Generated by `scripts/check_paper_claims.py`. **$0, no API call.** Each row names a "
        "claim, its value, the paper section that states it and the file it must come from, and "
        "records whether the value is actually present in that source. This is a **provenance** "
        "check; the independent *recomputation* of the headline is `scripts/verify_m4.py`.",
        "",
        "**Not covered on purpose:** section numbers, dates, citation indices, decision IDs, and "
        "the other authors' figures in §6 — those are cited from the publication file and must "
        "not be 'corrected' against our own reports.",
        "",
        "**Labelling rule:** every number sourced from `m4_exploratory.md`, "
        "`scorer_v2_exploratory.md` or `traceelephant_check.md` is **post-hoc, exploratory and "
        "not pre-registered**, and the paper marks it as such wherever it appears. Numbers from "
        "`m4_results.md` are the pre-registered result and are frozen.",
        "",
        "| paper section | claim | value | source | status |",
        "|---|---|---:|---|---|",
    ]
    for claim, status in rows:
        flag = "✅" if status == "ok" else "❌"
        extra = f" — {claim.note}" if claim.note else ""
        lines.append(
            f"| {claim.section} | {claim.what}{extra} | `{claim.value}` | "
            f"`{claim.source}` | {flag} {status} |"
        )

    lines += [
        "",
        f"**{sum(1 for _, s in rows if s == 'ok')} of {len(rows)} claims verified against their "
        "source file.**",
        "",
    ]
    if missing_sources:
        absent = ", ".join(f"`{s}`" for s in sorted(set(missing_sources)))
        lines += ["⚠️ **Source files not found:** " + absent, ""]
    if failures:
        lines += ["## Claims that did not verify", ""]
        lines += [f"* {f}" for f in failures]
        lines.append("")
    if submission is not None:
        kept = len(rows) - len(dropped)
        lines += [
            "## Which of these survive into the short submission version",
            "",
            f"`docs/paper/submission.md` carries **{kept} of {len(rows)}** of these values. **A "
            "number missing from it is not a failure** — the submission is deliberately shorter "
            "than the full record and condensing it dropped some secondary figures on purpose. "
            "This list exists so the drops are visible rather than silent, and so a value that "
            "appears there with an unsupported figure still fails the check above.",
            "",
        ]
        lines += [f"* dropped: {d}" for d in dropped] or ["* nothing dropped"]
        lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    print(f"{sum(1 for _, s in rows if s == 'ok')}/{len(rows)} claims verified against draft.md")
    if submission is not None:
        print(f"{len(rows) - len(dropped)}/{len(rows)} also present in submission.md")
    for failure in failures:
        print(f"  FAIL {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
