"""Freeze the Test 3 router chosen on calibration, and tag it (DEC-099, TASK 4).

The third dataset's equivalent of `policy_freeze`, and it follows that module's hard-won ordering:
**commit the config block first, then tag that commit.** The earlier version of `policy_freeze`
tagged before committing, so the tag named the one state of the repository in which the frozen
value did not exist (found and fixed 22 Dec 2026). The same assertion is made here.

What gets frozen is the **choice**, not a new model: which of DEC-099's two candidates won, the
calibration figures it won on, and - for candidate (b) - the `tau'` the pre-registered grid
selected. After this block exists and the tag names it, and only then, the sealed test labels may
be opened.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import CONFIGS_DIR, REPO_ROOT

log = get_logger("data.third_freeze")

FROZEN_PATH = CONFIGS_DIR / "frozen.yaml"
GIT_TAG = "third-policy-freeze-v1"
GIT_AUTHOR_NAME = "Rehman Ayoub"
GIT_AUTHOR_EMAIL = "ranarehman333x@gmail.com"


class ThirdFreezeRefused(RuntimeError):
    """A precondition does not hold, so nothing was written and nothing was tagged."""


def _git(args: list[str], *, repo_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            "-c",
            f"user.name={GIT_AUTHOR_NAME}",
            "-c",
            f"user.email={GIT_AUTHOR_EMAIL}",
            *args,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )


def _block(routing: dict[str, Any], *, now: datetime) -> str:
    """The `third_policy:` block, written as TEXT.

    Appended as text and not round-tripped through a YAML dumper, for the same reason
    `policy freeze` does it: `configs/frozen.yaml` is mostly hand-written explanation, and a dumper
    would throw all of it away.
    """
    choice = routing["test3_choice"]
    winner = str(choice["winner"])
    candidate = choice[f"candidate_{winner}"]
    detail = candidate.get("detail") or {}
    rows = [
        "",
        "# THE TEST 3 ROUTER (DEC-099). Chosen on the 120 CALIBRATION runs of the third dataset,",
        "# by a rule and a tie-break written down before any of these numbers existed.",
        "# Do not edit.",
        "#",
        "# What this pins is a CHOICE, not a new model: which of DEC-099's two candidates won, the",
        "# calibration figures it won on, and - for candidate (b) - the tau' the pre-registered",
        "# grid selected. The 280 test labels may be opened only once this block exists and the",
        f"# tag {GIT_TAG} names the commit that holds it.",
        "#",
        "# DEC-099 is explicit that if Test 3 fails there is no second attempt. That is why this",
        "# block records the losing candidate's figure too: a later reader can then see that",
        "# the rule was applied, rather than that the winner was picked.",
        "third_policy:",
        f"  freeze_id: {GIT_TAG}",
        f"  frozen_at: {now.strftime('%Y-%m-%d')}",
        "  decision: DEC-099",
        f"  git_tag: {GIT_TAG}",
        "  fitted_on: third_cal",
        "  chosen: " + f"candidate_{winner}",
        f"  why: >-\n    {choice['why']}",
        "  candidates:",
    ]
    for key in ("candidate_a", "candidate_b"):
        row = choice[key]
        rows += [
            f"    {key}:",
            f"      name: {json.dumps(str(row['name']))}",
            f"      escalation_rate: {float(row['rate']):.4f}",
            f"      delta: {float(row['delta']):.6f}",
            f"      delta_ci: [{float(row['delta_low']):.6f}, {float(row['delta_high']):.6f}]",
            f"      cost_per_run_usd: {float(row['cost_per_run']):.8f}",
            f"      accuracy_on_calibration: {float(row['accuracy']):.4f}",
        ]
    rows += [
        "  chosen_detail:",
        f"    fitted_parameters: {int(detail.get('fitted_parameters', -1))}",
    ]
    if "tau_prime" in detail:
        rows.append(f"    tau_prime: {float(detail['tau_prime']):.4f}")
        rows.append(f"    target: {json.dumps(str(detail.get('target', '')))}")
        rows.append(f"    grouped_cv: {bool(detail.get('grouped_cv', False))}")
        rows.append(f"    out_of_fold: {bool(detail.get('out_of_fold', False))}")
    rows += [
        "  # The second cheap model is charged on EVERY run, escalated or not: a disagreement",
        "  # needs both answers (DEC-099).",
        f"  second_model_usd_per_run: {float(choice.get('haiku_usd_per_run') or 0.0):.8f}",
        "",
    ]
    return "\n".join(rows)


def freeze_third_policy(
    routing: dict[str, Any],
    *,
    now: datetime | None = None,
    frozen_path: Path | None = None,
    repo_root: Path | None = None,
    tag: bool = True,
) -> str:
    """Write the block, commit it, then tag that commit. Refuses if a precondition fails."""
    now = datetime.now(UTC) if now is None else now
    path = FROZEN_PATH if frozen_path is None else frozen_path
    root = REPO_ROOT if repo_root is None else repo_root

    if "test3_choice" not in routing:
        raise ThirdFreezeRefused(
            "the routing payload has no `test3_choice`; run "
            "`scripts/third_results.py --phase routing --write` first"
        )
    text = path.read_text(encoding="utf-8")
    if "\nthird_policy:" in text:
        raise ThirdFreezeRefused(
            f"{path} already holds a `third_policy:` block. A router is frozen once; restore the "
            f"tagged version or write a new decision."
        )
    if tag:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        blocking = [
            line
            for line in dirty.splitlines()
            if line.strip() and "Claude outputs" not in line
        ]
        if blocking:
            raise ThirdFreezeRefused(
                f"the working tree has {len(blocking)} modified path(s); the tag has to name "
                "exactly the code the choice was computed with. Commit or stash first."
            )

    block = _block(routing, now=now)
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(block)
    log.info("third-policy freeze written to %s", path, extra={"event": "third_freeze_written"})

    if not tag:
        return block

    winner = str(routing["test3_choice"]["winner"])
    summary = f"Test 3 router frozen: candidate ({winner}) on third_cal (DEC-099)"
    relative = path.relative_to(root).as_posix()
    try:
        _git(["add", "--", relative], repo_root=root)
        _git(
            ["commit", "-m", f"chore(freeze): {summary}", "--only", "--", relative],
            repo_root=root,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ThirdFreezeRefused(
            f"the block was written to {path} but could not be committed, so nothing was tagged: "
            f"{exc}. Commit it by hand, then tag that commit as {GIT_TAG}."
        ) from exc
    commit = _git(["rev-parse", "HEAD"], repo_root=root).stdout.strip()

    try:
        _git(["tag", "-a", GIT_TAG, "-m", f"{summary}; commit {commit[:12]}"], repo_root=root)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ThirdFreezeRefused(
            f"the block was committed as {commit[:12]} but tagging failed: {exc}. Tag that commit "
            f"as {GIT_TAG} by hand; nothing needs rewriting."
        ) from exc
    tagged = _git(["rev-list", "-n", "1", GIT_TAG], repo_root=root).stdout.strip()
    if tagged != commit:  # pragma: no cover - the bug this ordering exists to prevent
        raise ThirdFreezeRefused(
            f"{GIT_TAG} names {tagged[:12]} but the block was committed as {commit[:12]}; the tag "
            "does not name the frozen config"
        )
    log.info(
        "tagged %s at %s", GIT_TAG, commit[:12], extra={"event": "third_freeze_tagged"}
    )
    return block
