"""Open the sealed test labels — once, with preconditions checked mechanically (DEC-099).

This is the third dataset's equivalent of DEC-084, and it is deliberately a command rather than a
line in a script: opening a test set is an event that should appear in a terminal, in a log and in
git history, not something that happens as a side effect of running an analysis.

**The six preconditions, every one of them checked and not asserted:**

1. **Every test input is present.** A3 and A4 both have a stored prediction for all 280 test runs.
   An incomplete input is the one case where DEC-099 says *do not open* — a partial test set
   invites the question "would the missing ones have changed it", which no later work can answer.
2. **The Test 3 router is frozen**: `configs/frozen.yaml` carries a `third_policy:` block, so
   the rule was fixed before the labels could influence it.
3. **The git tag names it**, checked separately from the block so a half-finished freeze - block
   written, tag missing - is reported as the specific thing it is.
4. **The working tree is clean**, so the commit the tag names is the code that produced the
   freeze.
5. **The seal verifies** against the sha256 committed when it was sealed.
6. **The labels are not already in the database.** A test set is opened once.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agentdoctor.data import db, third_split
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import CONFIGS_DIR

log = get_logger("data.third_open")

THIRD_POLICY_TAG = "third-policy-freeze-v1"
EXPECTED_TEST_RUNS = 280
REQUIRED_SYSTEMS = ("A3", "A4")


class OpeningRefused(RuntimeError):
    """A precondition for opening the sealed labels does not hold."""


@dataclass
class Preconditions:
    """What the gate found."""

    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, ok, detail))

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)

    def describe(self) -> str:
        lines = []
        for name, ok, detail in self.checks:
            lines.append(f"  [{'OK ' if ok else 'NO '}] {name}: {detail}")
        return "\n".join(lines)


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False, cwd=CONFIGS_DIR.parent
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def check_preconditions(*, db_path: Path | None = None, require_tag: bool = True) -> Preconditions:
    """Check all six. Computes nothing from a label and spends nothing."""
    import yaml

    checks = Preconditions()

    # 1. every test input present
    with db.open_db(db_path) as conn:
        counts = {}
        for system in REQUIRED_SYSTEMS:
            rows = conn.execute(
                "SELECT COUNT(DISTINCT p.run_id) FROM predictions p JOIN runs r USING (run_id) "
                "WHERE p.system = ? AND r.split = ?",
                (system, third_split.TEST_SPLIT),
            ).fetchone()[0]
            counts[system] = int(rows)
        complete = all(n == EXPECTED_TEST_RUNS for n in counts.values())
        checks.add(
            "every test input present",
            complete,
            ", ".join(f"{s} {n}/{EXPECTED_TEST_RUNS}" for s, n in counts.items()),
        )

        # 5. not already opened
        already = conn.execute(
            "SELECT COUNT(*) FROM runs r JOIN labels l USING (run_id) "
            "WHERE r.split = ? AND l.step IS NOT NULL",
            (third_split.TEST_SPLIT,),
        ).fetchone()[0]
        checks.add(
            "not already opened",
            int(already) == 0,
            f"{already} test run(s) already carry a label in the database",
        )

    # 2. the Test 3 router is frozen and tagged
    frozen = yaml.safe_load((CONFIGS_DIR / "frozen.yaml").read_text(encoding="utf-8")) or {}
    block = frozen.get("third_policy") or {}
    tag = _git("tag", "--list", THIRD_POLICY_TAG)
    checks.add(
        "Test 3 router frozen in configs/frozen.yaml",
        bool(block.get("chosen")),
        f"third_policy.chosen = {block.get('chosen')!r}",
    )
    checks.add(
        f"git tag {THIRD_POLICY_TAG} exists",
        bool(tag) or not require_tag,
        tag or "(absent)",
    )

    # 3. clean working tree
    dirty = _git("status", "--porcelain")
    dirty_lines = [
        line for line in dirty.splitlines() if line.strip() and "Claude outputs" not in line
    ]
    checks.add(
        "working tree clean",
        not dirty_lines,
        f"{len(dirty_lines)} modified path(s)" if dirty_lines else "clean",
    )

    # 4. the seal verifies
    try:
        receipt = third_split.verify_seal()
        checks.add("seal verifies", True, f"sha256 {str(receipt['sha256'])[:16]}...")
    except third_split.SealBroken as error:
        checks.add("seal verifies", False, str(error))

    return checks


def open_test_labels(*, db_path: Path | None = None, require_tag: bool = True) -> int:
    """Write the sealed labels into the database. Raises unless every precondition holds."""
    checks = check_preconditions(db_path=db_path, require_tag=require_tag)
    print("=== PRECONDITIONS FOR OPENING THE SEALED TEST LABELS (DEC-099) ===")
    print(checks.describe())
    if not checks.ok:
        raise OpeningRefused(
            "at least one precondition does not hold; the sealed labels stay sealed. "
            "DEC-099: if inputs are missing, do not open them."
        )

    labels = third_split.read_sealed_labels()
    opened_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _git("rev-parse", "HEAD")
    with db.open_db(db_path) as conn:
        for run_id, step in labels.items():
            conn.execute(
                "UPDATE labels SET step = ?, step_valid = ?, reason = ? WHERE run_id = ?",
                (
                    step,
                    1 if step is not None else 0,
                    None if step is not None else "source label did not resolve to a step",
                    run_id,
                ),
            )
            conn.execute(
                "UPDATE runs SET label_route = ? WHERE run_id = ?",
                (f"opened {opened_at} at {commit[:12]}", run_id),
            )
        conn.commit()
        written = conn.execute(
            "SELECT COUNT(*) FROM runs r JOIN labels l USING (run_id) "
            "WHERE r.split = ? AND l.step IS NOT NULL",
            (third_split.TEST_SPLIT,),
        ).fetchone()[0]

    log.info(
        "opened %d sealed test labels at %s",
        written,
        commit[:12],
        extra={"event": "third_labels_opened", "commit": commit},
    )
    print(
        f"\n*** OPENED: {written} of {len(labels)} test labels written at {opened_at}, "
        f"commit {commit[:12]}. A test set is opened once. ***"
    )
    return int(written)
