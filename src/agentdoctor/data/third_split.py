"""Grouping, splitting and SEALING for the third dataset (DEC-099).

Three jobs, in order:

1. **Group runs by the real underlying task.** Every one of the 400 tau2-bench trajectories has a
   *distinct* `task_description` and a *distinct* uuid, so neither field groups anything on its
   own: grouping on either would give 400 groups of one, which is the same as not grouping. What
   does group them is **near-duplicate task descriptions within a domain** - tau2-bench re-samples
   the same underlying scenario with different personas and parameters. Measured at the project's
   existing cosine cut of **0.90** (DEC-097) with single linkage inside a domain, the 400 runs fall
   into **232 groups** (174 singletons, largest 11). At 0.80 the clustering collapses into one
   65-member blob, so 0.90 is comfortably above the point where this stops meaning anything.

2. **Split by group, fixed seed, no task in both.** Groups are the unit, so a scenario cannot
   appear in calibration and in test.

3. **Seal the test labels.** See `seal_test_labels`.

**Why single linkage and not something cleverer:** the only property required of the grouping is
that two runs of the same underlying scenario land in the same group. Single linkage is the
clustering that over-merges rather than under-merges, which is the safe direction for a leakage
guard: a group that is too big costs a little statistical power, a group that is too small leaks.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from agentdoctor.data.overlap import cosine_matrix, embed
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import DATA_DIR, SPLITS_DIR

log = get_logger("data.third_split")

#: DEC-097 already fixed 0.90 as this project's "same question" cut. Reused rather than re-chosen,
#: so the threshold cannot be read as having been picked to produce a convenient split.
GROUP_COSINE = 0.90

#: DEC-099. Not a tuned number: 42 is the seed every other split in this project uses.
SPLIT_SEED = 42

#: DEC-099's target sizes. `split_by_group` lands as close to this as whole groups allow and
#: reports the actual figure; it never drops a run to hit the target exactly.
TARGET_CALIBRATION = 120

CAL_SPLIT = "third_cal"
TEST_SPLIT = "third_test"

#: Git-ignored (`data/exports/` is in `.gitignore`); only the sha256 of this file is committed.
SEALED_DIR = DATA_DIR / "exports" / "sealed"
SEALED_LABELS_PATH = SEALED_DIR / "third_test_labels.json"
SEAL_RECEIPT_PATH = SPLITS_DIR / "third_test_labels.seal.json"


class SealBroken(RuntimeError):
    """The sealed test labels do not match the receipt committed when they were sealed."""


@dataclass
class GroupResult:
    """The grouping, as group id -> run ids."""

    cosine: float
    groups: dict[str, list[str]] = field(default_factory=dict)

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def size_histogram(self) -> dict[int, int]:
        histogram: dict[int, int] = {}
        for members in self.groups.values():
            histogram[len(members)] = histogram.get(len(members), 0) + 1
        return dict(sorted(histogram.items()))

    def group_of(self) -> dict[str, str]:
        return {run_id: group for group, members in self.groups.items() for run_id in members}


@dataclass
class ThirdSplitResult:
    """Which runs went to calibration and which to test."""

    seed: int
    target_calibration: int
    calibration: list[str] = field(default_factory=list)
    test: list[str] = field(default_factory=list)
    calibration_groups: list[str] = field(default_factory=list)
    test_groups: list[str] = field(default_factory=list)

    @property
    def n_calibration(self) -> int:
        return len(self.calibration)

    @property
    def n_test(self) -> int:
        return len(self.test)


def group_runs(
    run_ids: list[str],
    texts: list[str],
    domains: list[str],
    *,
    cosine: float = GROUP_COSINE,
    embedder=embed,
) -> GroupResult:
    """Single-linkage clusters of near-duplicate task descriptions, within a domain.

    The group id is `tau2:<domain>:<sha1-12 of its sorted member ids>`, so it is stable across runs
    of this function and carries no ordinal that would change if the input order changed.
    """
    if not run_ids:
        return GroupResult(cosine=cosine)
    if not (len(run_ids) == len(texts) == len(domains)):
        raise ValueError("run_ids, texts and domains must be the same length")

    vectors = np.asarray(embedder(texts), dtype=np.float32)
    similarity = cosine_matrix(vectors, vectors)
    np.fill_diagonal(similarity, 0.0)
    same_domain = np.equal.outer(np.array(domains, dtype=object), np.array(domains, dtype=object))
    adjacency = (similarity >= cosine) & same_domain

    seen: set[int] = set()
    result = GroupResult(cosine=cosine)
    for start in range(len(run_ids)):
        if start in seen:
            continue
        stack, component = [start], []
        seen.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in np.nonzero(adjacency[node])[0]:
                neighbour = int(neighbour)
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        members = sorted(run_ids[i] for i in component)
        digest = hashlib.sha1("\n".join(members).encode("utf-8")).hexdigest()[:12]
        result.groups[f"tau2:{domains[start]}:{digest}"] = members

    log.info(
        "grouped %d runs into %d groups at cosine %.2f",
        len(run_ids),
        result.n_groups,
        cosine,
        extra={"event": "third_grouped"},
    )
    return result


def split_by_group(
    grouping: GroupResult,
    *,
    seed: int = SPLIT_SEED,
    target_calibration: int = TARGET_CALIBRATION,
) -> ThirdSplitResult:
    """Assign whole groups to calibration until the target is reached; the rest are test.

    Groups are shuffled with a fixed seed and then taken in that order, which is why the result is
    reproducible but not sorted by size: taking the smallest groups first would make calibration a
    set of singletons and test the set of every re-sampled scenario, and the two splits would then
    differ systematically in something other than chance.

    The last group is taken only if it does not overshoot the target by more than it undershoots,
    so the final size is the closest whole-group figure to `target_calibration` rather than the
    first one past it.
    """
    order = sorted(grouping.groups)
    random.Random(seed).shuffle(order)

    result = ThirdSplitResult(seed=seed, target_calibration=target_calibration)
    taken = 0
    for group in order:
        members = grouping.groups[group]
        if taken >= target_calibration:
            result.test_groups.append(group)
            result.test.extend(members)
            continue
        overshoot = abs(taken + len(members) - target_calibration)
        undershoot = abs(taken - target_calibration)
        if overshoot > undershoot:
            result.test_groups.append(group)
            result.test.extend(members)
            continue
        result.calibration_groups.append(group)
        result.calibration.extend(members)
        taken += len(members)

    result.calibration.sort()
    result.test.sort()
    overlap = set(result.calibration) & set(result.test)
    if overlap:  # pragma: no cover - impossible by construction, asserted anyway
        raise RuntimeError(f"{len(overlap)} run(s) landed in both splits: {sorted(overlap)[:5]}")
    shared_groups = set(result.calibration_groups) & set(result.test_groups)
    if shared_groups:  # pragma: no cover
        raise RuntimeError(f"group(s) in both splits: {sorted(shared_groups)[:5]}")

    log.info(
        "split %d calibration / %d test over %d + %d groups",
        result.n_calibration,
        result.n_test,
        len(result.calibration_groups),
        len(result.test_groups),
        extra={"event": "third_split"},
    )
    return result


# --------------------------------------------------------------------------- sealing


def write_lf(path: Path, text: str) -> None:
    """Write `text` with the newlines it already has.

    `Path.write_text` lets Windows rewrite every `\\n` as `\\r\\n`, which (a) makes the bytes on
    disk differ from the string that was hashed and (b) conflicts with `.gitattributes`, which
    pins the whole repository to LF precisely so hashes match on every machine. `splits.py` has
    done it this way since Milestone 1; this is the same thing, not a new idea.
    """
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _repo_relative(path: Path) -> str:
    """Path as written in the receipt: repo-relative and posix, so it reads the same everywhere."""
    from agentdoctor.paths import REPO_ROOT

    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def seal_test_labels(
    labels: dict[str, int | None],
    *,
    sealed_path: Path | None = None,
    receipt_path: Path | None = None,
) -> dict[str, object]:
    """Write the test labels to a git-ignored file and commit only its hash (DEC-099).

    **How Test A and Test B were sealed, and what is different here.** Those two were sealed
    *procedurally*: the labels sat in the database from Milestone 1, and DEC-060 forbade computing
    any metric on them until the policy was frozen and all twelve analysis inputs existed; DEC-084
    is the dated record of the single opening. The gate was a rule plus two machine checks
    (`analysis --dry` and `policy check`), not a lock.

    This seal keeps all of that - the same dated decision, the same "inputs complete first", the
    same opened-once-and-recorded - and adds one thing that costs nothing: the test labels are
    **not loaded into the database at all** until the opening. They live in a git-ignored file whose
    sha256 is committed in `receipt_path`, so the claim "nothing read these before the freeze" is
    checkable from git history rather than taken on trust, and an accidental wide query cannot
    reach them because the rows do not exist. The 17 Dec DEC-060 deviation happened exactly that
    way - a query scoped wider than its writer - which is the reason for the extra step.

    Returns the receipt. A `None` value means the source label did not resolve to a step of its
    run, and is sealed as `None` so the opening cannot be confused by a silently absent key.
    """
    sealed_path = SEALED_LABELS_PATH if sealed_path is None else sealed_path
    receipt_path = SEAL_RECEIPT_PATH if receipt_path is None else receipt_path

    payload = (
        json.dumps(
            {"run_ids": sorted(labels), "labels": {k: labels[k] for k in sorted(labels)}},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    sealed_path.parent.mkdir(parents=True, exist_ok=True)
    # `newline=""` keeps the LF we built. Without it Windows rewrites every newline as CRLF, the
    # bytes on disk stop matching the string we hashed, and **the seal can never verify** - which
    # is exactly what happened the first time this was written, and what `.gitattributes` has
    # warned about since Milestone 1.
    write_lf(sealed_path, payload)

    receipt = {
        "schema_version": 1,
        "decision": "DEC-099",
        "sealed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed_path": _repo_relative(sealed_path),
        "n_run_ids": len(labels),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "bytes": len(payload.encode("utf-8")),
        "note": (
            "The labels themselves are NOT in this file and NOT in the repository. This is the "
            "hash of the sealed file, committed before any test-set metric existed, so that the "
            "file opened later can be shown to be the file sealed here."
        ),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    write_lf(receipt_path, json.dumps(receipt, indent=2) + "\n")
    log.info(
        "sealed %d test labels", len(labels), extra={"event": "third_sealed"}
    )
    return receipt


def verify_seal(
    *, sealed_path: Path | None = None, receipt_path: Path | None = None
) -> dict[str, object]:
    """Check the sealed file against its committed receipt. Raises `SealBroken` on a mismatch."""
    sealed_path = SEALED_LABELS_PATH if sealed_path is None else sealed_path
    receipt_path = SEAL_RECEIPT_PATH if receipt_path is None else receipt_path
    if not receipt_path.is_file():
        raise SealBroken(f"{receipt_path} is missing; nothing was sealed")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not sealed_path.is_file():
        raise SealBroken(
            f"{sealed_path} is missing. It is git-ignored by design, so a fresh checkout has to "
            "rebuild it with `agentdoctor third prepare` before the labels can be opened."
        )
    actual = hashlib.sha256(sealed_path.read_bytes()).hexdigest()
    if actual != receipt.get("sha256"):
        raise SealBroken(
            f"{sealed_path} has changed since it was sealed: receipt says "
            f"{str(receipt.get('sha256'))[:12]}..., file is {actual[:12]}..."
        )
    return receipt


def read_sealed_labels(
    sealed_path: Path | None = None, *, receipt_path: Path | None = None
) -> dict[str, int | None]:
    """Open the seal. Verifies the hash first, so a tampered file cannot be read silently.

    `receipt_path` is forwarded rather than re-defaulted: without it a caller that overrode
    `sealed_path` would silently check that file against the *repository's* receipt, which is a
    mismatch every time and - worse - would read as tampering when nothing had been tampered with.
    """
    sealed_path = SEALED_LABELS_PATH if sealed_path is None else sealed_path
    verify_seal(sealed_path=sealed_path, receipt_path=receipt_path)
    raw = json.loads(sealed_path.read_text(encoding="utf-8"))
    return {str(k): (None if v is None else int(v)) for k, v in (raw.get("labels") or {}).items()}
