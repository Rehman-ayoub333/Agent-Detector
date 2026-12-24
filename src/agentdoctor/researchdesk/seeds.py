"""Seed tasks and the dev/test split (03 §3.2). **The split is by task and never by run.**

03 §3.2: sample 300 validation questions stratified by `type` and `level`, run the clean app 3×
on each, keep only the **stable** tasks (correct 3 of 3), then split by task into **20 dev seeds**
— for building the Fixer and the injector prompts — and the rest as test seeds. *Dev seeds never
appear in reported results.*

**Why this is its own module with its own refusals.** A run id contains its task id, so it is easy
to split runs instead of tasks and never notice: the same question then appears on both sides, the
Fixer is tuned on a question it is later scored on, and the result is inflated in a way no later
check would catch. `split_seeds` therefore partitions **task ids**, and `assert_disjoint` is a
standing check any caller can run on the sets it holds.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

Split = Literal["dev", "test"]

#: 03 §3.2.
N_DEV_SEEDS = 20
RUNS_FOR_STABILITY = 3


class SeedLeak(AssertionError):
    """A task appears in both the dev and the test seeds. Always a bug."""


@dataclass(frozen=True)
class SeedTask:
    """One candidate seed: a question, its answer, and the strata 03 §3.2 samples on."""

    task_id: str
    question: str
    reference_answer: str
    #: HotpotQA's own fields: bridge/comparison and medium/hard.
    type: str
    level: str

    @property
    def stratum(self) -> tuple[str, str]:
        return (self.type, self.level)


@dataclass(frozen=True)
class SeedSplit:
    dev: tuple[str, ...]
    test: tuple[str, ...]

    def of(self, task_id: str) -> Split:
        if task_id in self.dev:
            return "dev"
        if task_id in self.test:
            return "test"
        raise KeyError(f"{task_id!r} is in neither split")

    def assert_disjoint(self) -> None:
        overlap = set(self.dev) & set(self.test)
        if overlap:
            raise SeedLeak(f"{len(overlap)} task(s) in both splits: {sorted(overlap)[:5]}")


def stable_tasks(results: dict[str, Sequence[bool]]) -> tuple[str, ...]:
    """03 §3.2 step 3: keep only tasks the clean app got right on every one of its runs.

    A task with fewer than `RUNS_FOR_STABILITY` recorded runs is **not** stable: "we only ran it
    twice and it passed twice" is not the same evidence and must not be treated as if it were.
    """
    return tuple(
        sorted(
            task_id
            for task_id, passes in results.items()
            if len(passes) >= RUNS_FOR_STABILITY and all(passes)
        )
    )


def _deterministic_order(task_ids: Iterable[str], salt: str) -> list[str]:
    """A stable shuffle that does not depend on `random`'s version or on insertion order."""
    return sorted(task_ids, key=lambda t: hashlib.sha256(f"{salt}\x00{t}".encode()).hexdigest())


def split_seeds(
    task_ids: Iterable[str],
    *,
    n_dev: int = N_DEV_SEEDS,
    salt: str = "researchdesk-seed-split-v1",
) -> SeedSplit:
    """Partition **task ids** into dev and test. Deterministic given the salt.

    Raises if there are not enough stable tasks to fill the dev split *and* leave a test set:
    silently returning an empty test set would be the worst possible failure here.
    """
    ordered = _deterministic_order(set(task_ids), salt)
    if len(ordered) <= n_dev:
        raise ValueError(
            f"{len(ordered)} stable task(s) cannot fill a {n_dev}-task dev split and leave a "
            "test set; sample more seeds (03 §3.6)"
        )
    split = SeedSplit(dev=tuple(ordered[:n_dev]), test=tuple(ordered[n_dev:]))
    split.assert_disjoint()
    return split


def assert_reportable(task_ids: Iterable[str], split: SeedSplit) -> None:
    """Refuse to report on anything that touches a dev seed (03 §3.2).

    Called by whatever assembles an RQ3 table. It raises rather than filtering, because quietly
    dropping dev runs from a reported set hides that they were there.
    """
    offenders = sorted(set(task_ids) & set(split.dev))
    if offenders:
        raise SeedLeak(
            f"{len(offenders)} dev seed(s) reached a reported set: {offenders[:5]}; dev seeds "
            "build the Fixer and the injector prompts and never appear in results"
        )
