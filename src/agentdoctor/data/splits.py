"""Grouped train/val/test splits with a committed hash (DEC-022, DEC-006, DEC-021; task 6).

The whole point is leakage control. Who&When Pro injects several different faults into the same
seed task, so 6,257 text traces come from only 2,599 seed tasks. Splitting by row would put the
same question in train and test; we therefore allocate **whole `group_id`s**, where
`group_id = (benchmark, normalised task.query)`.

Layout:

* WWP (not excluded) -> `train` / `val` / `test`, 70/15/15 of groups, seed 42, by benchmark stratum
* from `val`: `routerfit` (100) and `promptdev` (30), **disjoint** samples, multi-agent preferred
* from `test`: `testB` (120), following the DEC-021 case that the week-1 checks closed
* Who&When -> `testA` (all 184), test-only (DEC-002)

`routerfit`, `promptdev` and `testB` are *samples of* a split, so a run listed there also stays in
its parent split's file. `val` and `test` files hold the full splits.

Split files and `SHA256SUMS` are written with LF endings and committed, so the hash in the paper is
reproducible on any machine (03 §4).
"""

from __future__ import annotations

import hashlib
import random
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from agentdoctor.data.checks import DEC021_ENOUGH, DEC021_SOME
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import SPLITS_DIR

log = get_logger("data.splits")

SEED = 42
TRAIN_SHARE = 0.70
VAL_SHARE = 0.15
# test gets the remainder, so the three always sum to 1

N_ROUTERFIT = 100  # DEC-006
N_PROMPTDEV = 30  # DEC-006
N_TEST_B = 120  # DEC-006 / 03 §8.5

SPLIT_FILES = ("train", "val", "test", "routerfit", "promptdev", "testB", "testA")
SHA256SUMS = "SHA256SUMS"


@dataclass
class RunInfo:
    """The few fields the splitter needs, so it never holds whole runs in memory."""

    run_id: str
    group_id: str
    benchmark: str
    is_multi_agent: bool
    step_label_valid: bool


@dataclass
class SplitResult:
    """Split assignment plus the numbers the report needs."""

    seed: int = SEED
    assignment: dict[str, str] = field(default_factory=dict)  # run_id -> train/val/test
    samples: dict[str, list[str]] = field(default_factory=dict)  # routerfit/promptdev/testB/testA
    n_groups: dict[str, int] = field(default_factory=dict)
    n_runs: dict[str, int] = field(default_factory=dict)
    benchmark_mix: dict[str, Counter] = field(default_factory=dict)
    multi_agent: dict[str, int] = field(default_factory=dict)
    n_excluded: int = 0
    shortfalls: dict[str, str] = field(default_factory=dict)
    dec021_case: str = ""
    hashes: dict[str, str] = field(default_factory=dict)

    def sizes(self) -> dict[str, int]:
        sizes = dict(self.n_runs)
        sizes.update({name: len(ids) for name, ids in self.samples.items()})
        return sizes


# --------------------------------------------------------------------------- splitting


def load_run_infos(conn: sqlite3.Connection, *, source: str) -> list[RunInfo]:
    """Read the splitter's inputs. Excluded runs are skipped (task 5 marked them)."""
    rows = conn.execute(
        """
        SELECT r.run_id, r.group_id, r.benchmark, r.is_multi_agent,
               COALESCE(l.step_valid, 0) AS step_valid
        FROM runs r LEFT JOIN labels l ON l.run_id = r.run_id
        WHERE r.source = ? AND (r.split IS NULL OR r.split != 'excluded')
        ORDER BY r.run_id
        """,
        (source,),
    )
    return [
        RunInfo(
            run_id=row["run_id"],
            group_id=row["group_id"] or row["run_id"],
            benchmark=row["benchmark"] or "",
            is_multi_agent=bool(row["is_multi_agent"]),
            step_label_valid=bool(row["step_valid"]),
        )
        for row in rows
    ]


def group_runs(infos: list[RunInfo]) -> dict[str, list[RunInfo]]:
    groups: dict[str, list[RunInfo]] = defaultdict(list)
    for info in infos:
        groups[info.group_id].append(info)
    return dict(groups)


def _group_benchmark(members: list[RunInfo]) -> str:
    """A group's stratum. `group_id` is benchmark-scoped, so this is unambiguous in practice."""
    return Counter(member.benchmark for member in members).most_common(1)[0][0]


def split_groups(
    groups: dict[str, list[RunInfo]], *, seed: int = SEED
) -> dict[str, str]:
    """Assign whole groups to train/val/test, 70/15/15, stratified by benchmark.

    Stratifying per benchmark keeps the small benchmarks (humaneval has 18 groups) represented in
    every split instead of landing entirely in one. Within a stratum the order is a seeded shuffle
    of the sorted group ids, so the result is identical on every run and every machine.
    """
    by_benchmark: dict[str, list[str]] = defaultdict(list)
    for group_id, members in groups.items():
        by_benchmark[_group_benchmark(members)].append(group_id)

    assignment: dict[str, str] = {}
    for benchmark in sorted(by_benchmark):
        group_ids = sorted(by_benchmark[benchmark])
        rng = random.Random(f"{seed}:{benchmark}")
        rng.shuffle(group_ids)

        total = len(group_ids)
        n_train = round(total * TRAIN_SHARE)
        n_val = round(total * VAL_SHARE)
        # Guarantee every split is non-empty once a stratum is big enough to allow it.
        if total >= 3:
            n_train = min(max(n_train, 1), total - 2)
            n_val = min(max(n_val, 1), total - n_train - 1)
        for position, group_id in enumerate(group_ids):
            if position < n_train:
                assignment[group_id] = "train"
            elif position < n_train + n_val:
                assignment[group_id] = "val"
            else:
                assignment[group_id] = "test"
    return assignment


def carve_sample(
    candidates: list[RunInfo],
    size: int,
    *,
    seed: int,
    tag: str,
    already_taken: set[str] | None = None,
    prefer_multi_agent: bool = True,
    require_valid_step: bool = False,
) -> list[str]:
    """Take `size` run ids, preferring multi-agent traces, skipping anything already taken.

    Sorted inputs plus a seeded shuffle make the choice deterministic. Multi-agent runs are drawn
    first, then single-agent ones fill any shortfall, so a sample is only short when the pool
    itself is too small.
    """
    taken = already_taken or set()
    pool = [info for info in candidates if info.run_id not in taken]
    if require_valid_step:
        pool = [info for info in pool if info.step_label_valid]

    rng = random.Random(f"{seed}:{tag}")
    if prefer_multi_agent:
        preferred = sorted(i.run_id for i in pool if i.is_multi_agent)
        rest = sorted(i.run_id for i in pool if not i.is_multi_agent)
        rng.shuffle(preferred)
        rng.shuffle(rest)
        ordered = preferred + rest
    else:
        ordered = sorted(i.run_id for i in pool)
        rng.shuffle(ordered)
    return sorted(ordered[:size])


def test_b_rule(m_after_overlap: int) -> tuple[bool, str]:
    """How Test B is drawn, per the DEC-021 case (03 §8.2).

    Returns (multi-agent only?, a human-readable case name).
    """
    if m_after_overlap >= DEC021_ENOUGH:
        return True, "M >= 1000 (enough): Test B = 120 multi-agent traces"
    if m_after_overlap >= DEC021_SOME:
        return True, "300 <= M < 1000 (some): Test B = all multi-agent test traces, capped at 120"
    return False, "M < 300 (too few): Test B = 120 mixed traces, reported separately"


def assign_splits(
    wwp: list[RunInfo],
    who_when: list[RunInfo],
    *,
    seed: int = SEED,
    m_after_overlap: int | None = None,
    n_excluded: int = 0,
) -> SplitResult:
    """Build every split and sample. Pure function of its inputs, so it is fully testable."""
    result = SplitResult(seed=seed, n_excluded=n_excluded)
    groups = group_runs(wwp)
    group_split = split_groups(groups, seed=seed)

    members: dict[str, list[RunInfo]] = {"train": [], "val": [], "test": []}
    for group_id, group_members in groups.items():
        split = group_split[group_id]
        members[split].extend(group_members)
        for member in group_members:
            result.assignment[member.run_id] = split

    for split in ("train", "val", "test"):
        result.n_runs[split] = len(members[split])
        result.n_groups[split] = sum(1 for g, s in group_split.items() if s == split)
        result.benchmark_mix[split] = Counter(info.benchmark for info in members[split])
        result.multi_agent[split] = sum(1 for info in members[split] if info.is_multi_agent)

    # --- two disjoint samples out of val (DEC-006)
    routerfit = carve_sample(
        members["val"], N_ROUTERFIT, seed=seed, tag="routerfit", require_valid_step=True
    )
    promptdev = carve_sample(
        members["val"],
        N_PROMPTDEV,
        seed=seed,
        tag="promptdev",
        already_taken=set(routerfit),
        require_valid_step=True,
    )
    result.samples["routerfit"] = routerfit
    result.samples["promptdev"] = promptdev

    # --- Test B out of test, following the closed DEC-021 case
    if m_after_overlap is None:
        m_after_overlap = sum(1 for info in wwp if info.is_multi_agent)
    multi_only, case = test_b_rule(m_after_overlap)
    result.dec021_case = case

    test_pool = [info for info in members["test"] if info.is_multi_agent] if multi_only else (
        members["test"]
    )
    result.samples["testB"] = carve_sample(
        test_pool, N_TEST_B, seed=seed, tag="testB", require_valid_step=True
    )

    # --- Who&When is testA in full (DEC-002)
    result.samples["testA"] = sorted(info.run_id for info in who_when)

    for name, wanted in (
        ("routerfit", N_ROUTERFIT),
        ("promptdev", N_PROMPTDEV),
        ("testB", N_TEST_B),
    ):
        got = len(result.samples[name])
        if got < wanted:
            result.shortfalls[name] = (
                f"wanted {wanted}, got {got}: the eligible pool held only {got} runs"
            )
    return result


# --------------------------------------------------------------------------- files


def split_file_text(run_ids: list[str]) -> str:
    """Sorted run ids, one per line, LF endings, trailing newline."""
    return "\n".join(sorted(run_ids)) + "\n"


def sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_split_files(result: SplitResult, directory: Path | None = None) -> dict[str, str]:
    """Write `data/splits/<name>.txt` and `SHA256SUMS`. Returns name -> sha256."""
    directory = SPLITS_DIR if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)

    contents: dict[str, str] = {}
    for split in ("train", "val", "test"):
        ids = [run_id for run_id, value in result.assignment.items() if value == split]
        contents[split] = split_file_text(ids)
    for name, ids in result.samples.items():
        contents[name] = split_file_text(ids)

    hashes: dict[str, str] = {}
    for name in SPLIT_FILES:
        if name not in contents:
            continue
        path = directory / f"{name}.txt"
        # newline="" keeps the LF we built, instead of letting Windows rewrite it as CRLF
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(contents[name])
        hashes[name] = sha256_of_text(contents[name])

    sums = "".join(f"{hashes[name]}  {name}.txt\n" for name in SPLIT_FILES if name in hashes)
    with (directory / SHA256SUMS).open("w", encoding="utf-8", newline="") as handle:
        handle.write(sums)

    result.hashes = hashes
    log.info(
        "wrote %d split files", len(hashes), extra={"event": "splits_written", "seed": result.seed}
    )
    return hashes


def read_split(name: str, directory: Path | None = None) -> list[str]:
    directory = SPLITS_DIR if directory is None else directory
    path = directory / f"{name}.txt"
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def apply_splits(conn: sqlite3.Connection, result: SplitResult) -> None:
    """Write the train/val/test assignment into `runs.split`.

    The three samples are *not* written here: a routerfit run stays a val run, and `testA` was
    already set by the Who&When parser. Sample membership lives in the split files.
    """
    conn.executemany(
        "UPDATE runs SET split = ? WHERE run_id = ?",
        [(split, run_id) for run_id, split in result.assignment.items()],
    )
    conn.commit()


def build_splits(
    conn: sqlite3.Connection,
    *,
    seed: int = SEED,
    m_after_overlap: int | None = None,
    directory: Path | None = None,
) -> SplitResult:
    """Full task-6 flow: load, split, write files, update the database."""
    wwp = load_run_infos(conn, source="who_when_pro")
    who_when = load_run_infos(conn, source="who_when")
    n_excluded = int(
        conn.execute("SELECT COUNT(*) AS n FROM runs WHERE split = 'excluded'").fetchone()["n"]
    )

    result = assign_splits(
        wwp, who_when, seed=seed, m_after_overlap=m_after_overlap, n_excluded=n_excluded
    )
    apply_splits(conn, result)
    write_split_files(result, directory)
    return result


# --------------------------------------------------------------------------- report


def render_splits_section(result: SplitResult) -> list[str]:
    """The `## 7. Splits` section of `reports/week1_checks.md`."""
    out: list[str] = []
    add = out.append
    sizes = result.sizes()

    add("## 7. Grouped splits (DEC-022, DEC-006, DEC-021)")
    add("")
    add(
        f"Who&When Pro runs that survived the overlap removal are split **by `group_id`** "
        f"(= benchmark + normalised seed question) into 70/15/15 train/val/test with "
        f"**seed {result.seed}**, stratified by benchmark. {result.n_excluded} excluded runs take "
        "no part."
    )
    add("")
    add("| split | runs | groups | multi-agent | source |")
    add("|---|---:|---:|---:|---|")
    for split in ("train", "val", "test"):
        add(
            f"| {split} | {result.n_runs.get(split, 0)} | {result.n_groups.get(split, 0)} | "
            f"{result.multi_agent.get(split, 0)} | WWP text |"
        )
    add(f"| routerfit | {sizes.get('routerfit', 0)} | — | — | sample of val |")
    add(f"| promptdev | {sizes.get('promptdev', 0)} | — | — | sample of val |")
    add(f"| testB | {sizes.get('testB', 0)} | — | — | sample of test |")
    add(f"| testA | {sizes.get('testA', 0)} | — | — | Who&When, all |")
    add("")
    add(f"- Test B rule applied: **{result.dec021_case}**")
    add(
        "- `routerfit` and `promptdev` are **disjoint** samples of `val`, both preferring "
        "multi-agent traces and both requiring a scoreable step label."
    )
    add(
        "- A sampled run keeps its parent split, so `val` and `test` files list every run in "
        "those splits, including the sampled ones."
    )
    if result.shortfalls:
        add("")
        add("⚠️ Shortfalls:")
        for name, reason in result.shortfalls.items():
            add(f"- `{name}`: {reason}")
    add("")
    add("### 7.1 Benchmark mix per split")
    add("")
    benchmarks = sorted({b for mix in result.benchmark_mix.values() for b in mix})
    add("| benchmark | " + " | ".join(("train", "val", "test")) + " |")
    add("|---|---:|---:|---:|")
    for benchmark in benchmarks:
        cells = " | ".join(
            str(result.benchmark_mix.get(split, Counter()).get(benchmark, 0))
            for split in ("train", "val", "test")
        )
        add(f"| `{benchmark}` | {cells} |")
    add("")
    add("### 7.2 Hashes (`data/splits/SHA256SUMS`, committed)")
    add("")
    add("| file | sha256 |")
    add("|---|---|")
    for name, digest in result.hashes.items():
        add(f"| `{name}.txt` | `{digest}` |")
    add("")
    add(
        "Re-running `agentdoctor data build --seed 42` reproduces these hashes exactly; the paper "
        "quotes them (03 §4)."
    )
    add("")
    return out
