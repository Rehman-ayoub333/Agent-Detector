"""Task 6 tests: grouped splits, disjoint samples, sizes, and hash stability."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from agentdoctor.data import db, splits
from agentdoctor.data.parse_who_when import parse_who_when
from agentdoctor.data.parse_wwp import parse_wwp
from agentdoctor.data.splits import RunInfo


def make_infos(
    *,
    n_groups: int = 60,
    per_group: int = 3,
    benchmarks: tuple[str, ...] = ("gaia", "math", "alfworld"),
    multi_agent_every: int = 2,
) -> list[RunInfo]:
    """A synthetic WWP-shaped population: several runs per seed-task group."""
    infos: list[RunInfo] = []
    for group in range(n_groups):
        benchmark = benchmarks[group % len(benchmarks)]
        group_id = f"{benchmark}:g{group:04d}"
        for member in range(per_group):
            index = group * per_group + member
            infos.append(
                RunInfo(
                    run_id=f"{benchmark}_fw_{index:05d}",
                    group_id=group_id,
                    benchmark=benchmark,
                    is_multi_agent=index % multi_agent_every == 0,
                    step_label_valid=True,
                )
            )
    return infos


WHO_WHEN_INFOS = [
    RunInfo(f"ww_ag_{i:04d}", f"who_when:g{i}", "", True, True) for i in range(184)
]


# --------------------------------------------------------------------------- grouping


def test_no_group_id_appears_in_two_splits() -> None:
    infos = make_infos()
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    group_of = {info.run_id: info.group_id for info in infos}
    seen: dict[str, str] = {}
    for run_id, split in result.assignment.items():
        group = group_of[run_id]
        if group in seen:
            assert seen[group] == split, f"group {group} spans {seen[group]} and {split}"
        seen[group] = split

    assert len(seen) == 60


def test_every_run_is_assigned_exactly_once() -> None:
    infos = make_infos()
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    assert set(result.assignment) == {info.run_id for info in infos}
    assert sum(result.n_runs.values()) == len(infos)


def test_split_shares_are_roughly_seventy_fifteen_fifteen() -> None:
    infos = make_infos(n_groups=300, per_group=2)
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    total_groups = sum(result.n_groups.values())
    assert total_groups == 300
    assert result.n_groups["train"] / total_groups == pytest.approx(0.70, abs=0.03)
    assert result.n_groups["val"] / total_groups == pytest.approx(0.15, abs=0.03)
    assert result.n_groups["test"] / total_groups == pytest.approx(0.15, abs=0.03)


def test_every_benchmark_reaches_every_split() -> None:
    """Stratifying must keep small benchmarks out of a single split."""
    infos = make_infos(n_groups=90)
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    for benchmark in ("gaia", "math", "alfworld"):
        for split in ("train", "val", "test"):
            assert result.benchmark_mix[split][benchmark] > 0, f"{benchmark} missing from {split}"


def test_a_tiny_benchmark_still_spreads_across_splits() -> None:
    infos = make_infos(n_groups=3, per_group=1, benchmarks=("humaneval",))
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    assert sorted(result.assignment.values()) == ["test", "train", "val"]


def test_a_single_group_benchmark_lands_in_train() -> None:
    infos = make_infos(n_groups=1, per_group=1, benchmarks=("kramabench",))
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    assert list(result.assignment.values()) == ["train"]


# --------------------------------------------------------------------------- samples


def test_routerfit_and_promptdev_are_disjoint_subsets_of_val() -> None:
    # big enough that val holds more than 100 + 30 runs, so neither sample is short
    infos = make_infos(n_groups=700, per_group=3)
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    routerfit = set(result.samples["routerfit"])
    promptdev = set(result.samples["promptdev"])
    val = {run_id for run_id, split in result.assignment.items() if split == "val"}

    assert len(routerfit) == splits.N_ROUTERFIT
    assert len(promptdev) == splits.N_PROMPTDEV
    assert routerfit.isdisjoint(promptdev)
    assert routerfit <= val
    assert promptdev <= val


def test_test_b_is_a_subset_of_test_and_multi_agent_in_the_enough_case() -> None:
    # test must hold more than 120 *multi-agent* runs, which is half of it here
    infos = make_infos(n_groups=700, per_group=3)
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    test_b = set(result.samples["testB"])
    test = {run_id for run_id, split in result.assignment.items() if split == "test"}
    multi = {info.run_id for info in infos if info.is_multi_agent}

    assert len(test_b) == splits.N_TEST_B
    assert test_b <= test
    assert test_b <= multi, "the M >= 1000 case takes multi-agent traces only"
    assert "enough" in result.dec021_case


def test_test_a_is_every_who_when_run() -> None:
    result = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)
    assert result.samples["testA"] == sorted(info.run_id for info in WHO_WHEN_INFOS)
    assert len(result.samples["testA"]) == 184


def test_samples_skip_runs_without_a_scoreable_step_label() -> None:
    infos = make_infos(n_groups=400, per_group=2)
    for info in infos:
        info.step_label_valid = False

    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=2050)

    assert result.samples["routerfit"] == []
    assert result.samples["promptdev"] == []
    assert result.samples["testB"] == []
    assert set(result.shortfalls) == {"routerfit", "promptdev", "testB"}


def test_shortfall_is_explained_when_the_pool_is_too_small() -> None:
    result = splits.assign_splits(make_infos(n_groups=12), WHO_WHEN_INFOS, m_after_overlap=2050)

    sizes = result.sizes()
    assert sizes["routerfit"] < splits.N_ROUTERFIT
    assert "routerfit" in result.shortfalls
    assert "wanted 100, got" in result.shortfalls["routerfit"]


def test_carve_sample_prefers_multi_agent_then_fills() -> None:
    pool = [
        RunInfo("a", "g", "gaia", True, True),
        RunInfo("b", "g", "gaia", False, True),
        RunInfo("c", "g", "gaia", True, True),
        RunInfo("d", "g", "gaia", False, True),
    ]
    assert splits.carve_sample(pool, 2, seed=42, tag="t") == ["a", "c"]
    assert splits.carve_sample(pool, 4, seed=42, tag="t") == ["a", "b", "c", "d"]


def test_carve_sample_honours_already_taken() -> None:
    pool = [RunInfo(name, "g", "gaia", True, True) for name in ("a", "b", "c")]
    first = splits.carve_sample(pool, 2, seed=42, tag="one")
    second = splits.carve_sample(pool, 2, seed=42, tag="two", already_taken=set(first))

    assert set(first).isdisjoint(second)
    assert len(second) == 1


@pytest.mark.parametrize(
    ("m", "multi_only", "fragment"),
    [
        (2050, True, "enough"),
        (1000, True, "enough"),
        (999, True, "some"),
        (300, True, "some"),
        (299, False, "too few"),
        (0, False, "too few"),
    ],
)
def test_test_b_rule_follows_the_dec021_case(m: int, multi_only: bool, fragment: str) -> None:
    only, case = splits.test_b_rule(m)
    assert only is multi_only
    assert fragment in case


def test_test_b_mixes_agents_in_the_too_few_case() -> None:
    infos = make_infos(n_groups=600, per_group=2, multi_agent_every=100)
    result = splits.assign_splits(infos, WHO_WHEN_INFOS, m_after_overlap=10)

    test_b = set(result.samples["testB"])
    multi = {info.run_id for info in infos if info.is_multi_agent}

    assert len(test_b) == splits.N_TEST_B
    assert not test_b <= multi, "the M < 300 case allows single-agent traces"


# --------------------------------------------------------------------------- determinism


def test_assignment_is_identical_across_runs() -> None:
    first = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)
    second = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)

    assert first.assignment == second.assignment
    assert first.samples == second.samples


def test_a_different_seed_gives_a_different_assignment() -> None:
    base = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)
    other = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, seed=7, m_after_overlap=2050)

    assert base.assignment != other.assignment


def test_split_file_text_is_sorted_lf_terminated() -> None:
    text = splits.split_file_text(["b", "a", "c"])
    assert text == "a\nb\nc\n"
    assert "\r" not in text


def test_hashes_are_stable_and_files_use_lf(tmp_path: Path) -> None:
    first = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)
    second = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)

    hashes_a = splits.write_split_files(first, tmp_path / "a")
    hashes_b = splits.write_split_files(second, tmp_path / "b")

    assert hashes_a == hashes_b
    assert set(hashes_a) == set(splits.SPLIT_FILES)
    # written bytes must contain no CR, or the hash would differ on Windows
    for name in hashes_a:
        assert b"\r" not in (tmp_path / "a" / f"{name}.txt").read_bytes()


def test_sha256sums_file_matches_the_written_files(tmp_path: Path) -> None:
    result = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)
    hashes = splits.write_split_files(result, tmp_path)

    lines = (tmp_path / splits.SHA256SUMS).read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(hashes)

    for line in lines:
        digest, name = line.split("  ")
        content = (tmp_path / name).read_bytes().decode("utf-8")
        assert digest == splits.sha256_of_text(content)
        assert digest == hashes[name.removesuffix(".txt")]


def test_read_split_round_trips(tmp_path: Path) -> None:
    result = splits.assign_splits(make_infos(), WHO_WHEN_INFOS, m_after_overlap=2050)
    splits.write_split_files(result, tmp_path)

    assert splits.read_split("promptdev", tmp_path) == result.samples["promptdev"]
    assert splits.read_split("nope", tmp_path) == []


# --------------------------------------------------------------------------- database


def test_build_splits_writes_the_database_and_files(
    tmp_path: Path, wwp_jsonl: Path, who_when_dir: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl)) + list(parse_who_when(directory=who_when_dir))

    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        result = splits.build_splits(conn, m_after_overlap=2050, directory=tmp_path / "splits")

        assigned = db.counts_by(conn, "split")
        # the 3 WWP fixture runs get train/val/test, the 4 Who&When runs stay testA
        assert assigned.get("testA") == 4
        assert sum(assigned.get(s, 0) for s in ("train", "val", "test")) == 3
        assert (tmp_path / "splits" / splits.SHA256SUMS).is_file()
        assert result.hashes


def test_build_splits_leaves_excluded_runs_alone(
    tmp_path: Path, wwp_jsonl: Path, who_when_dir: Path
) -> None:
    runs = list(parse_wwp(wwp_jsonl)) + list(parse_who_when(directory=who_when_dir))

    with db.open_db(tmp_path / "t.db") as conn:
        db.write_runs(conn, runs)
        db.set_split(conn, runs[0].run_id, "excluded", excluded_reason="gaia_overlap_exact")

        result = splits.build_splits(conn, m_after_overlap=2050, directory=tmp_path / "s")

        assert runs[0].run_id not in result.assignment
        assert db.read_run(conn, runs[0].run_id).meta.split == "excluded"
        assert result.n_excluded == 1


def test_render_splits_section_reports_sizes_and_hashes() -> None:
    result = splits.assign_splits(
        make_infos(n_groups=700, per_group=3), WHO_WHEN_INFOS, m_after_overlap=2050
    )
    result.hashes = {"train": "a" * 64}
    text = "\n".join(splits.render_splits_section(result))

    assert "## 7. Grouped splits" in text
    assert "| routerfit | 100 |" in text
    assert "| promptdev | 30 |" in text
    assert "| testA | 184 |" in text
    assert "a" * 64 in text
    assert "enough" in text


def test_group_benchmark_uses_the_majority() -> None:
    members = [
        RunInfo("a", "g", "gaia", True, True),
        RunInfo("b", "g", "gaia", True, True),
        RunInfo("c", "g", "math", True, True),
    ]
    assert splits._group_benchmark(members) == "gaia"
    assert Counter(m.benchmark for m in members)["gaia"] == 2
