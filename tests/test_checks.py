"""Task 3 tests: the week-1 check functions on tiny fixture data."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentdoctor.data import checks

# --------------------------------------------------------------------------- stats helpers


def test_quantile_matches_hand_computed_values() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert checks.quantile(values, 0.0) == 1.0
    assert checks.quantile(values, 0.5) == 2.5
    assert checks.quantile(values, 1.0) == 4.0
    assert checks.quantile([7.0], 0.9) == 7.0
    assert checks.quantile([], 0.5) != checks.quantile([], 0.5)  # nan


def test_describe_reports_n_median_and_p90() -> None:
    stats = checks.describe([float(i) for i in range(1, 11)])
    assert stats["n"] == 10
    assert stats["min"] == 1.0
    assert stats["max"] == 10.0
    assert stats["median"] == 5.5
    assert stats["p90"] == 9.1
    assert checks.describe([]) == {"n": 0}


# --------------------------------------------------------------------------- DEC-021


@pytest.mark.parametrize(
    ("m", "expected_case", "multi_agent_title"),
    [
        (0, "M < 300 (too few)", False),
        (299, "M < 300 (too few)", False),
        (300, "300 <= M < 1000 (some)", True),
        (999, "300 <= M < 1000 (some)", True),
        (1000, "M >= 1000 (enough)", True),
        (2073, "M >= 1000 (enough)", True),
    ],
)
def test_dec021_case_boundaries(m: int, expected_case: str, multi_agent_title: bool) -> None:
    case, action, title = checks.dec021_case(m)
    assert case == expected_case
    assert action
    assert ("Multi-Agent Systems" in title) is multi_agent_title


# --------------------------------------------------------------------------- WWP checks


def test_check_wwp_counts_rows_m_and_breakdowns(wwp_jsonl: Path) -> None:
    result = checks.check_wwp(wwp_jsonl)

    assert result.n_rows == 3
    assert result.m_multi_agent == 2
    assert dict(result.m_by_framework) == {"magentic-one": 1, "macnet": 1}
    assert dict(result.m_by_benchmark) == {"gaia": 1, "humaneval": 1}
    assert dict(result.frameworks) == {"alfagent": 1, "magentic-one": 1, "macnet": 1}
    assert dict(result.modes) == {"A.4": 1, "R.1": 1, "R.4": 1}
    assert dict(result.families) == {"action": 1, "reasoning": 2}
    assert result.gaia_rows == 1


def test_check_wwp_resolves_every_fixture_label(wwp_jsonl: Path) -> None:
    result = checks.check_wwp(wwp_jsonl)

    assert result.resolved == 3
    assert "unresolved" not in result.label_routes
    assert result.unresolved_examples == []


def test_check_wwp_groups_by_seed_task(wwp_jsonl: Path) -> None:
    result = checks.check_wwp(wwp_jsonl)

    assert result.distinct_queries == 3
    assert result.n_groups == 3
    assert dict(result.group_sizes) == {1: 3}


def test_check_wwp_counts_steps_and_entry_kinds(wwp_jsonl: Path) -> None:
    result = checks.check_wwp(wwp_jsonl)

    assert result.steps_per_trace == [3, 3, 3]
    # the macnet rows have no `kind` key at all, which the report must surface
    assert result.entry_kinds["None"] == 2
    assert result.entry_kinds["user"] == 3


def test_check_wwp_detects_grouped_seed_tasks(tmp_path: Path) -> None:
    """Two traces injected into one seed task must land in a single group."""
    import json

    rows = []
    for i, step in enumerate([1, 2], start=1):
        rows.append(
            json.dumps(
                {
                    "id": f"alfworld_alfagent_000{i}",
                    "framework": "alfagent",
                    "benchmark": "alfworld",
                    "task": json.dumps({"query": "Same seed task.", "answer": None}),
                    "trajectory": json.dumps(
                        [
                            {"kind": "user", "content": "Same seed task."},
                            {"kind": "action", "step_number": 1, "observation": "o"},
                            {"kind": "action", "step_number": 2, "observation": "o"},
                        ]
                    ),
                    "ground_truth": json.dumps({"agent": None, "step": step, "mode": "A.1"}),
                    "extras": "{}",
                }
            )
        )
    path = tmp_path / "text.jsonl"
    path.write_bytes(("\n".join(rows) + "\n").encode("utf-8"))

    result = checks.check_wwp(path)
    assert result.n_rows == 2
    assert result.n_groups == 1
    assert dict(result.group_sizes) == {2: 1}


# --------------------------------------------------------------------------- Who&When checks


def test_check_who_when_finds_the_zero_based_convention(who_when_dir: Path) -> None:
    result = checks.check_who_when(directory=who_when_dir)
    ag = result["Algorithm-Generated"]

    assert ag.n_rows == 2
    assert ag.zero_based_only == 2
    assert ag.one_based_only == 0
    assert ag.convention == "0-based"
    assert ag.n_step_zero == 1
    assert ag.agent_label_in_history == 2


def test_check_who_when_records_history_key_sets(who_when_dir: Path) -> None:
    result = checks.check_who_when(directory=who_when_dir)

    assert list(result["Algorithm-Generated"].history_key_sets) == ["content, name, role"]
    assert list(result["Hand-Crafted"].history_key_sets) == ["content, role"]


def test_check_who_when_reports_extra_hand_crafted_columns(who_when_dir: Path) -> None:
    result = checks.check_who_when(directory=who_when_dir)
    ag_cols = set(result["Algorithm-Generated"].columns)
    hc_cols = set(result["Hand-Crafted"].columns)

    assert "mistake_type" in hc_cols - ag_cols
    assert "groundtruth" in hc_cols - ag_cols
    assert "ground_truth" in ag_cols - hc_cols


def test_check_who_when_collects_out_of_range_labels(who_when_dir: Path) -> None:
    result = checks.check_who_when(directory=who_when_dir)

    assert result["Algorithm-Generated"].out_of_range == []
    assert len(result["Hand-Crafted"].out_of_range) == 1
    _, n_steps, raw_step = result["Hand-Crafted"].out_of_range[0]
    assert (n_steps, raw_step) == (2, 8)


def test_check_who_when_normalises_hand_crafted_agents(who_when_dir: Path) -> None:
    result = checks.check_who_when(directory=who_when_dir)
    agents = result["Hand-Crafted"].agents

    # "Orchestrator (thought)" and "Orchestrator (-> WebSurfer)" collapse to one agent name:
    # 2 such messages in the first fixture row plus 1 in the second.
    assert agents["Orchestrator"] == 3
    assert agents["WebSurfer"] == 1
    assert "Orchestrator (thought)" not in agents


# --------------------------------------------------------------------------- tokens + report


def test_estimate_tokens_reports_per_set_stats(wwp_jsonl: Path, who_when_dir: Path) -> None:
    stats = checks.estimate_tokens(wwp_path=wwp_jsonl, directory=who_when_dir)

    assert set(stats.per_set) == {
        "Who&When Algorithm-Generated",
        "Who&When Hand-Crafted",
        "Who&When Pro (text)",
    }
    for per_set in stats.per_set.values():
        assert per_set["n"] > 0
        assert per_set["median"] > 0


def test_wwp_licence_text_reads_the_card(tmp_path: Path) -> None:
    card = tmp_path / "README.md"
    card.write_text("---\nlicense: cc-by-4.0\ntask_categories:\n- other\n---\n", encoding="utf-8")
    assert checks.wwp_licence_text(card) == "cc-by-4.0"

    missing = tmp_path / "absent.md"
    assert "could not determine" in checks.wwp_licence_text(missing)

    blank = tmp_path / "blank.md"
    blank.write_text("# card\n", encoding="utf-8")
    assert "could not determine" in checks.wwp_licence_text(blank)


def test_run_checks_writes_a_report_naming_m_and_the_case(
    tmp_path: Path, wwp_jsonl: Path, who_when_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checks.raw_io, "WWP_TEXT_PATH", wwp_jsonl)
    monkeypatch.setattr(checks.raw_io, "WHO_WHEN_DIR", who_when_dir)
    monkeypatch.setattr(checks.raw_io, "WWP_CARD_PATH", tmp_path / "missing.md")
    report = tmp_path / "week1_checks.md"

    checks.run_checks(report_path=report)
    text = report.read_text(encoding="utf-8")

    assert "# Week-1 data checks" in text
    assert "**M = 2 traces have `ground_truth.agent` not null**" in text
    assert "M < 300 (too few)" in text          # only 2 multi-agent rows in the fixtures
    assert "0-based, in both subsets" in text
    assert "## 4. Token estimates (no API calls)" in text
    assert "Out-of-range labels" in text
    assert "could not determine" in text        # the missing dataset card
