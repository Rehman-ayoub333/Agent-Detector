"""DEC-069 tests: the all-at-once freeze is enforced, not just recorded.

The headline test is `test_frozen_prompt_hashes_are_unchanged`: it fails the moment any frozen
prompt file is edited. That is the point of a freeze — DEC-024's guarantee that a test-set number
was not tuned is worth exactly as much as its enforcement.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentdoctor import freeze
from agentdoctor.paths import REPO_ROOT

# The hashes recorded at the freeze. Repeated here on purpose: if someone edits a prompt *and*
# updates `configs/frozen.yaml` to match, this test still fails, which forces the change to be a
# deliberate new freeze with a new DEC rather than a quiet edit.
FROZEN_HASHES = {
    "prompts/diagnoser_v0.md": (
        "71f39b0e3c380817078a4455d1068ff923bf2620b05e10eea380a87ce2f8d17e"
    ),
    "prompts/fewshot_wwp_train.json": (
        "1f5dd64f420ec77f0323ae448db7bfa33d3c2a1f7f0b81bb3a9586a6c64c930d"
    ),
}


def test_frozen_prompt_hashes_are_unchanged() -> None:
    """Fails if any frozen prompt's bytes change. DEC-069."""
    for relative, expected in FROZEN_HASHES.items():
        path = REPO_ROOT / relative
        assert path.is_file(), f"{relative} is frozen but missing"
        actual = freeze.sha256_of(path)
        assert actual == expected, (
            f"{relative} has changed since prompt-freeze-v1.\n"
            f"  frozen: {expected}\n  now:    {actual}\n"
            "DEC-024 does not allow editing a frozen prompt. Add a new version and a new DEC."
        )


def test_the_manifest_agrees_with_the_test() -> None:
    """`configs/frozen.yaml` and this test must not drift apart."""
    frozen = freeze.load_freeze()
    recorded = {name: entry["sha256"] for name, entry in frozen["prompts"].items()}
    assert recorded == FROZEN_HASHES
    assert frozen["freeze_id"] == "prompt-freeze-v1"
    assert frozen["decision"] == "DEC-069"


def test_the_repository_matches_the_freeze() -> None:
    """The live config must still match the frozen settings (DEC-061, DEC-065, DEC-067)."""
    report = freeze.verify()
    assert report.ok, report.describe()
    assert set(report.checked) == set(FROZEN_HASHES)


def test_require_frozen_passes_on_a_clean_repository() -> None:
    report = freeze.require_frozen()
    assert report.freeze_id == "prompt-freeze-v1"


# --------------------------------------------------------------------------- the failure paths


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A copy of the frozen files, so the failure paths can be exercised without touching them."""
    (tmp_path / "prompts").mkdir()
    for relative in FROZEN_HASHES:
        shutil.copy(REPO_ROOT / relative, tmp_path / relative)
    (tmp_path / "prompts" / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    shutil.copy(freeze.FROZEN_PATH, tmp_path / "configs" / "frozen.yaml")
    return tmp_path


def test_an_edited_prompt_is_a_violation(sandbox: Path) -> None:
    target = sandbox / "prompts/diagnoser_v0.md"
    target.write_text(target.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")

    report = freeze.verify(
        sandbox / "configs/frozen.yaml", repo_root=sandbox, check_settings=False
    )
    assert not report.ok
    assert any("diagnoser_v0.md has changed" in v for v in report.violations)

    # And the entry point a paid run calls refuses outright, rather than warning.
    with pytest.raises(freeze.FreezeViolation, match="has changed since the freeze"):
        freeze.require_frozen(sandbox / "configs/frozen.yaml", repo_root=sandbox)


def test_a_missing_prompt_is_a_violation(sandbox: Path) -> None:
    (sandbox / "prompts/fewshot_wwp_train.json").unlink()
    report = freeze.verify(
        sandbox / "configs/frozen.yaml", repo_root=sandbox, check_settings=False
    )
    assert any("missing from the repository" in v for v in report.violations)


def test_a_new_prompt_file_is_a_violation(sandbox: Path) -> None:
    """Adding `diagnoser_v1.md` and using it would bypass the freeze entirely."""
    (sandbox / "prompts/diagnoser_v1.md").write_text("## SYSTEM\nx\n## USER\ny\n", encoding="utf-8")
    report = freeze.verify(
        sandbox / "configs/frozen.yaml", repo_root=sandbox, check_settings=False
    )
    assert any("not in the freeze" in v for v in report.violations)


def test_changing_a_frozen_setting_is_a_violation() -> None:
    """DEC-061 freezes the output budgets with the prompt, so moving one has to be caught."""
    frozen = freeze.load_freeze()
    tampered = {
        **frozen,
        "settings": {
            **frozen["settings"],
            "roles": {
                **frozen["settings"]["roles"],
                "strong": {**frozen["settings"]["roles"]["strong"], "max_output_tokens": 999},
            },
        },
    }
    violations = freeze._settings_violations(tampered)
    assert any("max_output_tokens was frozen at 999" in v for v in violations)


def test_nothing_frozen_reports_a_violation(tmp_path: Path) -> None:
    report = freeze.verify(tmp_path / "absent.yaml")
    assert not report.ok
    assert "nothing is frozen yet" in report.violations[0]
