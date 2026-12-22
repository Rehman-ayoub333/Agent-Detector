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
from conftest import SCORER_ARTEFACTS, needs_scorer_artefacts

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

# DEC-073 (Rehman, 15 Dec 2026), answering Q-M. Repeated here for the same reason as the prompt
# hashes: editing the manifest as well as the model must still fail. The reason the scorer is
# frozen at all is that repopulating `step_scores` used to mean retraining it, and the recall it
# produced is quoted in four reports and in the paper draft.
FROZEN_MODEL_HASHES = {
    "models/scorer_lgbm_v1.txt": (
        "a49d9a13b16d611b98392f644c9f0c825b895d053e787229f389f1f16dbafdbd"
    ),
    "models/scorer_lgbm_v1.json": (
        "0f2229cc1f3cc810867e876a5545ca77085f2b33d22ab397634463917b5a3e05"
    ),
    "models/scorer_logreg_v1.pkl": (
        "7227a9760ada18d6afdc89c9aba64ea43e352404f765dc64b6f920cb12fc030e"
    ),
    "models/scorer_logreg_v1.json": (
        "33ff3064b90af0069ed3a9397b46f4f2df63cb189008edbbaf34e73fe89408b7"
    ),
}

# DEC-080's policy freeze (22 Dec 2026), operating point chosen under DEC-082. Named rather than
# hashed here: `policy freeze` writes the hashes into `configs/frozen.yaml` on the day, so pinning
# them in the test too would mean editing this file during the freeze itself. What must not drift
# is that the artefacts named in the `policy:` block are the ones `verify` actually re-reads.
POLICY_ARTEFACTS = (
    "reports/escalation_calibration.md",
    "reports/escalation_thresholds.json",
)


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


@needs_scorer_artefacts
def test_the_repository_matches_the_freeze() -> None:
    """The live config must still match the frozen settings (DEC-061, DEC-065, DEC-067)."""
    report = freeze.verify()
    assert report.ok, report.describe()
    expected = set(FROZEN_HASHES) | set(FROZEN_MODEL_HASHES) | set(POLICY_ARTEFACTS)
    assert set(report.checked) == expected


def test_the_policy_freezes_artefacts_are_actually_re_hashed() -> None:
    """DEC-080 hashes the calibration artefacts so tau is re-derivable from checkable bytes.

    Pinned because that claim was false for a day: `verify` read `prompts` and `models` only, so
    `reports/escalation_calibration.md` and `reports/escalation_thresholds.json` were recorded in
    the `policy:` block and then never checked again. A hash nothing re-reads is a comment.
    """
    frozen = freeze.load_freeze()
    artefacts = frozen["policy"]["artefacts"]
    assert set(artefacts) == set(POLICY_ARTEFACTS), "the policy block names other artefacts now"
    for relative in artefacts:
        assert relative in freeze.verify().checked, f"{relative} is hashed but never verified"


def test_an_edited_calibration_artefact_is_a_violation(tmp_path: Path) -> None:
    """Re-running `router fit` after the freeze would do exactly this, timestamp alone."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / ".gitkeep").write_text("", encoding="utf-8")
    shutil.copy(freeze.FROZEN_PATH, tmp_path / "configs" / "frozen.yaml")
    for relative in POLICY_ARTEFACTS:
        shutil.copy(REPO_ROOT / relative, tmp_path / relative)
    target = tmp_path / "reports/escalation_calibration.md"
    target.write_text(target.read_text(encoding="utf-8") + "\n<!-- edited -->\n", encoding="utf-8")

    report = freeze.verify(
        tmp_path / "configs/frozen.yaml", repo_root=tmp_path, check_settings=False
    )
    assert not report.ok
    assert any("escalation_calibration.md has changed" in v for v in report.violations)
    assert any("DEC-080" in v for v in report.violations)


@needs_scorer_artefacts
def test_require_frozen_passes_on_a_clean_repository() -> None:
    report = freeze.require_frozen()
    assert report.freeze_id == "prompt-freeze-v1"


# --------------------------------------------------------------------------- the failure paths


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A copy of the frozen files, so the failure paths can be exercised without touching them.

    Skips rather than erroring when the scorer artefacts are absent: the fixture copies all six
    frozen files, and `models/` is git-ignored (see `conftest.SCORER_ARTEFACTS`).
    """
    for name in SCORER_ARTEFACTS:
        if not (REPO_ROOT / name).exists():
            pytest.skip(f"{name} is not in this checkout; run `agentdoctor scorer run`")
    (tmp_path / "prompts").mkdir()
    (tmp_path / "models").mkdir()
    for relative in (*FROZEN_HASHES, *FROZEN_MODEL_HASHES):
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


# --------------------------------------------------------------------------- the run log


def test_the_run_log_never_defaults_into_the_repository_during_a_test(tmp_path: Path) -> None:
    """Regression: the suite wrote five fabricated rows into `results/arm_runs.md`.

    `append_run_log` defaulted to the committed path, so any test touching `run_arm` left rows
    there that looked like real runs. `run_arm` now takes `run_log=`, and this asserts the
    redirect works, because a fabricated row in a committed results file is a provenance bug and
    not a cosmetic one.
    """
    from agentdoctor.diagnose.arms import RUN_LOG_PATH, ArmResult, append_run_log

    target = tmp_path / "runs.md"
    result = ArmResult(
        arm="A1",
        dataset="val",
        model="openai/gpt-oss-20b",
        n_runs=3,
        n_calls=3,
        prompt_hash="deadbeef1234",
    )
    before = RUN_LOG_PATH.read_text(encoding="utf-8") if RUN_LOG_PATH.is_file() else ""

    append_run_log(result, path=target)

    assert target.is_file()
    assert "| A1 | val |" in target.read_text(encoding="utf-8")
    after = RUN_LOG_PATH.read_text(encoding="utf-8") if RUN_LOG_PATH.is_file() else ""
    assert after == before, "the committed run log must not change during a test"


def test_the_run_log_row_records_abstentions_separately_from_invalid_json(tmp_path: Path) -> None:
    """Regression, 19 Dec 2026: A3 abstained twice and the committed row said `0`.

    Only `n_invalid_json` was written, and the two counters had coincided until then — so an arm
    with valid JSON that declined to answer looked clean in the only record that is committed. The
    database holds the truth but is deliberately not in git, which is what made this invisible.
    DEC-034's 5% ceiling, and now the escalation-policy freeze, are stated in abstentions.
    """
    from agentdoctor.diagnose.arms import ArmResult, append_run_log

    target = tmp_path / "runs.md"
    append_run_log(
        ArmResult(
            arm="A3",
            dataset="routerfit",
            model="openai/gpt-oss-20b",
            n_runs=46,
            n_calls=46,
            n_abstain=2,
            n_invalid_json=0,
            prompt_hash="71f39b0e3c38",
        ),
        path=target,
    )
    row = next(
        line for line in target.read_text(encoding="utf-8").splitlines() if "| A3 |" in line
    )
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    assert cells[8] == "0", "invalid stays 0"
    assert cells[9] == "2", f"abstentions must be recorded, got row {row!r}"


def test_the_run_log_carries_no_accuracy_column() -> None:
    """DEC-060: a committed file is exactly where a test metric would leak from."""
    from agentdoctor.diagnose.arms import RUN_LOG_HEADER

    # Only the table row defines the columns; the prose above it is free to *say* that no
    # accuracy metric appears, which is the opposite of offering one.
    columns = next(
        line.lower() for line in RUN_LOG_HEADER.splitlines() if line.startswith("| finished")
    )
    for forbidden in ("accuracy", "step exact", "recall", "agent", "correct"):
        assert forbidden not in columns, f"run log must not offer a {forbidden!r} column"
    # `abstain` is behaviour, not accuracy: it says the model declined, never whether it was
    # right. DEC-034's ceiling is stated in abstentions, so the committed record has to carry it.
    for expected in ("list $", "paid $", "trimmed", "invalid", "abstain"):
        assert expected in columns


# --------------------------------------------------------- DEC-073: the frozen scorer artefact


@needs_scorer_artefacts
def test_frozen_scorer_hashes_are_unchanged() -> None:
    """Fails if the trained scorer's bytes change. DEC-073, answering Q-M.

    This is the test that makes "step_scores was rebuilt without retraining the model" a checkable
    claim instead of a promise. `agentdoctor scorer score` loads the booster; if it ever retrains,
    this test goes red.
    """
    for relative, expected in FROZEN_MODEL_HASHES.items():
        path = REPO_ROOT / relative
        assert path.is_file(), f"{relative} is frozen but missing"
        actual = freeze.sha256_of(path)
        assert actual == expected, (
            f"{relative} has changed since the scorer freeze. "
            f"frozen {expected}, now {actual}. "
            "Repopulate step_scores with `agentdoctor scorer score`, which loads this model "
            "rather than retraining it. A genuine retrain is a new scorer version and a new DEC."
        )


def test_the_manifest_agrees_with_the_test_for_models() -> None:
    frozen = freeze.load_freeze()
    recorded = {name: entry["sha256"] for name, entry in frozen["models"].items()}
    assert recorded == FROZEN_MODEL_HASHES


def test_an_edited_scorer_is_a_violation(sandbox: Path) -> None:
    """The point of Q-M: a silently retrained model must not pass as the frozen one."""
    target = sandbox / "models/scorer_lgbm_v1.txt"
    target.write_bytes(target.read_bytes() + b"retrained")

    report = freeze.verify(
        sandbox / "configs/frozen.yaml", repo_root=sandbox, check_settings=False
    )
    assert not report.ok
    assert any("scorer_lgbm_v1.txt has changed" in v for v in report.violations)
    assert any("new scorer version" in v for v in report.violations)

    with pytest.raises(freeze.FreezeViolation, match="has changed since the freeze"):
        freeze.require_frozen(sandbox / "configs/frozen.yaml", repo_root=sandbox)


def test_a_missing_scorer_is_a_violation(sandbox: Path) -> None:
    (sandbox / "models/scorer_lgbm_v1.txt").unlink()

    report = freeze.verify(
        sandbox / "configs/frozen.yaml", repo_root=sandbox, check_settings=False
    )
    assert not report.ok
    assert any("scorer_lgbm_v1.txt is frozen but missing" in v for v in report.violations)


def test_the_scoring_path_loads_rather_than_trains() -> None:
    """`score_splits` must never import a trainer. Checked as source, not at run time."""
    source = (
        REPO_ROOT / "src/agentdoctor/scorer/score_splits.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("train_ranker", "sweep_ranker", "train_logreg", "save_scorer"):
        assert forbidden not in source, (
            f"score_splits.py refers to {forbidden}: repopulating step_scores must load the "
            "frozen booster, never retrain it (DEC-073)"
        )
    assert "load_frozen_scorer" in source
