"""DEC-080: the escalation-policy freeze refuses until every precondition actually holds.

DEC-080 moved the freeze earlier (from DEC-045's 7 Feb gate to "as soon as the inputs exist"), and
the only thing that makes an earlier freeze as defensible as the original is that the protocol is
checked rather than recalled: calibration set only, the pre-registered seed, a random-escalation
control, and thresholds that exist on disk before the config names them.

So the tests here are mostly about the *refusals*. A freeze that writes a `policy:` block on a
half-finished arm, on a test-set fit, or on an artefact missing its control is the exact failure
the pre-registration exists to prevent, and it would be discovered only after publication.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentdoctor import policy_freeze
from agentdoctor.data import db
from agentdoctor.policy_freeze import (
    CALIBRATION_N,
    CALIBRATION_SEED,
    CALIBRATION_SET,
    PolicyFreezeRefused,
    freeze,
    load_thresholds,
    readiness,
)
from helpers import seed_runs, toy_frame

PROMPT_HASH = "71f39b0e3c38"
NOW = datetime(2026, 12, 21, 9, 0, tzinfo=UTC)

FROZEN_HEAD = """# THE ALL-AT-ONCE FREEZE (DEC-069). Do not edit any value in this file.
version: 1
freeze_id: prompt-freeze-v1
frozen_at: 2026-12-13
prompts:
  prompts/diagnoser_v0.md:
    sha256: deadbeef
"""


def _thresholds(**overrides) -> dict:
    data = {
        "schema": 1,
        "fitted_on": CALIBRATION_SET,
        "seed": CALIBRATION_SEED,
        "arms": {"cheap": "A3", "strong": "A4"},
        "tau": 0.37,
        "cascade": True,
        "strong_accuracy": 0.62,
        "target_accuracy": 0.558,
        "target_met": True,
        "control": {"random_escalation": {"rate": 0.37, "accuracy": 0.51, "seed": 42}},
        "prompt_hash": PROMPT_HASH,
        "generated_at": "2026-12-21T08:00:00+00:00",
    }
    data.update(overrides)
    return data


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = db.connect(tmp_path / "t.db")
    seed_runs(connection, toy_frame(n_runs=CALIBRATION_N, n_steps=3, split=CALIBRATION_SET))
    yield connection
    connection.close()


def _store(
    conn: sqlite3.Connection,
    arm: str,
    n: int,
    *,
    dataset: str = CALIBRATION_SET,
    abstain: int = 0,
) -> None:
    """Store `n` predictions for `arm`, the way the runner's own progress query counts them.

    `abstain` marks the first N of them as abstentions. An abstention is a stored prediction, so
    this is how an arm can be 100/100 and still fail DEC-034.
    """
    run_ids = [row[0] for row in conn.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall()]
    conn.executemany(
        "INSERT INTO predictions (pred_id, run_id, system, seed, agent, step, abstain, "
        "config_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                f"{arm}:{run_id}",
                run_id,
                arm,
                CALIBRATION_SEED,
                "a",
                0,
                1 if index < abstain else 0,
                f"{dataset}:{PROMPT_HASH}",
            )
            for index, run_id in enumerate(run_ids[:n])
        ],
    )
    conn.commit()


@pytest.fixture
def ready(tmp_path: Path, conn: sqlite3.Connection, monkeypatch) -> dict:
    """Everything the freeze needs, in place: three complete arms, a report, the thresholds.

    Returned as a dict of paths so each test can break exactly one precondition and watch the
    refusal name it.
    """
    for arm, _why in policy_freeze.REQUIRED_ARMS:
        _store(conn, arm, CALIBRATION_N)

    report = tmp_path / "escalation_calibration.md"
    report.write_text("# calibration\n", encoding="utf-8")
    thresholds = tmp_path / "escalation_thresholds.json"
    thresholds.write_text(json.dumps(_thresholds()), encoding="utf-8")
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text(FROZEN_HEAD, encoding="utf-8")

    # The prompt freeze and the git state are verified by their own modules and their own tests;
    # here they are held at "fine" so a failure points at the policy checks.
    monkeypatch.setattr(policy_freeze, "verify", lambda *a, **k: _FreezeOk())
    monkeypatch.setattr(policy_freeze, "git_status_clean", lambda *a, **k: (True, "clean"))
    monkeypatch.setattr(policy_freeze, "git_tag_exists", lambda *a, **k: False)
    return {
        "conn": conn,
        "report_path": report,
        "thresholds_path": thresholds,
        "frozen_path": frozen,
        "repo_root": tmp_path,
    }


class _FreezeOk:
    ok = True

    def describe(self) -> str:
        return "freeze prompt-freeze-v1 of 2026-12-13: OK, 6 file(s) match their frozen hash"


def _readiness(ready: dict):
    return readiness(
        ready["conn"],
        prompt_hash=PROMPT_HASH,
        report_path=ready["report_path"],
        thresholds_path=ready["thresholds_path"],
        frozen_path=ready["frozen_path"],
        repo_root=ready["repo_root"],
    )


def _freeze(ready: dict, **kwargs):
    return freeze(
        ready["conn"],
        now=NOW,
        report_path=ready["report_path"],
        thresholds_path=ready["thresholds_path"],
        frozen_path=ready["frozen_path"],
        repo_root=ready["repo_root"],
        tag=False,
        **kwargs,
    )


# --------------------------------------------------------------------------- readiness


def test_everything_in_place_is_ready(ready: dict) -> None:
    state = _readiness(ready)
    assert state.ok, state.describe()
    # The two human checks are reported but never block, or `policy check` could not be green.
    assert [check.name for check in state.checks if not check.mechanical]


def test_an_incomplete_arm_blocks_and_is_named(ready: dict) -> None:
    """The precondition DEC-080 actually turns on: A3 seed 0 at 100/100."""
    ready["conn"].execute("DELETE FROM predictions WHERE system = 'A3' AND rowid % 10 = 0")
    ready["conn"].commit()
    state = _readiness(ready)
    assert not state.ok
    assert any("A3 complete" in check.name for check in state.blocking)
    assert all("A4 complete" not in check.name for check in state.blocking)


def test_an_abstention_rate_over_the_ceiling_blocks_a_complete_arm(ready: dict) -> None:
    """DEC-034's ceiling, and the reason it is its own check: an abstention IS a stored prediction.

    A3 can therefore be 100/100 and unusable. DEC-079 named exactly this as the trigger that would
    make moving A3 to the front pointless, so it blocks the freeze rather than being a footnote.
    """
    ready["conn"].execute("DELETE FROM predictions WHERE system = 'A3'")
    ready["conn"].commit()
    _store(ready["conn"], "A3", CALIBRATION_N, abstain=6)  # 6% > 5%

    state = _readiness(ready)
    assert not state.ok
    blocking = [check for check in state.blocking if "abstention" in check.name]
    assert blocking and "6.0%" in blocking[0].detail
    # The completeness check still passes: the arm has run on every item.
    assert all("A3 complete" not in check.name for check in state.blocking)


def test_an_abstention_rate_on_a_partial_arm_is_reported_but_provisional(ready: dict) -> None:
    """A rate over a partial set moves with every day's slice, so DEC-034 waits for completeness."""
    ready["conn"].execute("DELETE FROM predictions WHERE system = 'A3'")
    ready["conn"].commit()
    _store(ready["conn"], "A3", 46, abstain=2)  # the real 19 Dec slice: 4.3%, set incomplete

    state = _readiness(ready)
    assert not state.ok
    detail = next(check.detail for check in state.checks if "abstention" in check.name)
    assert "4.3%" in detail and "provisional" in detail


def test_a_missing_calibration_report_blocks(ready: dict) -> None:
    ready["report_path"].unlink()
    state = _readiness(ready)
    assert not state.ok
    assert any("calibration procedure" in check.name for check in state.blocking)


def test_an_existing_policy_block_blocks_a_second_freeze(ready: dict) -> None:
    """A published operating point must not be silently replaced by a later run of one command."""
    ready["frozen_path"].write_text(
        FROZEN_HEAD + "policy:\n  freeze_id: policy-freeze-v1\n", encoding="utf-8"
    )
    state = _readiness(ready)
    assert not state.ok
    assert any("no `policy:` block yet" in check.name for check in state.blocking)


def test_a_completed_freeze_reports_itself_rather_than_NOT_READY(ready: dict, monkeypatch) -> None:
    """After the freeze, two preconditions are *meant* to fail. Say so, do not cry wolf.

    `policy check` asks "may the policy be frozen?", and two of its answers are "there is no
    `policy:` block yet" and "there is no tag yet". A successful freeze makes both false, so the
    command printed `NOT READY: 2 precondition(s) outstanding` at exactly the moment everything had
    gone right - which reads as a broken freeze to whoever runs it next, and would make CI red.
    """
    ready["frozen_path"].write_text(
        FROZEN_HEAD
        + "policy:\n  freeze_id: policy-freeze-v1\n  frozen_at: 2026-12-22\n"
        + "  fitted_on: routerfit\n  seed: 0\n  thresholds:\n    tau: 0.8000\n"
        + "    cascade: true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(policy_freeze, "git_tag_exists", lambda *a, **k: True)

    state = _readiness(ready)
    assert state.already_frozen
    assert not state.ok, "the two freeze-shaped checks still fail, and still say what they are"
    assert state.satisfied, "but there is nothing left to do"
    assert state.outstanding == [], "neither of them counts as outstanding once frozen"

    text = state.describe()
    assert "ALREADY FROZEN" in text and "tau=0.8" in text
    assert "NOT READY" not in text


def test_a_policy_block_without_a_tag_is_not_a_completed_freeze(ready: dict, monkeypatch) -> None:
    """Half a freeze is not a freeze - this is the state the 22 Dec ordering bug would leave."""
    ready["frozen_path"].write_text(
        FROZEN_HEAD + "policy:\n  freeze_id: policy-freeze-v1\n", encoding="utf-8"
    )
    monkeypatch.setattr(policy_freeze, "git_tag_exists", lambda *a, **k: False)

    state = _readiness(ready)
    assert not state.already_frozen and not state.satisfied
    assert "NOT READY" in state.describe()


def test_a_dirty_working_tree_blocks(ready: dict, monkeypatch) -> None:
    """The tag has to name exactly the commit the suite ran against."""
    monkeypatch.setattr(
        policy_freeze, "git_status_clean", lambda *a, **k: (False, "1 uncommitted change(s)")
    )
    state = _readiness(ready)
    assert not state.ok
    assert any("working tree" in check.name for check in state.blocking)


# --------------------------------------------------------------------------- the artefact


def test_thresholds_fitted_on_a_test_set_are_refused(tmp_path: Path) -> None:
    """DEC-060 in the one place it would be most expensive to break."""
    path = tmp_path / "t.json"
    path.write_text(json.dumps(_thresholds(fitted_on="testA")), encoding="utf-8")
    with pytest.raises(PolicyFreezeRefused, match="DEC-060"):
        load_thresholds(path)


def test_thresholds_without_the_random_escalation_control_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    path.write_text(json.dumps(_thresholds(control={})), encoding="utf-8")
    with pytest.raises(PolicyFreezeRefused, match="random-escalation control"):
        load_thresholds(path)


def test_thresholds_at_the_wrong_seed_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    path.write_text(json.dumps(_thresholds(seed=2)), encoding="utf-8")
    with pytest.raises(PolicyFreezeRefused, match="pre-registered"):
        load_thresholds(path)


def test_a_tau_outside_zero_to_one_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    path.write_text(json.dumps(_thresholds(tau=1.4)), encoding="utf-8")
    with pytest.raises(PolicyFreezeRefused, match="probability"):
        load_thresholds(path)


def test_a_missing_key_is_named(tmp_path: Path) -> None:
    data = _thresholds()
    del data["cascade"]
    path = tmp_path / "t.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PolicyFreezeRefused, match="cascade"):
        load_thresholds(path)


# --------------------------------------------------------------------------- the freeze


def test_freeze_writes_the_policy_block_and_keeps_the_file_comments(ready: dict) -> None:
    block = _freeze(ready)
    text = ready["frozen_path"].read_text(encoding="utf-8")

    # The hand-written explanations are most of what configs/frozen.yaml is for, so the freeze
    # appends text instead of round-tripping the file through a YAML dumper.
    assert text.startswith("# THE ALL-AT-ONCE FREEZE")
    assert "freeze_id: prompt-freeze-v1" in text
    assert "policy:" in text and "tau: 0.3700" in text
    assert "decision: DEC-080" in block and "gate: DEC-045" in block

    # Both artefacts are hashed, so `tau` is re-derivable from bytes a reader can check.
    assert ready["report_path"].name in text
    assert ready["thresholds_path"].name in text
    assert text.count("sha256:") == 3  # the one prompt entry in the head, plus one per artefact

    import yaml

    parsed = yaml.safe_load(text)
    assert parsed["policy"]["thresholds"]["tau"] == pytest.approx(0.37)
    # Unquoted, like `frozen_at` in the prompt-freeze block above it, so YAML reads it as a date.
    assert str(parsed["policy"]["frozen_at"]) == "2026-12-21"
    assert parsed["policy"]["fitted_on"] == CALIBRATION_SET


def test_an_existing_tag_blocks_the_freeze(ready: dict, monkeypatch) -> None:
    """A repository that already carries `policy-freeze-v1` has already frozen a policy."""
    monkeypatch.setattr(policy_freeze, "git_tag_exists", lambda *a, **k: True)
    state = _readiness(ready)
    assert not state.ok
    assert any("tag does not exist yet" in check.name for check in state.blocking)


# --------------------------------------------------------------------------- commit, then tag


def _git(args: list[str], *, cwd: Path) -> str:
    done = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def git_repo(ready: dict, monkeypatch) -> dict:
    """`ready`, but with a real throwaway git repository as the root.

    The ordering bug this guards cannot be caught with a mocked git: the whole failure was *which
    commit the tag named*, which only exists once there are real commits.
    """
    root = ready["repo_root"]
    _git(["init", "-q", "-b", "main"], cwd=root)
    _git(["config", "user.name", "Test"], cwd=root)
    _git(["config", "user.email", "test@example.com"], cwd=root)
    _git(["config", "commit.gpgsign", "false"], cwd=root)
    _git(["config", "tag.gpgsign", "false"], cwd=root)
    _git(["add", "-A"], cwd=root)
    _git(["commit", "-q", "-m", "the commit before the freeze"], cwd=root)
    # The real `git_status_clean` would now pass too, but the fixture's stub is kept so this test
    # is about the ordering and nothing else.
    monkeypatch.setattr(policy_freeze, "git_tag_exists", lambda *a, **k: False)
    return ready


def test_the_tag_names_the_commit_that_holds_the_policy_block(git_repo: dict) -> None:
    """The fix: commit the config change FIRST, then tag *that* commit.

    Before the fix the tag was made while the write was still uncommitted, so `policy-freeze-v1`
    named the parent — the one state of the repository in which the frozen τ does not exist. The
    assertion that matters is not "a tag exists" but "the tag's tree contains the policy block".
    """
    root = git_repo["repo_root"]
    before = _git(["rev-parse", "HEAD"], cwd=root)

    freeze(
        git_repo["conn"],
        now=NOW,
        report_path=git_repo["report_path"],
        thresholds_path=git_repo["thresholds_path"],
        frozen_path=git_repo["frozen_path"],
        repo_root=root,
        tag=True,
    )

    head = _git(["rev-parse", "HEAD"], cwd=root)
    assert head != before, "the freeze must create a commit, not leave the write uncommitted"
    assert _git(["rev-list", "-n", "1", policy_freeze.GIT_TAG], cwd=root) == head

    # The tagged tree itself carries the frozen block — the claim the tag is supposed to make.
    name = git_repo["frozen_path"].name
    assert "policy:" in _git(["show", f"{policy_freeze.GIT_TAG}:{name}"], cwd=root)
    assert "policy:" not in _git(["show", f"{before}:{name}"], cwd=root)

    # And the commit carries only the config: the freeze must not sweep up unrelated changes.
    assert _git(["show", "--name-only", "--format=", head], cwd=root).split() == [name]
    assert _git(["status", "--porcelain"], cwd=root) == ""


def test_freeze_refuses_and_writes_nothing_when_a_precondition_fails(ready: dict) -> None:
    """The important half: a refused freeze must leave the config exactly as it was."""
    ready["conn"].execute("DELETE FROM predictions WHERE system = 'A3'")
    ready["conn"].commit()
    before = ready["frozen_path"].read_text(encoding="utf-8")

    with pytest.raises(PolicyFreezeRefused, match="A3 complete"):
        _freeze(ready)

    assert ready["frozen_path"].read_text(encoding="utf-8") == before
    assert "policy:" not in before
