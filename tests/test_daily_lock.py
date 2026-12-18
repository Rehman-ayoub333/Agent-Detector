"""Two daily runners must never run at once.

On 18 Dec 2026 two did: a liveness check was misread and a second session started while the first
was still pacing calls. Nothing was lost, because every answer is cached before its prediction is
stored — but both sessions seeded a token budget from the same ledger and then spent against it
independently, so the runner appeared to have counted 184,417 tokens where the ledger's own query
said 116,027, and an hour went into establishing that the code was right and the measurement was
not.

These tests pin the lock, and in particular the two take-over paths, because a lock that cannot be
taken over is a lock that wedges the scheduled job the first time a run is killed.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentdoctor.daily_lock import (
    STALE_AFTER,
    DailyRunInProgress,
    LockInfo,
    daily_lock,
    process_alive,
    read_lock,
)

NOW = datetime(2026, 12, 19, 9, 0, tzinfo=UTC)


def _write(path: Path, *, pid: int, started: datetime) -> None:
    path.write_text(
        json.dumps({"pid": pid, "started_at": started.isoformat()}), encoding="utf-8"
    )


def test_the_lock_is_written_while_held_and_removed_after(tmp_path: Path) -> None:
    path = tmp_path / "a1_daily.lock"

    with daily_lock(path, now=NOW) as info:
        assert path.is_file()
        assert info.pid == os.getpid()
        on_disk = read_lock(path)
        assert on_disk is not None
        assert on_disk.pid == os.getpid()
        assert on_disk.started_at == NOW

    assert not path.exists()


def test_a_live_lock_refuses_a_second_runner(tmp_path: Path) -> None:
    """The real case: this process is alive, so its own PID stands in for a running runner."""
    path = tmp_path / "a1_daily.lock"
    _write(path, pid=os.getpid(), started=NOW - timedelta(minutes=10))

    refuses = pytest.raises(DailyRunInProgress, match="another daily runner is already going")
    with refuses, daily_lock(path, now=NOW):
        pass

    # and the refusal must not have disturbed the holder's lock
    held = read_lock(path)
    assert held is not None and held.pid == os.getpid()


def test_the_refusal_says_how_to_recover(tmp_path: Path) -> None:
    path = tmp_path / "a1_daily.lock"
    _write(path, pid=os.getpid(), started=NOW - timedelta(minutes=10))

    with pytest.raises(DailyRunInProgress) as exc, daily_lock(path, now=NOW):
        pass

    message = str(exc.value)
    assert "10 min ago" in message
    assert str(path) in message, "a stuck user needs the path to delete"


def test_a_stale_lock_is_taken_over(tmp_path: Path) -> None:
    """Older than six hours is abandoned, even if some process still holds that PID."""
    path = tmp_path / "a1_daily.lock"
    _write(path, pid=os.getpid(), started=NOW - STALE_AFTER - timedelta(minutes=1))

    with daily_lock(path, now=NOW) as info:
        assert info.started_at == NOW

    assert not path.exists()


def test_a_lock_whose_process_is_gone_is_taken_over(tmp_path: Path) -> None:
    """How the 18 Dec duplicate ended: killed mid-run, lock file left behind."""
    path = tmp_path / "a1_daily.lock"
    _write(path, pid=_dead_pid(), started=NOW - timedelta(minutes=5))

    with daily_lock(path, now=NOW) as info:
        assert info.pid == os.getpid()


def test_a_corrupt_lock_does_not_wedge_the_runner(tmp_path: Path) -> None:
    path = tmp_path / "a1_daily.lock"
    path.write_text("not json at all", encoding="utf-8")

    assert read_lock(path) is None
    with daily_lock(path, now=NOW):
        assert read_lock(path) is not None


def test_the_lock_is_released_when_the_body_raises(tmp_path: Path) -> None:
    """A failed day must not block the next one."""
    path = tmp_path / "a1_daily.lock"

    with pytest.raises(ZeroDivisionError), daily_lock(path, now=NOW):
        raise ZeroDivisionError("the day blew up")

    assert not path.exists()


def test_exit_does_not_delete_a_lock_taken_over_by_someone_else(tmp_path: Path) -> None:
    """If a later run has claimed the file, this run's exit must leave it alone."""
    path = tmp_path / "a1_daily.lock"

    with daily_lock(path, now=NOW):
        _write(path, pid=os.getpid() + 1, started=NOW + timedelta(minutes=1))

    survivor = read_lock(path)
    assert survivor is not None and survivor.pid == os.getpid() + 1


def test_read_lock_returns_none_when_there_is_no_file(tmp_path: Path) -> None:
    assert read_lock(tmp_path / "absent.lock") is None


def test_process_alive_knows_this_process_and_rejects_nonsense_pids() -> None:
    assert process_alive(os.getpid()) is True
    assert process_alive(0) is False
    assert process_alive(-1) is False


def test_lock_info_age_is_measured_against_the_caller_clock() -> None:
    info = LockInfo(pid=1, started_at=NOW - timedelta(hours=2))
    assert info.age(NOW) == timedelta(hours=2)


def _dead_pid() -> int:
    """A PID that is almost certainly not running.

    Picked high and then checked, rather than assumed: a hard-coded PID that happens to be live on
    the test machine would make this test pass for the wrong reason.
    """
    for candidate in range(999_999, 900_000, -7):
        if not process_alive(candidate):
            return candidate
    pytest.skip("could not find a free PID to stand in for a dead process")
    raise AssertionError  # pragma: no cover
