"""A single-holder lock for the daily cheap-arm runner.

Two runners must never run at once. On 18 Dec 2026 two did, because a liveness check was misread
and a second session was started while the first was still pacing calls. Nothing was lost — every
answer is cached before its prediction is stored — but the two sessions each seeded a token budget
from the same ledger and then spent against it independently, so the runner appeared to have
counted 184,417 tokens where the ledger's own query said 116,027. The measurement was wrong, not
the code, and an hour went into establishing which.

The lock is deliberately plain: one file holding a PID and a UTC start time.

* **It is advisory, not an OS lock.** It stops the realistic failure — a person or a script
  starting a second run — and does not pretend to stop a determined one.
* **A stale lock does not wedge the runner.** A lock older than `STALE_AFTER` is taken over, and so
  is one whose PID is gone, because a killed run (which is how the 18 Dec duplicate ended) leaves
  its file behind. Both take-overs are logged, because a lock that was silently discarded would
  hide the very thing the lock exists to make visible.
* **It is released on the way out, including on an exception**, so a failed day does not block the
  next one.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import LOGS_DIR

log = get_logger("daily_lock")

LOCK_PATH = LOGS_DIR / "a1_daily.lock"

#: A lock this old is treated as abandoned. Six hours is well past the longest a day's slice has
#: taken (about 45 calls at roughly a minute each, so under an hour) and well short of a day, so a
#: forgotten lock cannot cost more than one scheduled run.
STALE_AFTER = timedelta(hours=6)


class DailyRunInProgress(RuntimeError):
    """Another daily runner holds the lock and is still alive."""


@dataclass(frozen=True)
class LockInfo:
    """What a lock file says. `age` is computed against the caller's clock, not stored."""

    pid: int
    started_at: datetime

    def age(self, now: datetime) -> timedelta:
        return now - self.started_at


def read_lock(path: Path | None = None) -> LockInfo | None:
    """The current lock, or None if there is none or it cannot be read.

    An unreadable or malformed lock counts as absent: a corrupt file must not be able to block the
    runner forever, and a take-over is logged either way.
    """
    path = LOCK_PATH if path is None else path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return LockInfo(
            pid=int(payload["pid"]),
            started_at=datetime.fromisoformat(str(payload["started_at"])),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def process_alive(pid: int) -> bool:
    """Is a process with this PID running?

    Windows has no `os.kill(pid, 0)` semantics worth relying on, so this asks the OS directly
    there and falls back to signal 0 elsewhere. A PID that cannot be checked is reported as alive,
    because treating an unknown as dead is what would let a second runner start.
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        import subprocess

        try:
            out = subprocess.run(  # noqa: S603
                ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],  # noqa: S607
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return True
        return f'"{pid}"' in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


@contextmanager
def daily_lock(
    path: Path | None = None,
    *,
    now: datetime | None = None,
    stale_after: timedelta = STALE_AFTER,
) -> Iterator[LockInfo]:
    """Hold the daily-runner lock for the duration of the block.

    Raises `DailyRunInProgress` when another runner holds it and is still alive. `now` is injected
    so the tests can age a lock without waiting six hours.
    """
    path = LOCK_PATH if path is None else path
    moment = datetime.now(UTC) if now is None else now

    existing = read_lock(path)
    if existing is not None:
        age = existing.age(moment)
        if age >= stale_after:
            log.warning(
                "taking over a stale lock: pid %s, started %s, %.1f h old",
                existing.pid,
                existing.started_at.isoformat(timespec="seconds"),
                age.total_seconds() / 3600,
                extra={"event": "daily_lock_stale"},
            )
        elif not process_alive(existing.pid):
            log.warning(
                "taking over a lock whose process is gone: pid %s, started %s",
                existing.pid,
                existing.started_at.isoformat(timespec="seconds"),
                extra={"event": "daily_lock_abandoned"},
            )
        else:
            raise DailyRunInProgress(
                f"another daily runner is already going: pid {existing.pid}, started "
                f"{existing.started_at.isoformat(timespec='seconds')} "
                f"({age.total_seconds() / 60:.0f} min ago). Two runners share one Groq quota and "
                f"each would spend it against its own budget, so this one refuses to start. Wait "
                f"for it, or delete {path} if you are certain it is dead."
            )

    mine = LockInfo(pid=os.getpid(), started_at=moment)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"pid": mine.pid, "started_at": mine.started_at.isoformat()}, indent=1),
        encoding="utf-8",
    )
    try:
        yield mine
    finally:
        # Only remove a lock that is still ours: a take-over by a later run must not be deleted
        # by this one's exit.
        current = read_lock(path)
        if current is not None and current.pid == mine.pid:
            path.unlink(missing_ok=True)
