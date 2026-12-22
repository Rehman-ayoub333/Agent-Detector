"""The escalation-policy freeze (DEC-080): what must be true, checked rather than remembered.

DEC-045 set the policy freeze on **7 Feb 2027** (replacing the 31 Jan of DEC-024 and ADR-5).
DEC-080 moves it to *as soon as the inputs exist* — A3 seed 0 complete on the calibration set and
the frozen calibration procedure run — with 7 Feb kept as the latest allowed date. Moving a freeze
*earlier* is only safe if nothing about the protocol moves with it, so this module exists to make
the preconditions machine-checked instead of a thing someone remembers on the day:

* `readiness()` answers "may the policy be frozen?" with one line per precondition and an exit
  code, and it spends nothing;
* `freeze()` refuses unless every mechanical precondition holds, then writes the `policy:` block
  into `configs/frozen.yaml`, **commits that write**, and tags *that* commit `policy-freeze-v1`.
  The order matters and was wrong at first: tagging before committing names the one commit in
  which the frozen τ does not exist yet.

Why a thresholds **artefact** and not numbers typed into the config: the freeze has to name the
exact file the calibration produced, so a reader can re-derive τ from the same bytes. The config
records the sha256 of both the artefact and the report; `freeze.py`'s existing hash check then
covers them the same way it covers the prompts.

What this module deliberately does NOT do: compute anything. It reads what the calibration wrote.
A freeze that could also fit is a freeze that could fit *differently* on the day it runs.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentdoctor.freeze import FROZEN_PATH, load_freeze, sha256_of, verify
from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import REPO_ROOT, REPORTS_DIR

log = get_logger("policy_freeze")

POLICY_FREEZE_ID = "policy-freeze-v1"
GIT_TAG = "policy-freeze-v1"

#: Every commit and tag this module makes is the project's, not whoever's shell it ran in.
GIT_AUTHOR_NAME = "Rehman Ayoub"
GIT_AUTHOR_EMAIL = "ranarehman333x@gmail.com"

#: The freeze is fitted on the calibration set only — no test label is read before it (DEC-060).
CALIBRATION_SET = "routerfit"
CALIBRATION_SEED = 0
CALIBRATION_N = 100

#: The three arms the policy routes between, and why each is an input to the fit.
REQUIRED_ARMS: tuple[tuple[str, str], ...] = (
    ("A3", "cheap model, filtered view - the arm the policy routes *from*"),
    ("A4", "strong model, filtered view - the arm the policy routes *to*"),
    ("A1", "cheap model, all-at-once - the reference the headroom table prices against"),
)

#: DEC-034's invalid/abstain ceiling, which DEC-079 names as its own revisit trigger for A3.
ABSTAIN_CEILING = 0.05

REPORT_PATH = REPORTS_DIR / "escalation_calibration.md"
THRESHOLDS_PATH = REPORTS_DIR / "escalation_thresholds.json"

#: The artefact contract. Written by the calibration, read by the freeze, never invented here.
REQUIRED_THRESHOLD_KEYS: tuple[str, ...] = (
    "schema",
    "fitted_on",
    "seed",
    "arms",
    "tau",
    "cascade",
    "strong_accuracy",
    "target_accuracy",
    "target_met",
    "control",
    "prompt_hash",
    "generated_at",
)


class PolicyFreezeRefused(RuntimeError):
    """A precondition does not hold, so nothing was written and no tag was made.

    Raised rather than warned about, for the same reason `FreezeViolation` is: a policy frozen on
    incomplete inputs produces a headline number that cannot be defended, and the whole point of
    pre-registration is that the refusal happens *before* the thresholds exist on disk.
    """


# --------------------------------------------------------------------------- readiness


@dataclass
class Check:
    """One precondition, its verdict, and what to do about it."""

    name: str
    ok: bool
    detail: str
    #: False for the things a Python function cannot honestly verify (a green suite, a human's
    #: go-ahead). Reported in the same list so the checklist is one list, not two.
    mechanical: bool = True

    def describe(self) -> str:
        mark = "OK  " if self.ok else "TODO"
        suffix = "" if self.mechanical else "  [not auto-checked]"
        return f"[{mark}] {self.name}{suffix}\n       {self.detail}"


@dataclass
class Readiness:
    """The whole checklist. `ok` is about the mechanical checks only."""

    checks: list[Check] = field(default_factory=list)
    #: Set when the policy has already been frozen - a `policy:` block **and** the tag both exist.
    #: Two of the preconditions here are "there is no policy block yet" and "there is no tag yet",
    #: so after a successful freeze this command necessarily reports them as outstanding. Without
    #: this flag it prints `NOT READY: 2 precondition(s) outstanding` at exactly the moment
    #: everything has gone right, which reads as a broken freeze to anyone running it afterwards.
    already_frozen: bool = False
    frozen_detail: str = ""

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks if check.mechanical)

    @property
    def satisfied(self) -> bool:
        """Is there nothing left to do? True both before a legal freeze and after a done one."""
        return self.ok or self.already_frozen

    @property
    def blocking(self) -> list[Check]:
        return [check for check in self.checks if check.mechanical and not check.ok]

    @property
    def outstanding(self) -> list[Check]:
        """What is blocking, minus the two checks a completed freeze is *supposed* to fail."""
        if not self.already_frozen:
            return self.blocking
        return [
            check
            for check in self.blocking
            if "no `policy:` block yet" not in check.name
            and "tag does not exist yet" not in check.name
        ]

    def describe(self) -> str:
        lines = [
            f"escalation-policy freeze readiness ({POLICY_FREEZE_ID}) - DEC-080, gate DEC-045",
            "",
        ]
        lines.extend(check.describe() for check in self.checks)
        lines.append("")
        if self.already_frozen:
            lines.append(
                f"ALREADY FROZEN: {self.frozen_detail}. The two TODOs above about the `policy:` "
                "block and the tag are what a *completed* freeze looks like, not a problem - this "
                "command asks whether the policy MAY be frozen, and it already is. Verify it with "
                "`agentdoctor freeze`, which re-hashes both calibration artefacts."
            )
            if self.outstanding:
                lines.append(
                    f"But {len(self.outstanding)} other precondition(s) no longer hold: "
                    + "; ".join(check.name for check in self.outstanding)
                )
        elif self.ok:
            lines.append(
                "All mechanical preconditions hold. Confirm the two unchecked items above, then: "
                "agentdoctor policy freeze"
            )
        else:
            lines.append(f"NOT READY: {len(self.blocking)} precondition(s) outstanding.")
        return "\n".join(lines)


def answered(conn, *, arm: str, prompt_hash: str) -> int:
    """How many calibration-set predictions this arm has stored, at the pre-registered seed."""
    from agentdoctor.run_a1_daily import stored_predictions

    return stored_predictions(
        conn,
        dataset=CALIBRATION_SET,
        seed=CALIBRATION_SEED,
        prompt_hash=prompt_hash,
        arm=arm,
    )


def _arm_checks(conn, prompt_hash: str) -> list[Check]:
    checks: list[Check] = []
    for arm, why in REQUIRED_ARMS:
        have = answered(conn, arm=arm, prompt_hash=prompt_hash)
        checks.append(
            Check(
                name=f"{arm} complete on the calibration set ({have}/{CALIBRATION_N})",
                ok=have >= CALIBRATION_N,
                detail=(
                    f"{why}. Seed {CALIBRATION_SEED}, prompt {prompt_hash}."
                    + (
                        ""
                        if have >= CALIBRATION_N
                        else f" {CALIBRATION_N - have} call(s) left; "
                        "`python -m agentdoctor.run_a1_daily` once per UTC day."
                    )
                ),
            )
        )
    return checks


def abstentions(conn, *, arm: str, prompt_hash: str) -> tuple[int, int]:
    """(abstentions, stored) for this arm on the calibration set, at the pre-registered seed."""
    row = conn.execute(
        "SELECT COUNT(DISTINCT run_id) stored, "
        "COUNT(DISTINCT CASE WHEN abstain = 1 THEN run_id END) abstained "
        "FROM predictions WHERE system = ? AND COALESCE(seed, 0) = ? AND config_hash = ?",
        (arm, CALIBRATION_SEED, f"{CALIBRATION_SET}:{prompt_hash}"),
    ).fetchone()
    return int(row["abstained"] or 0), int(row["stored"] or 0)


def _abstain_check(conn, prompt_hash: str) -> Check:
    """DEC-034's 5% ceiling on the arm the policy routes *from*.

    Separate from "A3 is 100/100" on purpose: an abstention **is** a stored prediction, so an arm
    can be complete and still be unusable. DEC-079 named this as the trigger that would make the
    whole reordering pointless, which makes it a freeze precondition rather than a footnote.
    """
    abstained, stored = abstentions(conn, arm="A3", prompt_hash=prompt_hash)
    rate = abstained / stored if stored else 0.0
    complete = stored >= CALIBRATION_N
    return Check(
        name=f"A3's abstention rate is within DEC-034's {ABSTAIN_CEILING:.0%} ceiling",
        # Judged on the complete set, as DEC-034 intends: a rate over a partial set moves with
        # every day's slice and would block or pass the freeze on noise.
        ok=complete and rate <= ABSTAIN_CEILING,
        detail=(
            f"{abstained} abstention(s) in {stored} stored = {rate:.1%}"
            + (
                ""
                if complete
                else f" - provisional, the set is {stored}/{CALIBRATION_N}; DEC-034 is judged on "
                "a complete set"
            )
        ),
    )


def _artefact_checks(report_path: Path) -> list[Check]:
    report_ok = report_path.is_file()
    return [
        Check(
            name="the frozen calibration procedure has run",
            ok=report_ok,
            detail=(
                f"reports/{report_path.name} "
                + (
                    f"present, {report_path.stat().st_size} bytes"
                    if report_ok
                    else "missing. Calibration set only, no test labels, random-escalation "
                    "control, pre-registered thresholds (DEC-080)."
                )
            ),
        )
    ]


def load_thresholds(path: Path | None = None) -> dict[str, Any]:
    """Read the thresholds artefact and refuse anything that is not the agreed contract.

    Validated here rather than at the point of use because the freeze is the last moment at which
    a malformed artefact is still cheap: afterwards its hash is in `configs/frozen.yaml` and the
    number has been published.
    """
    path = THRESHOLDS_PATH if path is None else path
    if not path.is_file():
        raise PolicyFreezeRefused(f"{path} does not exist; the calibration has not written it")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise PolicyFreezeRefused(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyFreezeRefused(f"{path} must hold a JSON object, found {type(data).__name__}")

    missing = [key for key in REQUIRED_THRESHOLD_KEYS if key not in data]
    if missing:
        raise PolicyFreezeRefused(f"{path} is missing required key(s): {', '.join(missing)}")

    # The protocol DEC-080 left unchanged, asserted against the artefact rather than assumed of it.
    if data["fitted_on"] != CALIBRATION_SET:
        raise PolicyFreezeRefused(
            f"the policy was fitted on {data['fitted_on']!r}, not the calibration set "
            f"{CALIBRATION_SET!r}. DEC-060 forbids fitting on a test set."
        )
    if int(data["seed"]) != CALIBRATION_SEED:
        raise PolicyFreezeRefused(
            f"the artefact names seed {data['seed']}, not the pre-registered {CALIBRATION_SEED}"
        )
    if not isinstance(data.get("control"), dict) or not data["control"]:
        raise PolicyFreezeRefused(
            f"{path} records no random-escalation control; DEC-080 keeps it as a precondition"
        )
    tau = data["tau"]
    if not isinstance(tau, int | float) or not 0.0 <= float(tau) <= 1.0:
        raise PolicyFreezeRefused(f"tau must be a probability in [0, 1], found {tau!r}")
    return data


def _thresholds_checks(path: Path) -> tuple[list[Check], dict[str, Any] | None]:
    try:
        data = load_thresholds(path)
    except PolicyFreezeRefused as exc:
        return [
            Check(
                name="the thresholds are written and match the agreed contract",
                ok=False,
                detail=str(exc),
            )
        ], None
    return [
        Check(
            name="the thresholds are written and match the agreed contract",
            ok=True,
            detail=(
                f"reports/{path.name}: tau={float(data['tau']):.2f}, "
                f"cascade={data['cascade']}, target_met={data['target_met']}, "
                f"fitted on {data['fitted_on']} seed {data['seed']}"
            ),
        )
    ], data


def _freeze_state_checks(frozen_path: Path, repo_root: Path) -> list[Check]:
    frozen = load_freeze(frozen_path)
    already = bool(frozen.get("policy"))
    report = verify(frozen_path, repo_root=repo_root)
    checks = [
        Check(
            name="the prompt freeze still verifies",
            ok=report.ok,
            detail=report.describe().replace("\n", " "),
        ),
        Check(
            name="configs/frozen.yaml has no `policy:` block yet",
            ok=not already,
            detail=(
                "the policy block is what this freeze writes; a second freeze would overwrite a "
                "published operating point"
                if already
                else "ready for the policy block (the hash entry is written by `policy freeze`)"
            ),
        ),
    ]
    return checks


def _git(args: list[str], *, repo_root: Path) -> subprocess.CompletedProcess[str]:
    """Run one git command in the repo, with the project's author on anything it writes."""
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "GIT_COMMITTER_NAME": GIT_AUTHOR_NAME,
            "GIT_COMMITTER_EMAIL": GIT_AUTHOR_EMAIL,
            "GIT_AUTHOR_NAME": GIT_AUTHOR_NAME,
            "GIT_AUTHOR_EMAIL": GIT_AUTHOR_EMAIL,
        },
    )


def git_tag_exists(tag: str = GIT_TAG, repo_root: Path | None = None) -> bool:
    """Is the freeze tag already in the repository?

    Checked as a precondition rather than discovered as a `git tag` failure: the tag existing means
    a policy was already frozen, and the useful message is "there is already a policy-freeze-v1",
    not "fatal: tag already exists" after the config has been written.
    """
    root = REPO_ROOT if repo_root is None else repo_root
    try:
        done = subprocess.run(
            ["git", "tag", "--list", tag],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - defensive
        return False
    return bool(done.stdout.strip())


def git_status_clean(repo_root: Path | None = None) -> tuple[bool, str]:
    """Is the working tree clean? The tag has to name exactly what the tests ran against."""
    root = REPO_ROOT if repo_root is None else repo_root
    try:
        done = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:  # pragma: no cover - defensive
        return False, f"could not read git status: {exc}"
    dirty = [line for line in done.stdout.splitlines() if line.strip()]
    if dirty:
        return False, f"{len(dirty)} uncommitted change(s): {dirty[0].strip()}" + (
            f" (+{len(dirty) - 1} more)" if len(dirty) > 1 else ""
        )
    return True, "clean"


def readiness(
    conn=None,
    *,
    prompt_hash: str | None = None,
    report_path: Path | None = None,
    thresholds_path: Path | None = None,
    frozen_path: Path | None = None,
    repo_root: Path | None = None,
) -> Readiness:
    """Every precondition for the escalation-policy freeze. Reads only; spends nothing."""
    from agentdoctor.data import db
    from agentdoctor.diagnose.diagnoser import load_prompt

    report_path = REPORT_PATH if report_path is None else report_path
    thresholds_path = THRESHOLDS_PATH if thresholds_path is None else thresholds_path
    frozen_path = FROZEN_PATH if frozen_path is None else frozen_path
    repo_root = REPO_ROOT if repo_root is None else repo_root

    if prompt_hash is None:
        prompt_hash = load_prompt().short_hash

    close_after = conn is None
    conn = db.connect() if conn is None else conn
    try:
        checks = _arm_checks(conn, prompt_hash)
        checks.append(_abstain_check(conn, prompt_hash))
    finally:
        if close_after:
            conn.close()

    checks.extend(_artefact_checks(report_path))
    threshold_checks, _ = _thresholds_checks(thresholds_path)
    checks.extend(threshold_checks)
    checks.extend(_freeze_state_checks(frozen_path, repo_root))

    clean, detail = git_status_clean(repo_root)
    checks.append(Check(name="the working tree is committed", ok=clean, detail=detail))
    tagged = git_tag_exists(repo_root=repo_root)
    checks.append(
        Check(
            name=f"the `{GIT_TAG}` tag does not exist yet",
            ok=not tagged,
            detail=(
                f"`{GIT_TAG}` is already in this repository, so a policy has already been frozen; "
                "re-freezing would move a published operating point"
                if tagged
                else f"no `{GIT_TAG}` tag yet; `policy freeze` commits the config change and tags "
                "that commit"
            ),
        )
    )
    checks.append(
        Check(
            name="the full test suite is green at this commit",
            ok=False,
            detail="`uv run pytest -q` and CI on the commit being tagged",
            mechanical=False,
        )
    )
    checks.append(
        Check(
            name="Rehman has seen the proposed thresholds and the curve",
            ok=False,
            detail=(
                f"reports/{report_path.name} shows them; DEC-080 delegated the *date* of the "
                "freeze, not the operating point"
            ),
            mechanical=False,
        )
    )

    # A `policy:` block **and** the tag together mean the freeze happened. Both, not either: a
    # block without a tag is a half-finished freeze (the bug fixed on 22 Dec), and a tag without a
    # block would mean the config had been reverted under a tag that claims it.
    block = (load_freeze(frozen_path) or {}).get("policy") or {}
    already = bool(block) and tagged
    detail = ""
    if already:
        thresholds = block.get("thresholds") or {}
        detail = (
            f"`{GIT_TAG}` tagged {block.get('frozen_at', '?')}, tau="
            f"{thresholds.get('tau', '?')}, cascade={thresholds.get('cascade', '?')}, "
            f"fitted on {block.get('fitted_on', '?')} seed {block.get('seed', '?')}"
        )
    return Readiness(checks=checks, already_frozen=already, frozen_detail=detail)


# --------------------------------------------------------------------------- the freeze itself


def _policy_block(
    data: dict[str, Any],
    *,
    now: datetime,
    report_path: Path,
    thresholds_path: Path,
    repo_root: Path,
) -> str:
    """The `policy:` section, written as text so the hand-written file keeps its comments.

    `yaml.dump` would round-trip the values and throw away every explanation in
    `configs/frozen.yaml`, which is most of what that file is for.
    """
    arms = data["arms"]
    lines = [
        "",
        "# THE ESCALATION-POLICY FREEZE (DEC-080; the 7 Feb gate was set by DEC-045, which",
        "# replaced the 31 Jan of DEC-024 and ADR-5). Do not edit any value in this block.",
        "#",
        "# DEC-080 moved this freeze earlier - to as soon as A3 seed 0 was complete on the",
        "# calibration set and the frozen calibration procedure had run - and changed nothing",
        "# else: calibration set only, no test labels before the freeze, a random-escalation",
        "# control, and thresholds pre-registered before any test number exists (DEC-060).",
        "#",
        "# tau is not re-derivable from this file alone, on purpose: it is derivable from the two",
        "# hashed artefacts below, which is the claim a reader can actually check.",
        "policy:",
        f"  freeze_id: {POLICY_FREEZE_ID}",
        f"  frozen_at: {now.date().isoformat()}",
        "  decision: DEC-080",
        "  gate: DEC-045",
        "  protocol: DEC-060",
        f"  git_tag: {GIT_TAG}",
        f"  fitted_on: {data['fitted_on']}",
        f"  seed: {int(data['seed'])}",
        f"  prompt_hash: {data['prompt_hash']}",
        "  arms:",
        f"    cheap: {arms.get('cheap', '')}",
        f"    strong: {arms.get('strong', '')}",
        "  thresholds:",
        f"    tau: {float(data['tau']):.4f}",
        f"    cascade: {str(bool(data['cascade'])).lower()}",
        f"    strong_accuracy: {float(data['strong_accuracy']):.4f}",
        f"    target_accuracy: {float(data['target_accuracy']):.4f}",
        f"    target_met: {str(bool(data['target_met'])).lower()}",
        "  artefacts:",
    ]
    for path in (report_path, thresholds_path):
        digest = sha256_of(path)
        lines.extend(
            [
                f"    {path.relative_to(repo_root).as_posix()}:",
                f"      sha256: {digest}",
                f"      bytes: {path.stat().st_size}",
                f"      short: {digest[:12]}",
            ]
        )
    return "\n".join(lines) + "\n"


def freeze(
    conn=None,
    *,
    now: datetime | None = None,
    report_path: Path | None = None,
    thresholds_path: Path | None = None,
    frozen_path: Path | None = None,
    repo_root: Path | None = None,
    tag: bool = True,
) -> str:
    """Write the policy block, commit it, and tag that commit. Refuses unless every check passes.

    One command, by design: the thresholds reaching the config and the tag naming the commit that
    produced them are the same event, and a two-step version is a version where one step happens.

    `tag=False` writes the block and touches git not at all — used by the tests, and by anyone who
    wants to inspect the block before it becomes a commit.
    """
    now = datetime.now(UTC) if now is None else now
    report_path = REPORT_PATH if report_path is None else report_path
    thresholds_path = THRESHOLDS_PATH if thresholds_path is None else thresholds_path
    path = FROZEN_PATH if frozen_path is None else frozen_path
    root = REPO_ROOT if repo_root is None else repo_root

    state = readiness(
        conn,
        report_path=report_path,
        thresholds_path=thresholds_path,
        frozen_path=path,
        repo_root=root,
    )
    if not state.ok:
        raise PolicyFreezeRefused(
            "the escalation-policy freeze is not ready; nothing was written.\n"
            + "\n".join(f"  - {check.name}: {check.detail}" for check in state.blocking)
        )

    data = load_thresholds(thresholds_path)
    block = _policy_block(
        data,
        now=now,
        report_path=report_path,
        thresholds_path=thresholds_path,
        repo_root=root,
    )
    text = path.read_text(encoding="utf-8")
    if "\npolicy:" in text:  # pragma: no cover - readiness already refused this
        raise PolicyFreezeRefused(f"{path} already holds a policy block")
    path.write_text(text.rstrip("\n") + "\n" + block, encoding="utf-8", newline="\n")
    log.info("policy freeze written to %s (tau=%.4f)", path, float(data["tau"]))

    if tag:
        # COMMIT FIRST, THEN TAG. The earlier version tagged before committing the write, so the
        # tag named the commit *before* the policy block — the one state of the repository in which
        # the frozen τ does not exist. Anyone checking out the tag got a config with no `policy:`
        # block and a verify step that could not find the thresholds the tag was supposed to pin.
        # The order is the whole guarantee here, so it is asserted below rather than assumed.
        summary = (
            f"escalation policy frozen: tau={float(data['tau']):.4f} on {data['fitted_on']} "
            f"seed {int(data['seed'])} (DEC-080)"
        )
        relative = path.relative_to(root).as_posix()
        try:
            _git(["add", "--", relative], repo_root=root)
            _git(
                [
                    "commit",
                    "-m",
                    f"chore(freeze): {summary}",
                    "--only",
                    "--",
                    relative,
                ],
                repo_root=root,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise PolicyFreezeRefused(
                f"the policy block was written to {path} but could not be committed, so nothing "
                f"was tagged: {exc}. Commit it by hand, then tag that commit as {GIT_TAG}."
            ) from exc
        commit = _git(["rev-parse", "HEAD"], repo_root=root).stdout.strip()
        log.info("committed the policy block as %s", commit[:12])

        try:
            _git(["tag", "-a", GIT_TAG, "-m", f"{summary}; commit {commit[:12]}"], repo_root=root)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise PolicyFreezeRefused(
                f"the policy block was committed as {commit[:12]} but tagging failed: {exc}. "
                f"Tag that commit as {GIT_TAG} by hand; nothing needs rewriting."
            ) from exc
        tagged = _git(["rev-list", "-n", "1", GIT_TAG], repo_root=root).stdout.strip()
        if tagged != commit:  # pragma: no cover - defensive; the bug this ordering fixes
            raise PolicyFreezeRefused(
                f"{GIT_TAG} names {tagged[:12]} but the policy block was committed as "
                f"{commit[:12]}; the tag does not name the frozen config"
            )
        log.info("tagged %s at %s", GIT_TAG, commit[:12])
    return block
