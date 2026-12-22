"""Enforce the all-at-once freeze (DEC-069).

`configs/frozen.yaml` records the sha256 of every prompt file and the settings a frozen result was
produced under. This module is what makes that record binding rather than decorative:

* `verify()` re-hashes the prompt files and compares the live config against the frozen settings;
* `run_arm` calls it before spending anything, so a drifted repository cannot produce a number
  that looks frozen but is not;
* `tests/test_freeze.py` calls it too, so an edit to a prompt breaks the test suite immediately.

Why hashes and not "we promised not to edit it": DEC-024's whole value is that a test-set number
cannot have been tuned, and that claim is only worth as much as its enforcement. A hash check is
cheap and leaves no room for an honest mistake.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from agentdoctor.logging_setup import get_logger
from agentdoctor.paths import CONFIGS_DIR, REPO_ROOT

log = get_logger("freeze")

FROZEN_PATH = CONFIGS_DIR / "frozen.yaml"


class FreezeViolation(RuntimeError):
    """The repository no longer matches `configs/frozen.yaml`.

    Raised rather than warned about: a run that proceeds on a drifted prompt produces a number
    that cannot be compared with anything, and finding that out afterwards costs real money.
    """


@dataclass
class FreezeReport:
    """What `verify` found."""

    freeze_id: str = ""
    frozen_at: str = ""
    checked: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def describe(self) -> str:
        head = f"freeze {self.freeze_id or '(none)'} of {self.frozen_at or '(unknown)'}"
        if self.ok:
            return f"{head}: OK, {len(self.checked)} file(s) match their frozen hash"
        lines = [f"{head}: {len(self.violations)} VIOLATION(S)"]
        lines.extend(f"  - {violation}" for violation in self.violations)
        return "\n".join(lines)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_freeze(path: Path | None = None) -> dict:
    """Read `configs/frozen.yaml`. Returns `{}` when nothing has been frozen yet."""
    from agentdoctor.llm.pricing import load_yaml

    path = FROZEN_PATH if path is None else path
    if not path.is_file():
        return {}
    return load_yaml(path)


def is_frozen(path: Path | None = None) -> bool:
    return bool(load_freeze(path).get("prompts"))


def verify(
    path: Path | None = None,
    *,
    repo_root: Path | None = None,
    check_settings: bool = True,
) -> FreezeReport:
    """Re-hash the frozen prompts and compare the live config with the frozen settings."""
    frozen = load_freeze(path)
    report = FreezeReport(
        freeze_id=str(frozen.get("freeze_id", "")),
        frozen_at=str(frozen.get("frozen_at", "")),
    )
    if not frozen.get("prompts"):
        report.violations.append(
            "configs/frozen.yaml records no prompts; nothing is frozen yet (DEC-024)"
        )
        return report

    root = REPO_ROOT if repo_root is None else repo_root

    # `models` is checked exactly like `prompts` (DEC-073): the trained scorer is a frozen object
    # because its recall is quoted in four reports and in the paper draft, and the only way to
    # repopulate `step_scores` used to be a retrain that overwrote it.
    # The policy freeze's two calibration artefacts are hashed into the `policy:` block by
    # `policy freeze` for exactly one reason: so that tau stays re-derivable from bytes a reader
    # can check. That claim is only true if something re-checks them, and until 22 Dec 2026 nothing
    # did - `verify` read `prompts` and `models` only, so the curve and the thresholds could have
    # been edited after the freeze without a single complaint. They are checked here now.
    sections: list[tuple[str, dict, str]] = [
        (
            "prompts",
            frozen.get("prompts") or {},
            "DEC-024 does not allow editing a frozen prompt; add a new version instead.",
        ),
        (
            "models",
            frozen.get("models") or {},
            "DEC-073 freezes the scorer artefact. Repopulate `step_scores` with "
            "`agentdoctor scorer score`, which loads this model instead of retraining it; a "
            "genuine retrain is a new scorer version with a new DEC.",
        ),
        (
            "policy.artefacts",
            ((frozen.get("policy") or {}).get("artefacts") or {}),
            "DEC-080 pins the escalation policy to these exact bytes: tau is derivable from them "
            "and from nothing else in the config. Re-running `agentdoctor router fit` rewrites "
            "them (its timestamp alone changes the hash), which is why it must not be re-run "
            "after the freeze. Restore the tagged version, or freeze a new policy with a new DEC.",
        ),
    ]
    for _section, entries, hint in sections:
        for relative, entry in entries.items():
            target = root / relative
            report.checked.append(relative)
            if not target.is_file():
                report.violations.append(f"{relative} is frozen but missing from the repository")
                continue
            actual = sha256_of(target)
            expected = str(entry.get("sha256", ""))
            if actual != expected:
                report.violations.append(
                    # Plain ASCII on purpose: this message is read on a console that may not be
                    # UTF-8, and a mangled character in a failure message costs trust exactly when
                    # something has already gone wrong.
                    f"{relative} has changed since the freeze: expected sha256 "
                    f"{expected[:12]}..., found {actual[:12]}... "
                    f"({target.stat().st_size} bytes). {hint}"
                )

    # A prompt file that appeared after the freeze is a violation too: using it would mean running
    # on text the freeze never covered.
    known = set(frozen.get("prompts") or {}) | set(frozen.get("not_prompts") or [])
    prompts_dir = root / "prompts"
    if prompts_dir.is_dir():
        for found in sorted(prompts_dir.rglob("*")):
            if not found.is_file():
                continue
            relative = found.relative_to(root).as_posix()
            if relative not in known:
                report.violations.append(
                    f"{relative} exists under prompts/ but is not in the freeze. Record it in "
                    "configs/frozen.yaml (or in `not_prompts`) before using it."
                )

    if check_settings:
        report.violations.extend(_settings_violations(frozen))

    return report


def _settings_violations(frozen: dict) -> list[str]:
    """Compare the frozen settings with the live config (DEC-061, DEC-065, DEC-067)."""
    from agentdoctor.diagnose.trim import (
        CAP_ESTIMATED_TOKENS,
        CAP_METERED_TOKENS,
        TEMPLATE_OVERHEAD_TOKENS,
    )
    from agentdoctor.llm.client import (
        MAX_ATTEMPTS,
        MAX_BACKOFF_SECONDS,
        MAX_JSON_REPAIRS,
    )
    from agentdoctor.llm.pricing import load_models, model_for_role, pacing_seconds
    from agentdoctor.scorer.width import K_FLOOR, K_RATIO

    settings = frozen.get("settings") or {}
    out: list[str] = []

    load_models.cache_clear()
    live_roles = (load_models().get("roles") or {})
    for role, expected in (settings.get("roles") or {}).items():
        try:
            model, _, params = model_for_role(role)
        except KeyError:
            out.append(f"role {role!r} was frozen but no longer exists in configs/models.yaml")
            continue
        if model != expected.get("model"):
            out.append(
                f"role {role!r} was frozen on {expected.get('model')!r} but now resolves to "
                f"{model!r}"
            )
        for key in ("max_output_tokens", "effort", "temperature", "strict_json_schema"):
            if key in expected and params.get(key) != expected[key]:
                out.append(
                    f"role {role!r} {key} was frozen at {expected[key]!r} but is now "
                    f"{params.get(key)!r} (DEC-061 freezes these with the prompt)"
                )
        if "batch" in expected:
            actual_batch = bool((live_roles.get(role) or {}).get("batch", False))
            if actual_batch != bool(expected["batch"]):
                out.append(
                    f"role {role!r} batch transport was frozen at {expected['batch']} but is now "
                    f"{actual_batch}"
                )

    retries = settings.get("retries") or {}
    live_retries = {
        "max_attempts": MAX_ATTEMPTS,
        "max_json_repairs": MAX_JSON_REPAIRS,
        "max_backoff_seconds": MAX_BACKOFF_SECONDS,
    }
    for key, expected_value in retries.items():
        if key in live_retries and live_retries[key] != expected_value:
            out.append(f"{key} was frozen at {expected_value} but is now {live_retries[key]}")

    for key, expected_value in (settings.get("pacing") or {}).items():
        actual = pacing_seconds().get(key)
        if actual != expected_value:
            out.append(f"pacing {key} was frozen at {expected_value} but is now {actual}")

    cap = settings.get("prompt_cap") or {}
    live_cap = {
        "metered_tokens": CAP_METERED_TOKENS,
        "estimated_tokens": CAP_ESTIMATED_TOKENS,
        "template_overhead_tokens": TEMPLATE_OVERHEAD_TOKENS,
    }
    for key, expected_value in cap.items():
        if key in live_cap and live_cap[key] != expected_value:
            out.append(
                f"prompt cap {key} was frozen at {expected_value} but is now {live_cap[key]} "
                "(DEC-065)"
            )

    width = settings.get("filter_width") or {}
    live_width = {"ratio": K_RATIO, "floor": K_FLOOR}
    for key, expected_value in width.items():
        if key in live_width and live_width[key] != expected_value:
            out.append(
                f"filter width {key} was frozen at {expected_value} but is now {live_width[key]} "
                "(DEC-067)"
            )
    return out


def require_frozen(path: Path | None = None, *, repo_root: Path | None = None) -> FreezeReport:
    """Verify, and raise `FreezeViolation` if anything drifted. Called before any paid run."""
    report = verify(path, repo_root=repo_root)
    if not report.ok:
        raise FreezeViolation(report.describe())
    log.info(
        "freeze %s verified: %d file(s)",
        report.freeze_id,
        len(report.checked),
        extra={"event": "freeze_ok", "freeze_id": report.freeze_id},
    )
    return report
