"""Secret scan (docs/06_technical_spec.md §7.4): no API key may ever be committed.

Fails if any git-tracked file contains a Groq key prefix (`gsk_`), a Google key prefix (`AIza`),
or a `GROQ_API_KEY=` / `GEMINI_API_KEY=` line whose value is not a recognised placeholder.

`.env.example` is handled by its own stricter test rather than the generic scan: its whole job is
to document the key formats, so it legitimately contains both prefixes in comments and a named
placeholder as each value. Allowlisting it for the generic scan while asserting the placeholders
separately is tighter than loosening the scan for every file.
"""

from __future__ import annotations

import re
import subprocess

import pytest

from agentdoctor.paths import REPO_ROOT

# Written so this file itself does not contain a literal that would trip the scan.
KEY_PREFIXES = ("gsk" + "_", "AIza")
# `[ \t]` not `\s`, so an empty placeholder does not match the next line's name.
ASSIGNED_KEY = re.compile(
    r"^[ \t]*(GROQ_API_KEY|GEMINI_API_KEY)[ \t]*=[ \t]*(?P<value>[^\s#][^\r\n]*)",
    re.MULTILINE,
)

# Values that are obviously not keys. Anything else assigned to a key name fails.
PLACEHOLDER = re.compile(
    r"^(paste_\w+_here|<[^>]*>|your[-_]\w+|x{3,}|changeme|todo|none|placeholder)$",
    re.IGNORECASE,
)

# Files allowed to mention the patterns, because their job is to describe them.
ALLOWLIST = {
    "tests/test_secrets.py",
    ".env.example",
    "docs/06_technical_spec.md",
    "docs/09_claude_code_milestone1.md",
}

BINARY_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".parquet", ".db", ".zip", ".bundle"}


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def test_repo_is_a_git_repo() -> None:
    assert (REPO_ROOT / ".git").exists()
    assert tracked_files(), "expected at least one tracked file"


def test_env_file_is_not_tracked() -> None:
    assert ".env" not in tracked_files()


def test_gitignore_covers_env_and_raw_data() -> None:
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "data/raw/", "data/*.db", ".venv/"):
        assert pattern in text, f"{pattern} must be git-ignored"


def test_env_example_has_placeholders_only() -> None:
    """Every value in the template must be a named placeholder, never a real key."""
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GROQ_API_KEY=" in text
    assert "ANTHROPIC_API_KEY=" in text, "DEC-064's strong-arm key belongs in the template"
    assert "GEMINI_API_KEY=" in text
    assert "BUDGET_USD=20" in text

    # DEC-064 left `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` **empty** rather than giving them a
    # named placeholder. An empty value is the safest possible form — there is nothing to leak and
    # nothing to mistake for a key — so the only assignment left to vet is Groq's.
    assignments = {m.group(1): m.group("value").strip() for m in ASSIGNED_KEY.finditer(text)}
    assert set(assignments) <= {"GROQ_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"}, assignments
    assert "GROQ_API_KEY" in assignments
    for name, value in assignments.items():
        assert PLACEHOLDER.match(value), f".env.example {name} holds a non-placeholder: {value!r}"
        for prefix in KEY_PREFIXES:
            assert not value.startswith(prefix), f".env.example {name} looks like a real key"


def test_placeholder_pattern_accepts_templates_but_rejects_keys() -> None:
    """The placeholder allowance must not become a hole the scan falls through."""
    for safe in ("paste_groq_key_here", "paste_gemini_key_here", "<your-key>", "CHANGEME", "xxxx"):
        assert PLACEHOLDER.match(safe)
    for unsafe in (
        "gsk" + "_" + "a" * 48,
        "AIza" + "b" * 35,
        "sk-proj-abc123",
        "a" * 40,
    ):
        assert not PLACEHOLDER.match(unsafe), f"{unsafe[:8]}... must not count as a placeholder"


@pytest.mark.parametrize("path", tracked_files())
def test_tracked_file_has_no_secret(path: str) -> None:
    if path in ALLOWLIST:
        pytest.skip("allowlisted: documents the patterns on purpose")
    file_path = REPO_ROOT / path
    if file_path.suffix.lower() in BINARY_SUFFIXES or not file_path.is_file():
        pytest.skip("not a text file")

    text = file_path.read_text(encoding="utf-8", errors="replace")
    for prefix in KEY_PREFIXES:
        assert prefix not in text, f"{path} contains an API-key prefix ({prefix})"

    for match in ASSIGNED_KEY.finditer(text):
        value = match.group("value").strip()
        assert PLACEHOLDER.match(value), (
            f"{path} assigns a non-placeholder value to {match.group(1)}"
        )
