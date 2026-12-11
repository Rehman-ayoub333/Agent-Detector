"""Secret scan (docs/06_technical_spec.md §7.4): no API key may ever be committed.

Fails if any git-tracked file contains a Groq key prefix (`gsk_`), a Google key prefix (`AIza`),
or a `GROQ_API_KEY=` / `GEMINI_API_KEY=` line with a non-empty value.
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

# Files allowed to mention the patterns, because their job is to describe them.
ALLOWLIST = {
    "tests/test_secrets.py",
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
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GROQ_API_KEY=" in text
    assert "GEMINI_API_KEY=" in text
    assert ASSIGNED_KEY.search(text) is None, ".env.example must not hold a real value"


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

    match = ASSIGNED_KEY.search(text)
    assert match is None, f"{path} assigns a value to {match.group(1) if match else ''}"
