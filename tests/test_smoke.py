"""Task 1 smoke tests: the package imports and the CLI works."""

from __future__ import annotations

import subprocess
import sys

import pytest

import agentdoctor
from agentdoctor.cli import build_parser, main


def test_package_imports() -> None:
    assert agentdoctor.__version__


def test_subpackages_import() -> None:
    for name in ("data", "llm", "baselines", "scorer", "diagnose", "router", "eval"):
        __import__(f"agentdoctor.{name}")


def test_paths_point_at_the_repo_root() -> None:
    from agentdoctor.paths import DOCS_DIR, REPO_ROOT

    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (DOCS_DIR / "decisions.md").is_file()


def test_cli_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "agentdoctor" in capsys.readouterr().out


def test_cli_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage:" in capsys.readouterr().out


def test_cli_declares_the_milestone1_commands() -> None:
    help_text = build_parser().format_help()
    for command in ("data", "budget", "baselines", "eval"):
        assert command in help_text


def test_router_fit_refuses_a_test_set_without_touching_the_database(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`router fit` stopped being a stub on 20 Dec 2026; it now refuses instead of exiting 3.

    `--set testA` is checked before anything is opened, so this asserts the refusal *and* that the
    refusal happens before a test label could be read (DEC-060). Exercised through `main` because
    the exit code is what a scheduled job sees.
    """
    assert main(["router", "fit", "--set", "testA"]) == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out and "DEC-060" in out


def test_module_entry_point_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "agentdoctor", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "usage:" in result.stdout
