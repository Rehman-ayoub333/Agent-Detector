"""DEC-059: the key check must never reveal a value."""

from __future__ import annotations

import pytest

from agentdoctor.keys import KEY_NAMES, check_key, check_keys, print_key_status

GROQ_LIKE = "gsk" + "_" + "a" * 52  # 56 chars, the real shape
GEMINI_LIKE = "AIz" + "a" + "b" * 35  # 39 chars, the real shape
ANTHROPIC_LIKE = "sk-" + "ant-api03-" + "c" * 95  # 108 chars, the real shape (DEC-064)


def test_missing_and_placeholder_states() -> None:
    assert check_key("GROQ_API_KEY", None).state == "missing"
    assert check_key("GROQ_API_KEY", "").state == "missing"
    assert check_key("GROQ_API_KEY", "   ").state == "missing"
    assert check_key("GROQ_API_KEY", "paste_groq_key_here").state == "placeholder"
    assert check_key("GEMINI_API_KEY", "<your-key>").state == "placeholder"

    for state in ("missing", "placeholder"):
        status = check_key("GROQ_API_KEY", None if state == "missing" else "paste_x_here")
        assert status.usable is False
        assert status.length == 0
        assert status.preview == ""


def test_a_well_shaped_key_is_reported_without_its_value() -> None:
    status = check_key("GROQ_API_KEY", GROQ_LIKE)

    assert status.state == "set"
    assert status.usable is True
    assert status.shape_ok is True
    assert status.length == 56
    assert len(status.preview) == 4
    # the one safety property that matters
    assert GROQ_LIKE not in status.describe()
    assert GROQ_LIKE[4:] not in status.describe()


def test_describe_never_contains_more_than_four_characters_of_the_key() -> None:
    status = check_key("GEMINI_API_KEY", GEMINI_LIKE)
    text = status.describe()

    assert GEMINI_LIKE[:4] in text
    assert GEMINI_LIKE[:5] not in text, "at most 4 characters may be shown"


def test_both_real_gemini_prefixes_are_accepted() -> None:
    """`AQ.` keys are what AI Studio issues now; one was verified working on 11 Dec 2026.

    The checker flagged that prefix at first, which was a false alarm. A check that cries wolf
    trains you to ignore it, so both accepted prefixes are asserted here.
    """
    legacy = check_key("GEMINI_API_KEY", GEMINI_LIKE)
    current = check_key("GEMINI_API_KEY", "AQ.Ab8" + "c" * 47)  # 53 chars, the verified shape

    assert legacy.shape_ok is True
    assert current.shape_ok is True
    assert current.length == 53
    assert current.note == ""


def test_a_genuinely_wrong_prefix_is_flagged() -> None:
    status = check_key("GEMINI_API_KEY", "sk-proj-" + "c" * 40)

    assert status.state == "set"
    assert status.shape_ok is False
    assert "prefix" in status.note
    assert status.usable is True, "it is present; it is just probably the wrong credential"


def test_wrong_length_is_flagged() -> None:
    status = check_key("GROQ_API_KEY", "gsk" + "_" + "a" * 5)

    assert status.shape_ok is False
    assert "length" in status.note


def test_unknown_key_name_has_no_shape_expectation() -> None:
    status = check_key("SOME_OTHER_KEY", "whatever-value")
    assert status.state == "set"
    assert status.shape_ok is True


def test_check_keys_covers_every_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEC-064 added `ANTHROPIC_API_KEY`; `GEMINI_API_KEY` is still reported, just unused."""
    monkeypatch.setenv("GROQ_API_KEY", GROQ_LIKE)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_LIKE)
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_LIKE)

    statuses = {status.name: status for status in check_keys()}

    assert set(statuses) == set(KEY_NAMES)
    assert all(status.usable and status.shape_ok for status in statuses.values())


def test_print_key_status_prints_no_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", GROQ_LIKE)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_LIKE)
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_LIKE)
    monkeypatch.setattr("agentdoctor.cli.load_env", lambda: None)

    print_key_status()
    out = capsys.readouterr().out

    assert "set, starts" in out
    assert GROQ_LIKE not in out
    assert GEMINI_LIKE not in out
    # no run of more than 4 key characters may appear
    assert GROQ_LIKE[:8] not in out
    assert GEMINI_LIKE[:8] not in out
