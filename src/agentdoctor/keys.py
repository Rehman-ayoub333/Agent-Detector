"""Safe API-key status check (DEC-059).

`.env` must never be opened, printed or read into a transcript. This module is the only thing
that touches those values, and it reports nothing but a status, the first 4 characters and the
length — never the value itself. Use `agentdoctor keys` rather than looking at the file.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

PREVIEW_CHARS = 4

# DEC-064 replaced the Gemini strong arm with Anthropic. `GEMINI_API_KEY` stays in the list so a
# leftover key is still *reported* (and can be removed on purpose), but nothing calls Gemini now.
KEY_NAMES = ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")

PLACEHOLDER = re.compile(
    r"^(paste_\w+_here|<[^>]*>|your[-_]\w+|x{3,}|changeme|todo|none|placeholder)$",
    re.IGNORECASE,
)

# Shapes we expect, so a wrong credential type is caught before money is spent against it.
# Checked as a prefix only; the value is never shown or stored.
#
# Gemini accepts two prefixes: the long-standing 4-character one documented in `.env.example`,
# and the shorter `AQ.` form that AI Studio issues now. A 53-character `AQ.` key was verified
# working against `gemini-4-hydrogen` on 11 Dec 2026. The checker warned about that prefix at
# first, which was a false alarm, so both are listed: a check that cries wolf is worse than no
# check, because it trains you to ignore it.
EXPECTED: dict[str, tuple[tuple[str, ...], int, int]] = {
    "GROQ_API_KEY": (("gsk" + "_",), 50, 70),
    # Anthropic keys are `sk-ant-` followed by a long opaque body (DEC-064). The window is wide
    # on purpose: a shape check exists to catch a pasted *wrong credential type*, not to police
    # a length the provider may change.
    "ANTHROPIC_API_KEY": (("sk-" + "ant-",), 40, 200),
    "GEMINI_API_KEY": (("AIz" + "a", "AQ."), 35, 60),
}


@dataclass(frozen=True)
class KeyStatus:
    """What can safely be said about one key."""

    name: str
    state: str  # "set" | "missing" | "placeholder"
    preview: str = ""
    length: int = 0
    shape_ok: bool = True
    note: str = ""

    @property
    def usable(self) -> bool:
        return self.state == "set"

    def describe(self) -> str:
        if self.state == "missing":
            return f"{self.name}: missing"
        if self.state == "placeholder":
            return f"{self.name}: still a placeholder"
        line = f"{self.name}: set, starts {self.preview!r}, length {self.length}"
        if not self.shape_ok:
            line += f"  <-- {self.note}"
        return line


def check_key(name: str, value: str | None) -> KeyStatus:
    """Classify one key's value without revealing it."""
    if value is None or not value.strip():
        return KeyStatus(name=name, state="missing")
    value = value.strip()
    if PLACEHOLDER.match(value):
        return KeyStatus(name=name, state="placeholder")

    preview = value[:PREVIEW_CHARS]
    expected = EXPECTED.get(name)
    shape_ok = True
    note = ""
    if expected is not None:
        prefixes, low, high = expected
        if not any(value.startswith(prefix) for prefix in prefixes):
            shape_ok = False
            note = (
                f"unexpected prefix; a {name.split('_')[0].title()} key starts with one of the "
                f"{len(prefixes)} prefix(es) this project has seen — check you copied an API key "
                "and not some other credential"
            )
        elif not low <= len(value) <= high:
            shape_ok = False
            note = f"unexpected length; expected roughly {low}-{high} characters"

    return KeyStatus(
        name=name,
        state="set",
        preview=preview,
        length=len(value),
        shape_ok=shape_ok,
        note=note,
    )


def check_keys(names: tuple[str, ...] = KEY_NAMES) -> list[KeyStatus]:
    """Check every key from the environment. `.env` must already be loaded."""
    return [check_key(name, os.environ.get(name)) for name in names]


def print_key_status(names: tuple[str, ...] = KEY_NAMES) -> list[KeyStatus]:
    """`agentdoctor keys`. Prints statuses only, never values (DEC-059)."""
    from agentdoctor.cli import load_env

    load_env()
    statuses = check_keys(names)

    print("=== API KEY STATUS (values are never printed, DEC-059) ===")
    for status in statuses:
        print(status.describe())

    budget = os.environ.get("BUDGET_USD", "<unset>")
    print(f"BUDGET_USD: {budget}")

    missing = [s.name for s in statuses if not s.usable]
    if missing:
        print(f"\nnot usable yet: {', '.join(missing)} — add them to .env")
    bad_shape = [s for s in statuses if s.usable and not s.shape_ok]
    if bad_shape:
        print("\nwarning: a key does not have the expected shape, so it may be the wrong")
        print("credential type. Check it before running anything that spends money.")
    return statuses
