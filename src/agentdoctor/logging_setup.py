"""Logging: human-readable console + one JSON object per line in logs/agentdoctor.jsonl.

Per docs/06_technical_spec.md §7.3, each JSONL record carries time, level, module and the
optional context keys run_id / call_id / event. Secrets are never logged: callers must not put
API keys in messages, and `redact` is provided for values that might contain one.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from agentdoctor.paths import LOG_PATH, LOGS_DIR

_CONTEXT_KEYS = ("run_id", "call_id", "event", "purpose", "model")

_STD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime", "taskName"}


class JsonlFormatter(logging.Formatter):
    """Format a LogRecord as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }
        for key in _CONTEXT_KEYS:
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        # anything else passed via extra=
        for key, value in record.__dict__.items():
            if key not in _STD_ATTRS and key not in payload and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def redact(value: str | None) -> str:
    """Return a safe stand-in for a possibly secret value."""
    if not value:
        return "<unset>"
    return f"<redacted:{len(value)} chars>"


def setup_logging(level: str | int | None = None, *, jsonl: bool = True) -> logging.Logger:
    """Configure the `agentdoctor` logger once and return it."""
    if level is None:
        level = os.environ.get("AGENTDOCTOR_LOG_LEVEL", "INFO")
    if isinstance(level, str):
        level = logging.getLevelNamesMapping().get(level.upper(), logging.INFO)

    logger = logging.getLogger("agentdoctor")
    logger.setLevel(level)
    logger.propagate = False

    if any(getattr(h, "_agentdoctor", False) for h in logger.handlers):
        return logger

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)-7s %(name)s: %(message)s"))
    console._agentdoctor = True  # type: ignore[attr-defined]
    logger.addHandler(console)

    if jsonl:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(JsonlFormatter())
        file_handler._agentdoctor = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Child logger under the configured `agentdoctor` root."""
    return logging.getLogger(f"agentdoctor.{name}")
