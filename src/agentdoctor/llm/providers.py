"""Provider wrappers. The only two places that talk to an API.

Both return the same `ProviderResponse`, so `client.py` has one code path, and both raise the same
two exceptions so retry logic does not care which provider failed.

API keys are read from the environment and never logged (06 §7.5).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from agentdoctor.logging_setup import get_logger

log = get_logger("llm.providers")

SCHEMA_NAME = "diagnosis"


class MissingApiKey(RuntimeError):
    """The provider's key is not in the environment. `.env` holds keys; nothing else does."""


class RateLimited(RuntimeError):
    """HTTP 429. `retry_after` is seconds, from the response header when the provider sends one."""

    def __init__(self, message: str, retry_after: float | None = None, status: int = 429) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status = status


class ProviderError(RuntimeError):
    """Any other provider failure. `status` is the HTTP status when known."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def is_retryable(self) -> bool:
        return self.status is not None and 500 <= self.status < 600


@dataclass
class ProviderResponse:
    """One successful completion."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    name: str

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None,
        params: dict[str, Any],
        seed: int | None,
    ) -> ProviderResponse: ...


def _retry_after_from(exc: Exception) -> float | None:
    """Pull `retry-after` out of whatever shape the SDK exception has."""
    for attribute in ("response", "http_response"):
        response = getattr(exc, attribute, None)
        headers = getattr(response, "headers", None)
        if headers:
            for header in ("retry-after", "Retry-After", "x-ratelimit-reset-requests"):
                value = headers.get(header) if hasattr(headers, "get") else None
                if value:
                    try:
                        return float(str(value).rstrip("s"))
                    except ValueError:
                        continue
    return None


def _status_of(exc: Exception) -> int | None:
    for attribute in ("status_code", "status", "code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def classify_error(exc: Exception) -> Exception:
    """Map an SDK exception onto `RateLimited` / `ProviderError`."""
    status = _status_of(exc)
    text = str(exc)
    if status == 429 or "rate limit" in text.lower() or "429" in text:
        return RateLimited(text, retry_after=_retry_after_from(exc), status=429)
    return ProviderError(text, status=status)


# --------------------------------------------------------------------------- Groq


@dataclass
class GroqProvider:
    """Groq chat completions with strict JSON-schema structured output."""

    name: str = "groq"
    _client: Any = None

    def client(self) -> Any:
        if self._client is None:
            key = os.environ.get("GROQ_API_KEY")
            if not key:
                raise MissingApiKey("GROQ_API_KEY is not set; put it in .env (never in git)")
            from groq import Groq

            self._client = Groq(api_key=key)
        return self._client

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None,
        params: dict[str, Any],
        seed: int | None,
    ) -> ProviderResponse:
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": params.get("temperature", 0),
            "max_completion_tokens": params.get("max_output_tokens", 800),
        }
        if seed is not None:
            request["seed"] = seed
        if schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": SCHEMA_NAME,
                    "schema": schema,
                    "strict": bool(params.get("strict_json_schema", True)),
                },
            }

        try:
            response = self.client().chat.completions.create(**request)
        except Exception as exc:
            raise classify_error(exc) from exc

        usage = getattr(response, "usage", None)
        return ProviderResponse(
            text=response.choices[0].message.content or "",
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            thinking_tokens=int(getattr(usage, "reasoning_tokens", 0) or 0),
            raw={"id": getattr(response, "id", None), "model": getattr(response, "model", None)},
        )


# --------------------------------------------------------------------------- Gemini


@dataclass
class GeminiProvider:
    """Gemini with `response_schema` and thinking level `low` (DEC-013)."""

    name: str = "gemini"
    _client: Any = None

    def client(self) -> Any:
        if self._client is None:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise MissingApiKey("GEMINI_API_KEY is not set; put it in .env (never in git)")
            from google import genai

            self._client = genai.Client(api_key=key)
        return self._client

    @staticmethod
    def split_messages(messages: list[dict[str, Any]]) -> tuple[str, str]:
        """Gemini takes the system prompt separately from the user content."""
        system = "\n\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "system"
        )
        user = "\n\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") != "system"
        )
        return system, user

    def build_config(self, schema: dict[str, Any] | None, params: dict[str, Any], system: str):
        """Build `GenerateContentConfig`, including the thinking level when the SDK supports it."""
        from google.genai import types

        config: dict[str, Any] = {
            "temperature": params.get("temperature", 0),
            "max_output_tokens": params.get("max_output_tokens", 800),
        }
        if system:
            config["system_instruction"] = system
        if schema is not None:
            from agentdoctor.llm.schema_convert import to_gemini_schema

            config["response_mime_type"] = "application/json"
            # Gemini's dialect differs from JSON Schema; see schema_convert for what and why.
            config["response_schema"] = to_gemini_schema(schema)

        level = params.get("thinking_level")
        if level:
            try:
                config["thinking_config"] = types.ThinkingConfig(thinking_level=level)
            except (TypeError, ValueError) as exc:
                # DEC-013 requires `low`. If this SDK or model will not take it, stop loudly
                # rather than quietly billing default-thinking output tokens (docs/09 task 7).
                raise ProviderError(
                    f"thinking level {level!r} rejected by the google-genai SDK ({exc}). "
                    "DEC-013 requires `low`; ask Rehman before changing it."
                ) from exc

        return types.GenerateContentConfig(**config)

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None,
        params: dict[str, Any],
        seed: int | None,
    ) -> ProviderResponse:
        system, user = self.split_messages(messages)
        config = self.build_config(schema, params, system)

        try:
            response = self.client().models.generate_content(
                model=model, contents=user, config=config
            )
        except Exception as exc:
            if isinstance(exc, ProviderError | RateLimited):
                raise
            raise classify_error(exc) from exc

        usage = getattr(response, "usage_metadata", None)
        text = getattr(response, "text", None)
        if text is None:
            text = json.dumps(getattr(response, "parsed", None))
        return ProviderResponse(
            text=text or "",
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            thinking_tokens=int(getattr(usage, "thoughts_token_count", 0) or 0),
            raw={"model_version": getattr(response, "model_version", None)},
        )


def provider_for(name: str) -> Provider:
    if name == "groq":
        return GroqProvider()
    if name == "gemini":
        return GeminiProvider()
    raise ValueError(f"unknown provider {name!r}; configs/models.yaml uses groq or gemini")
