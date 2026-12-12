"""Convert our JSON Schema into the dialects the providers' structured-output modes accept.

Two converters live here, `to_gemini_schema` (kept for the retired Gemini arms and its tests) and
`to_anthropic_schema` (DEC-064). Both follow the same rule: **raise on an unknown keyword rather
than drop it**, so a constraint can never go missing silently.

Gemini's dialect is documented below. Anthropic's structured outputs accept standard JSON Schema
but not every keyword — see `to_anthropic_schema`.

The two dialects differ in ways that matter to us:

* **Nullability.** JSON Schema writes `"type": ["string", "null"]`; Gemini wants a single type plus
  `nullable: true`. Passing the union form raises `AttributeError: 'list' object has no attribute
  'upper'` from deep inside the SDK's enum parsing — found by the live smoke test.
* **Key names.** Gemini uses snake_case (`max_items`, `max_length`).
* **Unsupported keywords.** `additionalProperties` has no Gemini equivalent and is dropped.

The converter **raises on any keyword it does not know**, instead of dropping it. A silently
dropped constraint would mean the model is no longer held to the schema we think we validated
against, which is worse than a loud failure at startup.
"""

from __future__ import annotations

from typing import Any

# JSON Schema keyword -> Gemini field name. Anything outside this map is an error.
RENAMED = {
    "maxItems": "max_items",
    "minItems": "min_items",
    "maxLength": "max_length",
    "minLength": "min_length",
    "propertyOrdering": "property_ordering",
}

PASSED_THROUGH = frozenset(
    {"type", "enum", "items", "properties", "required", "minimum", "maximum", "description",
     "format", "nullable"}
)

# Keywords Gemini has no equivalent for. Dropping these is safe: they constrain what the model may
# *add*, and our own pydantic validation still rejects extra fields after the call.
DROPPED = frozenset({"additionalProperties", "$schema", "title", "default"})


class UnsupportedSchemaKeyword(ValueError):
    """A JSON Schema keyword we have not taught the converter about."""


def _convert_type(value: Any) -> tuple[str, bool]:
    """Return (single type, nullable). Handles the `["string", "null"]` union form."""
    if isinstance(value, str):
        return value, False
    if isinstance(value, list):
        non_null = [item for item in value if item != "null"]
        if len(non_null) != 1:
            raise UnsupportedSchemaKeyword(
                f"Gemini needs exactly one non-null type, got {value!r}"
            )
        return non_null[0], len(non_null) != len(value)
    raise UnsupportedSchemaKeyword(f"cannot read type {value!r}")


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert one JSON Schema node, recursively."""
    out: dict[str, Any] = {}

    for key, value in schema.items():
        if key in DROPPED:
            continue

        name = RENAMED.get(key, key)
        if name not in PASSED_THROUGH and name not in RENAMED.values():
            raise UnsupportedSchemaKeyword(
                f"unsupported JSON Schema keyword {key!r} for Gemini response_schema; "
                "teach schema_convert.py about it rather than letting it be dropped"
            )

        if key == "type":
            type_name, nullable = _convert_type(value)
            out["type"] = type_name
            if nullable:
                out["nullable"] = True
        elif key == "properties":
            out["properties"] = {
                prop: to_gemini_schema(subschema) for prop, subschema in value.items()
            }
        elif key == "items":
            out["items"] = to_gemini_schema(value)
        else:
            out[name] = value

    return out


# --------------------------------------------------------------------------- Anthropic


# Keywords Anthropic's structured outputs accept as-is.
ANTHROPIC_PASSED_THROUGH = frozenset(
    {
        "type",
        "enum",
        "const",
        "items",
        "properties",
        "required",
        "description",
        "format",
        "anyOf",
        "allOf",
        "$ref",
        "$defs",
        "additionalProperties",
    }
)

# Keywords Anthropic's structured outputs do **not** support: numerical constraints, string
# length constraints and array-size constraints (its docs list these as unsupported, and the
# SDK's own pydantic path strips them for the same reason).
#
# Dropping them is safe here and is checked rather than assumed: every one of them is also
# expressed on the `Diagnosis` pydantic model (`confidence` 0..1, `evidence_steps` max 3,
# `explanation` max 400 chars), which validates **after** the call, so a reply that breaks one is
# still rejected. `tests/test_llm_anthropic.py` asserts that correspondence.
ANTHROPIC_DROPPED = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "uniqueItems",
        "propertyOrdering",
        "$schema",
        "title",
        "default",
    }
)


def to_anthropic_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert one JSON Schema node for Anthropic structured outputs, recursively.

    Two transforms, both found in the DEC-064 switch:

    * **Nullability.** `{"type": ["string", "null"]}` becomes
      `{"anyOf": [{"type": "string"}, {"type": "null"}]}`. The union form is not in Anthropic's
      supported-keyword list, while `anyOf` is, so the union is rewritten rather than risked.
    * **Unsupported constraints** (`ANTHROPIC_DROPPED`) are removed, because the API rejects a
      schema that carries them. Our pydantic model re-checks every one of them after the call.

    `additionalProperties: false` and `required` are kept: Anthropic *needs* both.
    """
    out: dict[str, Any] = {}

    for key, value in schema.items():
        if key in ANTHROPIC_DROPPED:
            continue
        if key not in ANTHROPIC_PASSED_THROUGH:
            raise UnsupportedSchemaKeyword(
                f"unsupported JSON Schema keyword {key!r} for Anthropic structured outputs; "
                "teach schema_convert.py about it rather than letting it be dropped"
            )

        if key == "type" and isinstance(value, list):
            variants = [{"type": name} for name in value]
            if not variants:
                raise UnsupportedSchemaKeyword("empty type union")
            out["anyOf"] = variants
        elif key == "properties":
            out["properties"] = {
                prop: to_anthropic_schema(subschema) for prop, subschema in value.items()
            }
        elif key == "items":
            out["items"] = to_anthropic_schema(value)
        elif key in {"anyOf", "allOf"}:
            out[key] = [to_anthropic_schema(item) for item in value]
        elif key == "$defs":
            out[key] = {name: to_anthropic_schema(item) for name, item in value.items()}
        else:
            out[key] = value

    return out
