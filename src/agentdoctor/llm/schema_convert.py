"""Convert our JSON Schema into the dialect Gemini's `response_schema` accepts.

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
