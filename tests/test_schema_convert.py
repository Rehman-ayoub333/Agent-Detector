"""Tests for the Gemini `response_schema` converter (found necessary by the live smoke test)."""

from __future__ import annotations

import pytest

from agentdoctor.llm.schema_convert import UnsupportedSchemaKeyword, to_gemini_schema
from agentdoctor.schema import DIAGNOSER_JSON_SCHEMA


def test_nullable_union_becomes_a_single_type_plus_nullable() -> None:
    """The exact shape that crashed the SDK: {"type": ["string", "null"]}."""
    assert to_gemini_schema({"type": ["string", "null"]}) == {
        "type": "string",
        "nullable": True,
    }
    assert to_gemini_schema({"type": ["integer", "null"]}) == {
        "type": "integer",
        "nullable": True,
    }


def test_a_plain_type_is_left_alone() -> None:
    assert to_gemini_schema({"type": "string"}) == {"type": "string"}
    assert "nullable" not in to_gemini_schema({"type": "boolean"})


def test_camel_case_keywords_are_renamed() -> None:
    converted = to_gemini_schema(
        {"type": "array", "items": {"type": "integer"}, "maxItems": 3}
    )
    assert converted == {"type": "array", "items": {"type": "integer"}, "max_items": 3}

    assert to_gemini_schema({"type": "string", "maxLength": 400}) == {
        "type": "string",
        "max_length": 400,
    }


def test_unsupported_keywords_are_dropped_not_renamed() -> None:
    converted = to_gemini_schema(
        {"type": "object", "additionalProperties": False, "title": "x", "properties": {}}
    )
    assert "additionalProperties" not in converted
    assert "title" not in converted
    assert converted["type"] == "object"


def test_an_unknown_keyword_raises_instead_of_being_dropped() -> None:
    """A silently dropped constraint is worse than a loud failure."""
    with pytest.raises(UnsupportedSchemaKeyword, match="unsupported JSON Schema keyword"):
        to_gemini_schema({"type": "string", "pattern": "^a+$"})
    with pytest.raises(UnsupportedSchemaKeyword, match="unsupported JSON Schema keyword"):
        to_gemini_schema({"type": "number", "exclusiveMinimum": 0})


def test_a_union_of_two_real_types_raises() -> None:
    with pytest.raises(UnsupportedSchemaKeyword, match="exactly one non-null type"):
        to_gemini_schema({"type": ["string", "integer"]})
    with pytest.raises(UnsupportedSchemaKeyword, match="exactly one non-null type"):
        to_gemini_schema({"type": ["null"]})


def test_conversion_is_recursive_through_properties_and_items() -> None:
    converted = to_gemini_schema(
        {
            "type": "object",
            "properties": {
                "a": {"type": ["string", "null"]},
                "b": {"type": "array", "items": {"type": ["integer", "null"]}},
            },
        }
    )
    assert converted["properties"]["a"] == {"type": "string", "nullable": True}
    assert converted["properties"]["b"]["items"] == {"type": "integer", "nullable": True}


def test_the_real_diagnoser_schema_converts_cleanly() -> None:
    converted = to_gemini_schema(DIAGNOSER_JSON_SCHEMA)

    assert converted["type"] == "object"
    assert "additionalProperties" not in converted
    assert set(converted["required"]) == set(DIAGNOSER_JSON_SCHEMA["required"])

    properties = converted["properties"]
    assert properties["agent"] == {"type": "string", "nullable": True}
    assert properties["step"] == {"type": "integer", "nullable": True}
    assert properties["failure_type"]["enum"] == (
        DIAGNOSER_JSON_SCHEMA["properties"]["failure_type"]["enum"]
    )
    assert properties["confidence"] == {"type": "number", "minimum": 0, "maximum": 1}
    assert properties["evidence_steps"] == {
        "type": "array",
        "items": {"type": "integer"},
        "max_items": 3,
    }
    assert properties["explanation"] == {"type": "string", "max_length": 400}
    assert properties["abstain"] == {"type": "boolean"}


def test_converted_schema_has_no_camel_case_left() -> None:
    def walk(node: dict) -> None:
        for key, value in node.items():
            assert key == key.lower(), f"{key} is not snake_case"
            if isinstance(value, dict):
                walk(value)

    walk(to_gemini_schema(DIAGNOSER_JSON_SCHEMA))
