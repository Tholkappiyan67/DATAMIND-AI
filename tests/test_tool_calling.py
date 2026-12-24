"""Tests for tool schema building and model output validation (Phase 6)."""

import pytest

from backend.agents import tool_calling
from backend.agents.tool_calling import build_ollama_tools, parse_tool_calls
from backend.tools.registry import build_default_registry
from backend.utils.exceptions import InvalidModelOutputError


def _response_with_calls(*calls) -> dict:
    return {"message": {"role": "assistant", "content": "", "tool_calls": list(calls)}}


def test_builds_one_schema_per_registered_tool():
    tools = build_ollama_tools(build_default_registry())
    assert len(tools) == 12
    assert all(tool["type"] == "function" for tool in tools)
    names = {tool["function"]["name"] for tool in tools}
    assert "execute_sql" in names


def test_parses_arguments_given_as_object():
    response = _response_with_calls(
        {"function": {"name": "calculate_statistics", "arguments": {"column": "sales"}}}
    )
    calls = parse_tool_calls(response)
    assert calls[0].name == "calculate_statistics"
    assert calls[0].arguments == {"column": "sales"}


def test_parses_arguments_given_as_json_string():
    response = _response_with_calls(
        {"function": {"name": "calculate_statistics", "arguments": '{"column": "sales"}'}}
    )
    assert parse_tool_calls(response)[0].arguments == {"column": "sales"}


def test_rejects_malformed_json_arguments():
    response = _response_with_calls(
        {"function": {"name": "calculate_statistics", "arguments": "{column: sales"}}
    )
    with pytest.raises(InvalidModelOutputError, match="not valid JSON"):
        parse_tool_calls(response)


def test_rejects_too_many_tool_calls(monkeypatch):
    monkeypatch.setattr(
        tool_calling, "settings", type("S", (), {"max_tool_calls": 1})()
    )
    response = _response_with_calls(
        {"function": {"name": "get_dataset_info", "arguments": {}}},
        {"function": {"name": "detect_duplicates", "arguments": {}}},
    )
    with pytest.raises(InvalidModelOutputError, match="limit is 1"):
        parse_tool_calls(response)


def test_unknown_tool_passes_shape_check_but_registry_rejects_it():
    response = _response_with_calls(
        {"function": {"name": "drop_everything", "arguments": {}}}
    )
    calls = parse_tool_calls(response)
    result = build_default_registry().execute(calls[0].name, _frame(), calls[0].arguments)
    assert result.status == "error"
    assert "Unknown tool" in result.error


def test_response_without_message_is_rejected():
    with pytest.raises(InvalidModelOutputError, match="no 'message'"):
        parse_tool_calls({"done": True})


def _frame():
    import pandas as pd

    return pd.DataFrame({"sales": [1.0, 2.0]})