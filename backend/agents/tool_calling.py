"""Turns tool schemas into Ollama's format and validates the tool calls the model returns."""

import json
from dataclasses import dataclass
from typing import Any

from backend.config import settings
from backend.tools.registry import ToolRegistry
from backend.utils.exceptions import InvalidModelOutputError


@dataclass(frozen=True)
class ToolCallRequest:
    """A tool call the model asked for, after its shape has been checked."""

    name: str
    arguments: dict[str, Any]


def build_ollama_tools(registry: ToolRegistry) -> list[dict[str, Any]]:
    """Convert registry descriptions into the 'function' format Ollama expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for spec in registry.describe()
    ]


def parse_tool_calls(response: dict[str, Any]) -> list[ToolCallRequest]:
    """Extract and shape-check tool calls from an Ollama response.

    This checks structure only. Argument values are validated later by the registry.

    Raises:
        InvalidModelOutputError: If the response has the wrong shape.
    """
    message = response.get("message")
    if not isinstance(message, dict):
        raise InvalidModelOutputError("Model response has no 'message' object.")

    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise InvalidModelOutputError("'tool_calls' must be a list.")
    if len(raw_calls) > settings.max_tool_calls:
        raise InvalidModelOutputError(
            f"Model requested {len(raw_calls)} tool calls; the limit is {settings.max_tool_calls}."
        )
    return [_parse_one(item) for item in raw_calls]


def _parse_one(item: Any) -> ToolCallRequest:
    if not isinstance(item, dict) or not isinstance(item.get("function"), dict):
        raise InvalidModelOutputError("Each tool call must contain a 'function' object.")

    function = item["function"]
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise InvalidModelOutputError("Tool call is missing a valid name.")

    arguments = function.get("arguments", {})
    # Some models return arguments as a JSON string instead of an object
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise InvalidModelOutputError(f"Arguments for '{name}' are not valid JSON.") from exc
    if not isinstance(arguments, dict):
        raise InvalidModelOutputError(f"Arguments for '{name}' must be a JSON object.")

    return ToolCallRequest(name=name, arguments=arguments)