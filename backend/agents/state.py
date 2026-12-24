"""Shared state passed between LangGraph nodes."""

import operator
from typing import Annotated, Any, TypedDict

from backend.agents.tool_calling import ToolCallRequest


class AgentState(TypedDict):
    question: str
    # operator.add means each node's list is appended to the existing list
    messages: Annotated[list[dict[str, Any]], operator.add]
    pending_calls: list[ToolCallRequest]
    steps: Annotated[list[dict[str, Any]], operator.add]
    notes: Annotated[list[str], operator.add]
    step_count: int
    fallback_used: bool
    final_answer: str