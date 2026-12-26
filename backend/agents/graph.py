"""LangGraph workflow: plan -> act -> plan -> ... -> finalize.

The model proposes tool calls. The registry validates and runs them.
The loop stops when the model stops asking for tools or the call limit is reached.
"""

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd
from langgraph.graph import END, StateGraph

from backend.agents.prompts import SYSTEM_PROMPT
from backend.agents.router import fallback_plan, quick_plan
from backend.agents.state import AgentState
from backend.agents.tool_calling import build_ollama_tools, parse_tool_calls
from backend.config import settings
from backend.services.llm_service import OllamaClient
from backend.tools.registry import ToolRegistry, build_default_registry
from backend.utils.exceptions import InvalidModelOutputError, LLMUnavailableError
from backend.utils.logger import get_logger

logger = get_logger(__name__)

MAX_QUESTION_CHARS = 1000
NO_ANSWER_MESSAGE = (
    "I could not answer this question with the available analytical tools. "
    "Try asking about row counts, missing values, duplicates, statistics for a "
    "numeric column, correlations, or totals by group."
)


@dataclass(frozen=True)
class AgentAnswer:
    answer: str
    steps: list[dict[str, Any]]
    fallback_used: bool
    notes: list[str]


def build_agent_graph(
    frame: pd.DataFrame,
    registry: ToolRegistry,
    llm: Any,
    max_tool_calls: int,
    fast: bool = False,
):
    """Compile the workflow. Dependencies are passed in, so tests can supply fakes."""
    tools = build_ollama_tools(registry)

    def plan(state: AgentState) -> dict[str, Any]:
        if state["fallback_used"]:
            return {"pending_calls": []}
        if fast and state["step_count"] == 0:
            quick = quick_plan(state["question"], frame)
            if quick:
                note = "Answered by keyword rules, without the model."
                return {"pending_calls": quick, "notes": [note]}
        try:
            response = llm.chat(state["messages"], tools)
            calls = parse_tool_calls(response)
        except (LLMUnavailableError, InvalidModelOutputError) as exc:
            logger.warning("Model planning failed: %s", exc)
            if state["step_count"] > 0:
                return {
                    "pending_calls": [],
                    "notes": [f"Stopped early because of a model error: {exc}"],
                }
            return {
                "pending_calls": fallback_plan(state["question"], frame),
                "fallback_used": True,
                "notes": [f"Model unavailable or invalid ({exc}). Used the deterministic router."],
            }
        return {"pending_calls": calls, "messages": [response["message"]]}

    def act(state: AgentState) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = []
        executed = 0
        for call in state["pending_calls"]:
            if state["step_count"] + executed >= max_tool_calls:
                break
            result = registry.execute(call.name, frame, call.arguments)
            executed += 1
            payload = result.model_dump()
            steps.append({**payload, "arguments": call.arguments})
            messages.append({"role": "tool", "content": json.dumps(payload, default=str)})
        return {
            "steps": steps,
            "messages": messages,
            "pending_calls": [],
            "step_count": state["step_count"] + executed,
        }

    def finalize(state: AgentState) -> dict[str, Any]:
        return {"final_answer": _compose_answer(state["steps"])}

    def after_plan(state: AgentState) -> str:
        return "act" if state["pending_calls"] else "finalize"

    def after_act(state: AgentState) -> str:
        succeeded = all(step["status"] == "ok" for step in state["steps"])
        if fast and succeeded:
            return "finalize"
        if state["fallback_used"] or state["step_count"] >= max_tool_calls:
            return "finalize"
        return "plan"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_node("finalize", finalize)
    graph.set_entry_point("plan")
    graph.add_conditional_edges("plan", after_plan, {"act": "act", "finalize": "finalize"})
    graph.add_conditional_edges("act", after_act, {"plan": "plan", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile()


def answer_question(
    question: str,
    frame: pd.DataFrame,
    llm: Any = None,
    registry: ToolRegistry | None = None,
    max_tool_calls: int | None = None,
    fast: bool = False,
) -> AgentAnswer:
    """Run the agent on one question and return the answer with its execution steps."""
    cleaned = question.strip()
    if not cleaned or len(cleaned) > MAX_QUESTION_CHARS:
        raise ValueError(f"Question must be 1 to {MAX_QUESTION_CHARS} characters.")

    limit = max_tool_calls if max_tool_calls is not None else settings.max_tool_calls
    graph = build_agent_graph(
        frame,
        registry or build_default_registry(),
        llm or OllamaClient(),
        limit,
        fast,
    )
    final = graph.invoke({
        "question": cleaned,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": cleaned},
        ],
        "pending_calls": [],
        "steps": [],
        "notes": [],
        "step_count": 0,
        "fallback_used": False,
        "final_answer": "",
    })

    notes = list(final["notes"])
    if final["step_count"] >= limit:
        notes.append(f"Stopped at the tool-call limit of {limit}.")
    return AgentAnswer(
        answer=final["final_answer"],
        steps=final["steps"],
        fallback_used=final["fallback_used"],
        notes=notes,
    )


def _compose_answer(steps: list[dict[str, Any]]) -> str:
    """Build the answer from tool outputs only. No model text is used for numbers."""
    if not steps:
        return NO_ANSWER_MESSAGE
    lines = []
    for step in steps:
        if step["status"] == "ok":
            lines.append(f"- {step['tool_name']}: {json.dumps(step['data'], default=str)}")
        else:
            lines.append(f"- {step['tool_name']} failed: {step['error']}")
    return "Results computed from the dataset:\n" + "\n".join(lines)