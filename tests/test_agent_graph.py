"""Tests for the LangGraph agent. A scripted fake model replaces Ollama."""

import pandas as pd
import pytest

from backend.agents.graph import answer_question
from backend.utils.exceptions import LLMUnavailableError

FINAL_RESPONSE = {"message": {"role": "assistant", "content": "done", "tool_calls": []}}


def _tool_response(name: str, **arguments):
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
        }
    }


class ScriptedLLM:
    """Returns the scripted responses in order. Exceptions in the list are raised."""

    def __init__(self, *responses):
        self._responses = list(responses)
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        if not self._responses:
            return FINAL_RESPONSE
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "product": ["A", "B", "A", "C", "A"],
        "sales": [10.0, 20.0, 30.0, 40.0, 50.0],
    })


def test_model_tool_call_is_executed_and_answered(frame):
    llm = ScriptedLLM(_tool_response("calculate_statistics", column="sales"))
    answer = answer_question("What is the mean sales?", frame, llm=llm)

    assert answer.fallback_used is False
    assert answer.steps[0]["tool_name"] == "calculate_statistics"
    assert answer.steps[0]["status"] == "ok"
    assert "30.0" in answer.answer


def test_unavailable_model_falls_back_to_router(frame):
    llm = ScriptedLLM(LLMUnavailableError("server down"))
    answer = answer_question("How many records are there?", frame, llm=llm)

    assert answer.fallback_used is True
    assert answer.steps[0]["tool_name"] == "get_dataset_info"
    assert answer.steps[0]["data"]["row_count"] == 5


def test_invalid_model_output_falls_back_to_router(frame):
    llm = ScriptedLLM({"done": True})  # no 'message' key, so the parser rejects it
    answer = answer_question("Are there duplicate rows?", frame, llm=llm)

    assert answer.fallback_used is True
    assert answer.steps[0]["tool_name"] == "detect_duplicates"
    assert answer.steps[0]["status"] == "ok"


def test_step_limit_stops_the_loop(frame):
    llm = ScriptedLLM(*[_tool_response("get_dataset_info")] * 10)
    answer = answer_question("Describe the dataset", frame, llm=llm, max_tool_calls=2)

    assert len(answer.steps) == 2
    assert llm.calls == 2
    assert any("limit" in note for note in answer.notes)


def test_unknown_column_is_reported_not_raised(frame):
    llm = ScriptedLLM(_tool_response("calculate_statistics", column="revenue"))
    answer = answer_question("What is the mean revenue?", frame, llm=llm)

    assert answer.steps[0]["status"] == "error"
    assert "revenue" in answer.steps[0]["error"]


def test_question_without_matching_tool_gets_no_answer_message(frame):
    llm = ScriptedLLM()  # model answers without calling any tool
    answer = answer_question("Tell me a joke", frame, llm=llm)

    assert answer.steps == []
    assert "could not answer" in answer.answer.lower()
    assert answer.fallback_used is False


def test_rejects_empty_question(frame):
    with pytest.raises(ValueError, match="1 to 1000"):
        answer_question("   ", frame, llm=ScriptedLLM())