"""Tests for the faster chat path."""

import pandas as pd

from backend.agents.graph import answer_question
from backend.agents.router import quick_plan

FRAME = pd.DataFrame({"region": ["North", "South"], "sales": [10.0, 30.0]})


class CountingLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        call = {"function": {"name": "get_dataset_info", "arguments": {}}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": [call]}}


def test_simple_question_skips_the_model():
    llm = CountingLLM()
    answer = answer_question("What is the average sales?", FRAME, llm=llm, fast=True)
    assert llm.calls == 0
    assert answer.steps[0]["data"]["mean"] == 20.0


def test_filtered_question_is_left_to_the_model():
    assert quick_plan("What is the average sales in North?", FRAME) == []


def test_model_is_called_once_when_the_tool_succeeds():
    llm = CountingLLM()
    answer_question("Describe the dataset", FRAME, llm=llm, fast=True)
    assert llm.calls == 1
