"""Tests for the deterministic fallback router (Phase 7)."""

import pandas as pd
import pytest

from backend.agents.router import fallback_plan


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "product": ["A", "B", "A", "C", "A"],
        "sales": [10.0, 20.0, 30.0, 40.0, 50.0],
    })


@pytest.mark.parametrize(("question", "tool", "arguments"), [
    ("How many records are there?", "get_dataset_info", {}),
    ("What is the average sales?", "calculate_statistics", {"column": "sales"}),
    (
        "Which product has the highest total sales?",
        "group_by_analysis",
        {"group_column": "product", "value_column": "sales", "function": "sum"},
    ),
    (
        "What is the average sales by product?",
        "group_by_analysis",
        {"group_column": "product", "value_column": "sales", "function": "mean"},
    ),
    ("Are there duplicate rows?", "detect_duplicates", {}),
    ("Show me the missing values", "detect_missing_values", {}),
])
def test_routes_question_to_expected_tool(frame, question, tool, arguments):
    plan = fallback_plan(question, frame)
    assert plan[0].name == tool
    assert plan[0].arguments == arguments


def test_unrelated_question_gets_no_tool(frame):
    assert fallback_plan("Tell me a joke", frame) == []