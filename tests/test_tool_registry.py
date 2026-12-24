"""Tests for the tool registry: the security boundary between the agent and analytics."""

import pandas as pd

from backend.tools.registry import build_default_registry

EXPECTED_TOOLS = {
    "get_dataset_info",
    "get_column_details",
    "preview_dataset",
    "detect_missing_values",
    "detect_duplicates",
    "filter_records",
    "calculate_statistics",
    "correlation_analysis",
    "detect_outliers",
    "aggregate_data",
    "group_by_analysis",
    "execute_sql"
}


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"product": ["A", "B", "A"], "sales": [10.0, 20.0, 30.0]})


def test_registry_exposes_all_twelve_tools():
    assert set(build_default_registry().names()) == EXPECTED_TOOLS


def test_unknown_tool_returns_error_result():
    result = build_default_registry().execute("drop_database", _frame(), {})
    assert result.status == "error"
    assert "Unknown tool" in result.error


def test_extra_argument_is_rejected():
    result = build_default_registry().execute(
        "calculate_statistics", _frame(), {"column": "sales", "sql": "DROP TABLE x"}
    )
    assert result.status == "error"
    assert "not permitted" in result.error


def test_invalid_column_returns_error_not_exception():
    result = build_default_registry().execute(
        "calculate_statistics", _frame(), {"column": "revenue"}
    )
    assert result.status == "error"
    assert "revenue" in result.error


def test_unlisted_filter_operator_is_rejected():
    result = build_default_registry().execute(
        "filter_records", _frame(), {"column": "sales", "operator": "drop", "value": 1}
    )
    assert result.status == "error"


def test_valid_call_returns_ok_with_data():
    result = build_default_registry().execute(
        "aggregate_data", _frame(), {"column": "sales", "function": "sum"}
    )
    assert result.status == "ok"
    assert result.data["value"] == 60.0