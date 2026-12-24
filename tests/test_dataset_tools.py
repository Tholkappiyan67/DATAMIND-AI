"""Tests for dataset inspection tools (Phase 4). Expected values are calculated by hand."""

import pandas as pd
import pytest
from pydantic import ValidationError

from backend.tools.base import NoInput, ToolInputError
from backend.tools.dataset_tools import (
    ColumnInput,
    FilterInput,
    PreviewInput,
    detect_duplicates,
    detect_missing_values,
    filter_records,
    get_column_details,
    get_dataset_info,
    preview_dataset,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "product": ["Alpha", "Beta", "Alpha", "Gamma", "Alpha"],
        "region": ["North", "South", "South", "North", "North"],
        "sales": [10.0, 20.0, 30.0, 40.0, 50.0],
        "discount": [0.1, None, None, 0.2, 0.0],
    })


def test_dataset_info_reports_shape_and_columns(frame):
    info = get_dataset_info(frame, NoInput())
    assert info["row_count"] == 5
    assert info["column_count"] == 4
    assert [column["name"] for column in info["columns"]] == [
        "product", "region", "sales", "discount"
    ]


def test_column_details_include_numeric_range(frame):
    details = get_column_details(frame, ColumnInput(column="sales"))
    assert details["minimum"] == 10.0
    assert details["maximum"] == 50.0
    assert details["missing_count"] == 0
    assert details["unique_count"] == 5


def test_column_details_reject_unknown_column(frame):
    with pytest.raises(ToolInputError, match="revenue"):
        get_column_details(frame, ColumnInput(column="revenue"))


def test_preview_respects_row_count(frame):
    preview = preview_dataset(frame, PreviewInput(n_rows=2))
    assert preview["returned_rows"] == 2
    assert preview["total_rows"] == 5


def test_preview_rejects_too_many_rows():
    with pytest.raises(ValidationError):
        PreviewInput(n_rows=500)


def test_missing_values_sorted_most_to_least(frame):
    result = detect_missing_values(frame, NoInput())
    assert result["columns_with_missing"] == 1
    assert result["columns"][0]["column"] == "discount"
    assert result["columns"][0]["missing_count"] == 2
    assert result["columns"][0]["missing_pct"] == 40.0


def test_duplicate_rows_are_counted():
    frame = pd.DataFrame({"city": ["Pune", "Pune", "Delhi"], "temp": [30, 30, 28]})
    result = detect_duplicates(frame, NoInput())
    assert result["duplicate_row_count"] == 1
    assert result["sample_row_indices"] == [1]


def test_numeric_filter_counts_matches(frame):
    result = filter_records(frame, FilterInput(column="sales", operator="gt", value=25))
    assert result["matched_rows"] == 3


def test_text_contains_filter_is_case_insensitive(frame):
    result = filter_records(
        frame, FilterInput(column="product", operator="contains", value="ALP")
    )
    assert result["matched_rows"] == 3


def test_range_operator_rejected_on_text_column(frame):
    with pytest.raises(ToolInputError, match="numeric"):
        filter_records(frame, FilterInput(column="product", operator="gt", value="A"))