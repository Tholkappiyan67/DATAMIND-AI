"""Tests for statistical tools (Phase 4). Expected values are calculated by hand."""

import pandas as pd
import pytest

from backend.tools.base import ToolInputError
from backend.tools.statistical_tools import (
    AggregateInput,
    CorrelationInput,
    GroupByInput,
    OutlierInput,
    StatsInput,
    aggregate_data,
    calculate_statistics,
    correlation_analysis,
    detect_outliers,
    group_by_analysis,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "product": ["A", "B", "A", "C", "A"],
        "sales": [10.0, 20.0, 30.0, 40.0, 50.0],
        "units": [1.0, 2.0, 3.0, 4.0, 5.0],
        "squared": [1.0, 4.0, 9.0, 16.0, 25.0],
    })


def test_statistics_match_hand_calculation(frame):
    result = calculate_statistics(frame, StatsInput(column="sales"))
    assert result["mean"] == 30.0
    assert result["median"] == 30.0
    assert result["minimum"] == 10.0
    assert result["maximum"] == 50.0
    assert result["q1"] == 20.0
    assert result["q3"] == 40.0
    assert result["count"] == 5


def test_statistics_reject_text_column(frame):
    with pytest.raises(ToolInputError, match="not numeric"):
        calculate_statistics(frame, StatsInput(column="product"))


def test_perfect_positive_correlation_is_strong(frame):
    result = correlation_analysis(
        frame, CorrelationInput(column_x="sales", column_y="sales")
    ) if False else correlation_analysis(
        frame, CorrelationInput(column_x="units", column_y="sales")
    )
    assert result["coefficient"] == pytest.approx(1.0)
    assert result["strength_label"] == "strong"


def test_correlation_needs_three_complete_pairs():
    frame = pd.DataFrame({"x": [1.0, 2.0, None], "y": [1.0, None, 3.0]})
    with pytest.raises(ToolInputError, match="at least 3"):
        correlation_analysis(frame, CorrelationInput(column_x="x", column_y="y"))


def test_spearman_detects_monotonic_relationship(frame):
    result = correlation_analysis(
        frame, CorrelationInput(column_x="units", column_y="squared", method="spearman")
    )
    assert result["coefficient"] == pytest.approx(1.0)


def test_outlier_detected_with_iqr_fences():
    frame = pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 100.0]})
    result = detect_outliers(frame, OutlierInput(column="score"))
    assert result["outlier_count"] == 1
    assert result["sample_values"] == [100.0]
    assert result["upper_fence"] == 7.0


def test_aggregate_sum(frame):
    result = aggregate_data(frame, AggregateInput(column="sales", function="sum"))
    assert result["value"] == 150.0


def test_aggregate_count_allows_text_column(frame):
    result = aggregate_data(frame, AggregateInput(column="product", function="count"))
    assert result["value"] == 5


def test_group_by_ranks_groups_by_total(frame):
    result = group_by_analysis(
        frame, GroupByInput(group_column="product", value_column="sales", function="sum")
    )
    groups = [row["group"] for row in result["results"]]
    assert groups == ["A", "C", "B"]
    assert result["results"][0]["value"] == 90.0


def test_group_by_rejects_unknown_column(frame):
    with pytest.raises(ToolInputError, match="revenue"):
        group_by_analysis(
            frame, GroupByInput(group_column="product", value_column="revenue", function="sum")
        )