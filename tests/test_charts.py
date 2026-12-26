"""Tests for chart data."""

import pandas as pd
import pytest

from backend.routes.analysis import ChartRequest, build_chart

FRAME = pd.DataFrame({
    "region": ["North", "South", "North"],
    "date": ["2026-01-05", "2026-01-20", "2026-02-01"],
    "sales": [10.0, 50.0, 20.0],
})


def chart(kind, x, y="sales"):
    return build_chart(FRAME, ChartRequest(dataset_id="a", chart_type=kind, x=x, y=y))


def test_bar_sums_and_sorts_groups():
    result = chart("bar", "region")
    assert (result["x"], result["y"]) == (["South", "North"], [50.0, 30.0])


def test_line_groups_by_month():
    result = chart("line", "date")
    assert (result["x"], result["y"]) == (["2026-01", "2026-02"], [60.0, 20.0])


def test_histogram_rejects_text_column():
    with pytest.raises(ValueError, match="numeric"):
        chart("histogram", "region")
