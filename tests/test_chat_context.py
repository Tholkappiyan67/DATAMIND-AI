"""Tests for chat charts and follow-up questions."""

import pandas as pd

from backend.services.chat_context import respond

FRAME = pd.DataFrame({
    "region": ["North", "South", "South"],
    "order_date": ["2026-01-05", "2026-01-20", "2026-02-01"],
    "revenue_inr": [10.0, 50.0, 20.0],
})


def test_follow_up_uses_the_previous_winner():
    first = respond(FRAME, "Which region has the highest revenue?", {})
    assert first["answer"].startswith("South has the highest total revenue_inr: 70.00")
    second = respond(FRAME, "Show its monthly performance", first["context"])
    assert second["chart"]["type"] == "line"
    assert second["chart"]["y"] == [50.0, 20.0]


def test_named_value_filters_the_chart():
    result = respond(FRAME, "monthly revenue trend for North", {})
    assert result["chart"]["y"] == [10.0]


def test_unsupported_filter_goes_to_the_agent():
    assert respond(FRAME, "highest revenue region above 20", {}) is None
