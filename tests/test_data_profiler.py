"""Tests for statistical profiling (Phase 3). Expected values are calculated by hand."""

import pandas as pd
import pytest

from backend.services.data_profiler import ColumnProfile, profile_dataset
from backend.utils.exceptions import EmptyDatasetError


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "product": ["A", "B", "A", "C", "A"],
        "sales": [10.0, 20.0, 30.0, 40.0, 50.0],
        "units": [2, 2, 3, 5, 2],
        "price": [1.0, 2.0, 3.0, 4.0, None],
        "constant": [1, 1, 1, 1, 1],
    })


def _column(profile, name: str) -> ColumnProfile:
    return next(c for c in profile.columns if c.name == name)


def test_counts_rows_and_columns():
    profile = profile_dataset(_sample_frame())
    assert profile.row_count == 5
    assert profile.column_count == 5


def test_classifies_columns_by_type():
    profile = profile_dataset(_sample_frame())
    assert profile.numeric_columns == ("sales", "units", "price", "constant")
    assert profile.categorical_columns == ("product",)
    assert profile.other_columns == ()


def test_reports_missing_values():
    profile = profile_dataset(_sample_frame())
    price = _column(profile, "price")
    assert price.missing_count == 1
    assert price.missing_pct == 20.0
    assert profile.missing_cell_count == 1
    assert profile.missing_cell_pct == 4.0


def test_numeric_statistics_match_hand_calculation():
    stats = _column(profile_dataset(_sample_frame()), "sales").numeric
    assert stats.mean == 30.0
    assert stats.median == 30.0
    assert stats.minimum == 10.0
    assert stats.maximum == 50.0
    assert stats.q1 == 20.0
    assert stats.q3 == 40.0
    assert stats.std == pytest.approx(15.8114, abs=1e-3)
    assert stats.skewness == pytest.approx(0.0, abs=1e-9)


def test_mode_returns_most_frequent_value():
    stats = _column(profile_dataset(_sample_frame()), "units").numeric
    assert stats.mode == 2.0


def test_categorical_top_value_and_unique_count():
    product = _column(profile_dataset(_sample_frame()), "product")
    assert product.top_value == "A"
    assert product.unique_count == 3


def test_detects_iqr_outliers():
    frame = pd.DataFrame({"score": [1, 2, 3, 4, 100]})
    stats = _column(profile_dataset(frame), "score").numeric
    assert stats.outlier_count == 1


def test_detects_duplicate_rows():
    frame = pd.DataFrame({"city": ["Pune", "Pune", "Delhi"], "temp": [30, 30, 28]})
    profile = profile_dataset(frame)
    assert profile.duplicate_row_count == 1
    assert any("duplicate" in w for w in profile.warnings)


def test_warns_about_constant_column():
    profile = profile_dataset(_sample_frame())
    assert any("only one distinct value" in w for w in profile.warnings)


def test_warns_when_text_column_looks_numeric():
    frame = pd.DataFrame({"amount": [str(n) for n in range(10, 110, 10)]})
    profile = profile_dataset(frame)
    assert any("looks numeric" in w for w in profile.warnings)


def test_perfect_positive_correlation():
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 6, 8, 10]})
    profile = profile_dataset(frame)
    assert profile.correlations["x"]["y"] == pytest.approx(1.0)


def test_no_correlation_matrix_with_one_numeric_column():
    frame = pd.DataFrame({"x": [1, 2, 3], "label": ["a", "b", "c"]})
    assert profile_dataset(frame).correlations == {}


def test_rejects_empty_frame():
    with pytest.raises(EmptyDatasetError):
        profile_dataset(pd.DataFrame({"a": []}))


def test_to_dict_returns_serializable_structure():
    data = profile_dataset(_sample_frame()).to_dict()
    assert data["row_count"] == 5
    assert data["columns"][0]["name"] == "product"