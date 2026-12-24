"""Tests for dataset ingestion (Phase 2)."""

import io

import pandas as pd
import pytest

from backend.services.dataset_loader import load_dataset
from backend.utils.exceptions import (
    DatasetLoadError,
    EmptyDatasetError,
    FileTooLargeError,
    InvalidFilenameError,
    UnsupportedFileTypeError,
)
from backend.utils.validators import validate_file_size


def _make_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Build an in-memory .xlsx file with the given sheets."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
    return buffer.getvalue()


# --- Successful loads ---

def test_loads_comma_separated_csv():
    result = load_dataset("sales.csv", b"product,sales\nA,10\nB,20\n")
    assert result.row_count == 2
    assert result.column_count == 2
    assert result.delimiter == ","
    assert list(result.dataframe.columns) == ["product", "sales"]


def test_detects_semicolon_delimiter():
    result = load_dataset("sales.csv", b"product;sales\nA;10\nB;20\n")
    assert result.delimiter == ";"
    assert result.column_count == 2


def test_decodes_windows_encoded_csv():
    content = "city,note\nSão Paulo,café\n".encode("cp1252")
    result = load_dataset("cities.csv", content)
    assert result.encoding == "cp1252"
    assert result.dataframe.loc[0, "city"] == "São Paulo"


def test_loads_first_excel_sheet_by_default():
    content = _make_excel({
        "Sales": pd.DataFrame({"region": ["North"], "revenue": [500]}),
        "Notes": pd.DataFrame({"comment": ["ok"]}),
    })
    result = load_dataset("report.xlsx", content)
    assert result.sheet_name == "Sales"
    assert result.available_sheets == ("Sales", "Notes")
    assert result.row_count == 1


def test_loads_named_excel_sheet():
    content = _make_excel({
        "Sales": pd.DataFrame({"region": ["North"], "revenue": [500]}),
        "Notes": pd.DataFrame({"comment": ["ok"]}),
    })
    result = load_dataset("report.xlsx", content, sheet_name="Notes")
    assert result.sheet_name == "Notes"
    assert list(result.dataframe.columns) == ["comment"]


# --- Rejected uploads ---

def test_rejects_unsupported_extension():
    with pytest.raises(UnsupportedFileTypeError):
        load_dataset("data.json", b"{}")


def test_rejects_path_traversal_filenames():
    with pytest.raises(InvalidFilenameError):
        load_dataset("../../etc/passwd.csv", b"a,b\n1,2\n")
    with pytest.raises(InvalidFilenameError):
        load_dataset("..\\evil.csv", b"a,b\n1,2\n")


def test_rejects_file_over_size_limit():
    with pytest.raises(FileTooLargeError):
        validate_file_size(2 * 1024 * 1024, max_mb=1)


def test_rejects_empty_upload():
    with pytest.raises(EmptyDatasetError):
        load_dataset("empty.csv", b"")


def test_rejects_csv_with_header_only():
    with pytest.raises(EmptyDatasetError):
        load_dataset("header_only.csv", b"a,b\n")


def test_rejects_corrupt_excel_file():
    with pytest.raises(DatasetLoadError):
        load_dataset("broken.xlsx", b"this is not a zip file")