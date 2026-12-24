"""Load CSV and Excel uploads into pandas DataFrames with validation."""

import csv
import io
from dataclasses import dataclass

import pandas as pd

from backend.utils.exceptions import DatasetLoadError, EmptyDatasetError
from backend.utils.logger import get_logger
from backend.utils.validators import (
    sanitize_filename,
    validate_extension,
    validate_file_size,
)

logger = get_logger(__name__)

CSV_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
CSV_DELIMITER_CANDIDATES = ",;\t|"
SNIFF_SAMPLE_CHARS = 4096


@dataclass(frozen=True)
class LoadedDataset:
    """A validated dataset plus the metadata used to describe how it was read."""

    name: str
    dataframe: pd.DataFrame
    source_format: str
    size_bytes: int
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    available_sheets: tuple[str, ...] = ()

    @property
    def row_count(self) -> int:
        return len(self.dataframe)

    @property
    def column_count(self) -> int:
        return len(self.dataframe.columns)


def load_dataset(
    filename: str,
    content: bytes,
    sheet_name: str | None = None,
) -> LoadedDataset:
    """Validate and load an uploaded CSV or Excel file.

    Args:
        filename: Original upload name, used for validation and display.
        content: Raw file bytes.
        sheet_name: Optional Excel sheet to read. Defaults to the first sheet.

    Returns:
        A LoadedDataset with the DataFrame and read metadata.

    Raises:
        InvalidFilenameError, UnsupportedFileTypeError, FileTooLargeError,
        EmptyDatasetError, DatasetLoadError.
    """
    safe_name = sanitize_filename(filename)
    extension = validate_extension(safe_name)
    validate_file_size(len(content))

    if not content:
        raise EmptyDatasetError("The uploaded file is empty.")

    if extension == ".csv":
        dataset = _load_csv(safe_name, content)
    else:
        dataset = _load_excel(safe_name, content, sheet_name)

    logger.info(
        "Loaded %s: %d rows, %d columns",
        safe_name,
        dataset.row_count,
        dataset.column_count,
    )
    return dataset


def _load_csv(name: str, content: bytes) -> LoadedDataset:
    text, encoding = _decode_csv_bytes(content)
    delimiter = _detect_delimiter(text[:SNIFF_SAMPLE_CHARS])

    try:
        frame = pd.read_csv(io.StringIO(text), sep=delimiter)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDatasetError("The CSV file has no content.") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise DatasetLoadError(f"Could not parse CSV '{name}': {exc}") from exc

    return LoadedDataset(
        name=name,
        dataframe=_clean_frame(frame),
        source_format="csv",
        size_bytes=len(content),
        encoding=encoding,
        delimiter=delimiter,
    )


def _load_excel(name: str, content: bytes, sheet_name: str | None) -> LoadedDataset:
    try:
        workbook = pd.ExcelFile(io.BytesIO(content), engine="openpyxl")
    except Exception as exc:  # openpyxl raises several exception types for bad files
        raise DatasetLoadError(
            f"Could not open Excel file '{name}'. It may be corrupted."
        ) from exc

    sheets = tuple(workbook.sheet_names)
    if sheet_name is None:
        selected = sheets[0]
    elif sheet_name in sheets:
        selected = sheet_name
    else:
        raise DatasetLoadError(
            f"Sheet '{sheet_name}' not found. Available sheets: {', '.join(sheets)}"
        )

    try:
        frame = workbook.parse(selected)
    except Exception as exc:
        raise DatasetLoadError(
            f"Could not read sheet '{selected}' in '{name}': {exc}"
        ) from exc

    return LoadedDataset(
        name=name,
        dataframe=_clean_frame(frame),
        source_format="xlsx",
        size_bytes=len(content),
        sheet_name=selected,
        available_sheets=sheets,
    )


def _decode_csv_bytes(content: bytes) -> tuple[str, str]:
    """Try each encoding in order and return the decoded text and the encoding used."""
    for encoding in CSV_ENCODINGS:
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # Unreachable in practice, because latin-1 accepts every byte value
    raise DatasetLoadError("Could not decode the CSV with any supported encoding.")


def _detect_delimiter(sample: str) -> str:
    """Guess the delimiter from a text sample, defaulting to a comma."""
    try:
        return csv.Sniffer().sniff(sample, delimiters=CSV_DELIMITER_CANDIDATES).delimiter
    except csv.Error:
        return ","


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove blank rows and columns, strip header whitespace, and reject empty results."""
    frame = frame.dropna(how="all").dropna(axis=1, how="all")
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise EmptyDatasetError("The dataset has no data rows.")
    return frame.reset_index(drop=True)