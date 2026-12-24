"""Input validation for uploaded files. Treat every upload as untrusted."""

import re
from pathlib import Path

from backend.config import settings
from backend.utils.exceptions import (
    FileTooLargeError,
    InvalidFilenameError,
    UnsupportedFileTypeError,
)

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
MEGABYTE = 1024 * 1024

# Letters, digits, spaces, underscores, hyphens, dots and parentheses, then a short extension
_SAFE_FILENAME_PATTERN = re.compile(r"^[A-Za-z0-9 _().-]{1,120}\.[A-Za-z]{2,5}$")


def sanitize_filename(filename: str) -> str:
    """Reject filenames that contain path separators or unsafe characters."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise InvalidFilenameError("Filename contains invalid path characters.")
    if not _SAFE_FILENAME_PATTERN.match(filename):
        raise InvalidFilenameError(
            "Filename may only contain letters, numbers, spaces, underscores, "
            "hyphens, dots and parentheses."
        )
    return filename


def validate_extension(filename: str) -> str:
    """Return the lowercase extension if it is allowed, otherwise raise."""
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension or 'none'}'. Allowed types: .csv, .xlsx"
        )
    return extension


def validate_file_size(size_bytes: int, max_mb: int | None = None) -> None:
    """Raise if the file is larger than the configured limit."""
    limit_mb = settings.max_upload_mb if max_mb is None else max_mb
    if size_bytes > limit_mb * MEGABYTE:
        actual_mb = size_bytes / MEGABYTE
        raise FileTooLargeError(
            f"File is {actual_mb:.1f} MB, but the limit is {limit_mb} MB."
        )