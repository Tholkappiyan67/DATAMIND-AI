"""Application-specific exceptions. The API layer maps these to HTTP errors later."""


class DataMindError(Exception):
    """Base class for all DataMind AI errors."""


class UnsupportedFileTypeError(DataMindError):
    """The file extension is not .csv or .xlsx."""


class FileTooLargeError(DataMindError):
    """The file exceeds the configured upload size limit."""


class InvalidFilenameError(DataMindError):
    """The filename contains path separators or unsafe characters."""


class EmptyDatasetError(DataMindError):
    """The file contains no usable data rows."""


class DatasetLoadError(DataMindError):
    """The file is corrupted or could not be parsed."""


class UnsafeSQLError(DataMindError):
    """The SQL violates the read-only, single-table policy."""


class SQLExecutionError(DataMindError):
    """DuckDB rejected or could not complete the query."""
    
class LLMUnavailableError(DataMindError):
    """The local LLM server cannot be reached or returned an error."""


class InvalidModelOutputError(DataMindError):
    """The model returned a tool call that cannot be parsed."""
    
class DatasetNotFoundError(DataMindError):
    """The dataset does not exist or does not belong to this session."""


class DuplicateDatasetError(DataMindError):
    """The same file bytes were already uploaded in this session."""


class DatasetLimitError(DataMindError):
    """The session has reached its maximum number of datasets."""