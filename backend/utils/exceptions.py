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