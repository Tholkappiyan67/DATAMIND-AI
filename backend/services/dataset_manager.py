"""In-memory dataset store. Every dataset belongs to exactly one session.

Phase 10 moves dataset metadata and conversation history into SQLite.
Until then, restarting the server clears all datasets.
"""

import hashlib
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from backend.services.dataset_loader import LoadedDataset
from backend.utils.exceptions import (
    DatasetLimitError,
    DatasetNotFoundError,
    DuplicateDatasetError,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

MAX_DATASETS_PER_SESSION = 10


@dataclass(frozen=True)
class StoredDataset:
    """A loaded dataset plus the ownership and identity data the API needs."""

    dataset_id: str
    session_id: str
    content_hash: str
    created_at: datetime
    loaded: LoadedDataset

    @property
    def frame(self) -> pd.DataFrame:
        return self.loaded.dataframe


class DatasetManager:
    """Thread-safe store. FastAPI may run route handlers in several threads at once."""

    def __init__(self, max_per_session: int = MAX_DATASETS_PER_SESSION) -> None:
        self._max_per_session = max_per_session
        self._datasets: dict[str, StoredDataset] = {}
        self._lock = threading.Lock()

    def add(self, session_id: str, loaded: LoadedDataset, content: bytes) -> StoredDataset:
        """Store a dataset. Rejects a byte-identical re-upload within the same session."""
        content_hash = hashlib.sha256(content).hexdigest()
        with self._lock:
            owned = self._owned_by(session_id)
            if any(item.content_hash == content_hash for item in owned):
                raise DuplicateDatasetError(
                    "This file has already been uploaded in this session."
                )
            if len(owned) >= self._max_per_session:
                raise DatasetLimitError(
                    f"A session can hold at most {self._max_per_session} datasets. "
                    "Delete one before uploading another."
                )
            stored = StoredDataset(
                dataset_id=uuid.uuid4().hex,
                session_id=session_id,
                content_hash=content_hash,
                created_at=datetime.now(timezone.utc),
                loaded=loaded,
            )
            self._datasets[stored.dataset_id] = stored
        logger.info("Stored dataset %s (%d rows)", stored.dataset_id, loaded.row_count)
        return stored

    def list_for_session(self, session_id: str) -> list[StoredDataset]:
        with self._lock:
            owned = self._owned_by(session_id)
        return sorted(owned, key=lambda item: item.created_at)

    def get(self, session_id: str, dataset_id: str) -> StoredDataset:
        """Return a dataset only if this session owns it.

        A dataset from another session gets the same error as a missing ID,
        so callers cannot probe which IDs exist.
        """
        with self._lock:
            stored = self._datasets.get(dataset_id)
        if stored is None or stored.session_id != session_id:
            raise DatasetNotFoundError("Dataset not found.")
        return stored

    def delete(self, session_id: str, dataset_id: str) -> None:
        with self._lock:
            stored = self._datasets.get(dataset_id)
            if stored is None or stored.session_id != session_id:
                raise DatasetNotFoundError("Dataset not found.")
            del self._datasets[dataset_id]

    def _owned_by(self, session_id: str) -> list[StoredDataset]:
        """Call only while holding the lock."""
        return [item for item in self._datasets.values() if item.session_id == session_id]