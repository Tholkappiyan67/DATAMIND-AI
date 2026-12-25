"""Dataset endpoints: upload, list, inspect, preview, profile and delete."""

from fastapi import APIRouter, File, Form, Query, UploadFile

from backend.config import settings
from backend.dependencies import ManagerDep, SessionDep
from backend.schemas import ColumnInfo, DatasetDetail, DatasetSummary, PreviewResponse
from backend.services.data_profiler import profile_dataset
from backend.services.dataset_loader import load_dataset
from backend.services.dataset_manager import StoredDataset
from backend.tools.base import records
from backend.utils.validators import MEGABYTE

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("", status_code=201, response_model=DatasetSummary)
def upload_dataset(
    session_id: SessionDep,
    manager: ManagerDep,
    file: UploadFile = File(...),
    sheet_name: str | None = Form(default=None),
) -> DatasetSummary:
    # Read at most one byte past the limit, so an oversized file is never fully loaded.
    # load_dataset then sees more bytes than the limit and rejects the upload with 413.
    limit_bytes = settings.max_upload_mb * MEGABYTE
    content = file.file.read(limit_bytes + 1)
    loaded = load_dataset(file.filename or "", content, sheet_name=sheet_name)
    stored = manager.add(session_id, loaded, content)
    return _summary(stored)


@router.get("", response_model=list[DatasetSummary])
def list_datasets(session_id: SessionDep, manager: ManagerDep) -> list[DatasetSummary]:
    return [_summary(item) for item in manager.list_for_session(session_id)]


@router.get("/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str, session_id: SessionDep, manager: ManagerDep) -> DatasetDetail:
    stored = manager.get(session_id, dataset_id)
    columns = [
        ColumnInfo(name=str(name), dtype=str(dtype))
        for name, dtype in stored.frame.dtypes.items()
    ]
    return DatasetDetail(**_summary(stored).model_dump(), columns=columns)


@router.get("/{dataset_id}/preview", response_model=PreviewResponse)
def preview_dataset(
    dataset_id: str,
    session_id: SessionDep,
    manager: ManagerDep,
    n_rows: int = Query(default=10, ge=1, le=50),
) -> PreviewResponse:
    stored = manager.get(session_id, dataset_id)
    head = stored.frame.head(n_rows)
    return PreviewResponse(
        dataset_id=dataset_id,
        total_rows=len(stored.frame),
        returned_rows=len(head),
        rows=records(head),
    )


@router.get("/{dataset_id}/profile")
def get_profile(dataset_id: str, session_id: SessionDep, manager: ManagerDep) -> dict:
    stored = manager.get(session_id, dataset_id)
    return profile_dataset(stored.frame).to_dict()


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: str, session_id: SessionDep, manager: ManagerDep) -> None:
    manager.delete(session_id, dataset_id)


def _summary(stored: StoredDataset) -> DatasetSummary:
    loaded = stored.loaded
    return DatasetSummary(
        dataset_id=stored.dataset_id,
        name=loaded.name,
        source_format=loaded.source_format,
        size_bytes=loaded.size_bytes,
        row_count=loaded.row_count,
        column_count=loaded.column_count,
        encoding=loaded.encoding,
        delimiter=loaded.delimiter,
        sheet_name=loaded.sheet_name,
        created_at=stored.created_at,
    )