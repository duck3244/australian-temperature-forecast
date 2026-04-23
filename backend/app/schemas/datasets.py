from pydantic import BaseModel


class DatasetInfo(BaseModel):
    name: str
    size_bytes: int
    columns: list[str]
    row_count: int
    date_range: tuple[str, str] | None = None


class DatasetPreviewPoint(BaseModel):
    date: str
    temperature: float


class DatasetPreview(BaseModel):
    name: str
    total_rows: int
    sampled: int
    points: list[DatasetPreviewPoint]


class DatasetUploadResponse(BaseModel):
    name: str
    row_count: int
    size_bytes: int
