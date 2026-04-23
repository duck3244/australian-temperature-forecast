import io
from pathlib import Path, PurePath

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.core.settings import DATA_DIR
from app.schemas.datasets import (
    DatasetInfo,
    DatasetPreview,
    DatasetPreviewPoint,
    DatasetUploadResponse,
)

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
VALID_EXT = ".csv"

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _find_date_column(df: pd.DataFrame) -> str | None:
    for candidate in ("Date", "date", "dt"):
        if candidate in df.columns:
            return candidate
    return None


def _find_temp_column(df: pd.DataFrame) -> str | None:
    lowered = {c.lower(): c for c in df.columns}
    for key in ("temperature", "averagetemperature", "landaveragetemperature"):
        if key in lowered:
            return lowered[key]
    return None


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@router.get("", response_model=list[DatasetInfo])
def list_datasets() -> list[DatasetInfo]:
    items: list[DatasetInfo] = []
    for path in sorted(DATA_DIR.glob("*.csv")):
        try:
            df = _read_csv(path)
        except Exception:
            continue
        info = DatasetInfo(
            name=path.name,
            size_bytes=path.stat().st_size,
            columns=[str(c) for c in df.columns],
            row_count=int(len(df)),
            date_range=None,
        )
        date_col = _find_date_column(df)
        if date_col is not None:
            try:
                dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
                if not dates.empty:
                    info.date_range = (
                        dates.min().strftime("%Y-%m-%d"),
                        dates.max().strftime("%Y-%m-%d"),
                    )
            except Exception:
                pass
        items.append(info)
    return items


@router.post("/upload", response_model=DatasetUploadResponse, status_code=201)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetUploadResponse:
    filename = PurePath(file.filename or "").name  # strip any path components
    if not filename:
        raise HTTPException(status_code=422, detail="filename missing")
    if not filename.lower().endswith(VALID_EXT):
        raise HTTPException(status_code=422, detail="only .csv files are accepted")

    dest = DATA_DIR / filename
    if dest.exists():
        raise HTTPException(status_code=409, detail=f"'{filename}' already exists")

    body = await file.read()
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file too large")

    # Validate parseability + required columns (date + temperature-like)
    try:
        df = pd.read_csv(io.BytesIO(body))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"not a valid CSV: {e}")

    if _find_date_column(df) is None or _find_temp_column(df) is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "CSV must contain a date column (Date/date/dt) and a temperature "
                f"column (Temperature/AverageTemperature/LandAverageTemperature). "
                f"Got: {list(df.columns)}"
            ),
        )

    dest.write_bytes(body)
    return DatasetUploadResponse(
        name=filename, row_count=len(df), size_bytes=len(body)
    )


@router.get("/{name}/preview", response_model=DatasetPreview)
def preview_dataset(
    name: str,
    max_points: int = Query(300, ge=10, le=5000),
) -> DatasetPreview:
    path = DATA_DIR / name
    if not path.exists() or path.suffix != ".csv":
        raise HTTPException(status_code=404, detail=f"Dataset not found: {name}")

    df = _read_csv(path)
    date_col = _find_date_column(df)
    temp_col = _find_temp_column(df)
    if date_col is None or temp_col is None:
        raise HTTPException(
            status_code=422,
            detail=f"CSV missing date/temperature columns. Have: {list(df.columns)}",
        )

    df = df[[date_col, temp_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, temp_col]).sort_values(date_col)

    total = len(df)
    if total > max_points:
        step = max(total // max_points, 1)
        df = df.iloc[::step].head(max_points)

    points = [
        DatasetPreviewPoint(
            date=row[date_col].strftime("%Y-%m-%d"),
            temperature=float(row[temp_col]),
        )
        for _, row in df.iterrows()
    ]
    return DatasetPreview(name=name, total_rows=total, sampled=len(points), points=points)
