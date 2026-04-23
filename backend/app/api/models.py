import asyncio
import logging

from fastapi import APIRouter, HTTPException

from app.schemas.models import (
    ForecastRequest,
    ForecastResponse,
    ModelInfo,
)
from app.services import forecast as forecast_service

log = logging.getLogger(__name__)
router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    items: list[ModelInfo] = []
    for name in forecast_service.list_model_names():
        try:
            manifest = forecast_service.read_manifest(name)
        except Exception as e:
            log.warning("skipping '%s': %s", name, e)
            continue
        items.append(
            ModelInfo(
                name=manifest["name"],
                trained_at=manifest.get("trained_at", ""),
                config=manifest.get("config", {}),
                metrics=manifest.get("metrics", {}),
                last_date=manifest.get("last_date"),
            )
        )
    return items


@router.get("/{name}", response_model=ModelInfo)
def get_model(name: str) -> ModelInfo:
    try:
        m = forecast_service.read_manifest(name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="model not found")
    return ModelInfo(
        name=m["name"],
        trained_at=m.get("trained_at", ""),
        config=m.get("config", {}),
        metrics=m.get("metrics", {}),
        last_date=m.get("last_date"),
    )


@router.delete("/{name}", status_code=204)
def delete_model(name: str) -> None:
    try:
        forecast_service.read_manifest(name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="model not found")
    forecast_service.delete_model(name)


@router.post("/{name}/forecast", response_model=ForecastResponse)
async def run_forecast(name: str, req: ForecastRequest) -> ForecastResponse:
    try:
        forecast_service.read_manifest(name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="model not found")
    try:
        result = await asyncio.to_thread(
            forecast_service.run_forecast,
            name,
            req.dataset_name,
            req.history_points,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.exception("forecast failed")
        raise HTTPException(status_code=500, detail=str(e))
    return ForecastResponse(**result)
