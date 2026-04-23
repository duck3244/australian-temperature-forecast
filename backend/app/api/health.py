from fastapi import APIRouter

from app.core.state import gpu_status
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    import tensorflow as tf

    return HealthResponse(
        status="ok",
        gpu_enabled=gpu_status.get("gpu_enabled", False),
        devices=gpu_status.get("devices", []),
        tf_version=tf.__version__,
    )
