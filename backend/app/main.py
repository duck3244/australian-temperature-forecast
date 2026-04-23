from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.datasets import router as datasets_router
from app.api.health import router as health_router
from app.api.models import router as models_router
from app.api.trainings import router as trainings_router
from app.core.gpu import configure_gpu
from app.core.logging import setup_logging
from app.core.seed import configure_determinism
from app.core.settings import CORS_ORIGINS
from app.core.state import gpu_status


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging()
    gpu_status.update(configure_gpu())
    configure_determinism()
    yield


app = FastAPI(title="Australian Temperature Forecast API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api")
app.include_router(datasets_router, prefix="/api")
app.include_router(trainings_router, prefix="/api")
app.include_router(models_router, prefix="/api")
