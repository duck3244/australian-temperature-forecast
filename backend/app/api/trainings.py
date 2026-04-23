import asyncio
import json
import logging
from datetime import datetime

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.jobs.training import TrainingJob, registry
from app.schemas.trainings import (
    TrainingJobCreated,
    TrainingJobStatus,
    TrainingJobSummary,
    TrainingRequest,
)
from app.services.pipeline import (
    CancelledError,
    ForecastPipelineService,
    TrainingConfig,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/trainings", tags=["trainings"])


def _run_pipeline_sync(req: TrainingRequest, job: TrainingJob) -> None:
    """Runs on a worker thread — must not touch the event loop directly."""
    try:
        config = TrainingConfig(
            model_type=req.model_type,
            sequence_length=req.sequence_length,
            forecast_horizon=req.forecast_horizon,
            lstm_units=req.lstm_units,
            epochs=req.epochs,
            batch_size=req.batch_size,
            dataset_name=req.dataset_name,
            kaggle_country=req.kaggle_country,
            use_simulated=req.use_simulated or req.dataset_name is None,
        )
        service = ForecastPipelineService(config)
        result = service.run(
            on_event=job.record,
            should_cancel=lambda: job.cancel_requested,
        )
        # Keep result compact; heavy history stays in-memory only for now.
        job.result = {
            "metrics": result["metrics"]["basic_metrics"],
            "forecast": result["forecast"],
            "model_path": result["model_path"],
        }
        job.status = "completed"
        job.finished_at = datetime.now().isoformat(timespec="seconds")
        job.record({"type": "done", "metrics": job.result["metrics"]})
    except CancelledError as e:
        log.info("training job %s cancelled", job.id)
        job.status = "cancelled"
        job.finished_at = datetime.now().isoformat(timespec="seconds")
        job.record({"type": "cancelled", "message": str(e)})
    except Exception as e:
        log.exception("training job %s failed", job.id)
        job.error = str(e)
        job.status = "failed"
        job.finished_at = datetime.now().isoformat(timespec="seconds")
        job.record({"type": "error", "message": str(e)})


@router.post("", response_model=TrainingJobCreated, status_code=202)
async def start_training(req: TrainingRequest) -> TrainingJobCreated:
    loop = asyncio.get_running_loop()
    job = registry.create(loop)
    job.status = "running"
    job.config = req.model_dump()
    job.record({"type": "started", "config": job.config})
    # Offload TF training to default executor — does not block the loop
    asyncio.create_task(asyncio.to_thread(_run_pipeline_sync, req, job))
    return TrainingJobCreated(job_id=job.id)


@router.get("", response_model=list[TrainingJobSummary])
def list_trainings() -> list[TrainingJobSummary]:
    jobs = registry.list_jobs()
    # Newest first
    jobs_sorted = sorted(jobs, key=lambda j: j.started_at, reverse=True)
    return [
        TrainingJobSummary(
            job_id=j.id,
            status=j.status,
            started_at=j.started_at,
            finished_at=j.finished_at,
            config=j.config,
            error=j.error,
            metrics=(j.result or {}).get("metrics") if j.result else None,
        )
        for j in jobs_sorted
    ]


@router.post("/{job_id}/cancel", status_code=202)
def cancel_training(job_id: str) -> dict:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status not in ("pending", "running"):
        raise HTTPException(status_code=409, detail=f"cannot cancel job in status '{job.status}'")
    job.cancel_requested = True
    return {"job_id": job.id, "cancel_requested": True}


# Stream handler only yields events so done/error/cancelled all end the stream.
# (Adjust stream() sentinel set in TrainingJob.)


@router.get("/{job_id}", response_model=TrainingJobStatus)
def get_training(job_id: str) -> TrainingJobStatus:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return TrainingJobStatus(
        job_id=job.id,
        status=job.status,
        events_recorded=len(job.events),
        error=job.error,
        result=job.result,
    )


@router.get("/{job_id}/stream")
async def stream_training(job_id: str):
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    async def event_source():
        async for event in job.stream():
            yield {"event": event.get("type", "message"), "data": json.dumps(event)}

    return EventSourceResponse(event_source())
