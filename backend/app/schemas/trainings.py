from typing import Literal

from pydantic import BaseModel, Field


class TrainingRequest(BaseModel):
    model_type: Literal["lstm", "bilstm", "gru"] = "lstm"
    epochs: int = Field(10, ge=1, le=500)
    batch_size: int = Field(32, ge=1, le=512)
    sequence_length: int = Field(60, ge=5, le=365)
    forecast_horizon: int = Field(7, ge=1, le=30)
    lstm_units: list[int] = Field(default_factory=lambda: [128, 64, 32])

    dataset_name: str | None = None
    kaggle_country: str | None = None
    use_simulated: bool = False


class TrainingJobCreated(BaseModel):
    job_id: str


class TrainingJobStatus(BaseModel):
    job_id: str
    status: str
    events_recorded: int
    error: str | None = None
    result: dict | None = None


class TrainingJobSummary(BaseModel):
    job_id: str
    status: str
    started_at: str
    finished_at: str | None = None
    config: dict | None = None
    error: str | None = None
    metrics: dict | None = None
