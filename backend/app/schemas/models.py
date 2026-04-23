from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    model_type: str
    sequence_length: int
    forecast_horizon: int
    lstm_units: list[int]
    epochs: int
    batch_size: int
    dataset_name: str | None = None
    kaggle_country: str | None = None
    use_simulated: bool = False


class ModelInfo(BaseModel):
    name: str
    trained_at: str
    config: ModelConfig
    metrics: dict
    last_date: str | None = None


class ForecastRequest(BaseModel):
    dataset_name: str | None = None
    history_points: int = Field(60, ge=7, le=365)


class ForecastPoint(BaseModel):
    date: str
    temperature: float


class ForecastResponse(BaseModel):
    model_name: str
    source_dataset: str | None = None
    history: list[ForecastPoint]
    forecast: list[ForecastPoint]
