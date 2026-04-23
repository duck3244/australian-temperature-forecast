from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    gpu_enabled: bool
    devices: list[str]
    tf_version: str
