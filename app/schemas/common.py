"""Esquemas Pydantic comunes para salud y estado del sistema."""

from typing import Optional
from pydantic import BaseModel, Field


class RootStatusResponse(BaseModel):
    status: str = Field(..., examples=["online"])
    service: str
    version: str
    environment: str


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    database_connected: bool
    database_dialect: str
    s3_enabled: bool
    s3_bucket: Optional[str] = None
    ml_models_ready: bool
    version: str
