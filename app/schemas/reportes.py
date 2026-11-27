"""Esquemas Pydantic de entrada y salida para reportes ciudadanos y evidencias."""

from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


EstadoReporte = Literal["pendiente", "en_progreso", "resuelto", "rechazado"]


class EvidenciaOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    url_imagen: str


class ReporteBase(BaseModel):
    titulo: str = Field(..., min_length=3, max_length=200)
    descripcion: str = Field(..., min_length=5, max_length=4000)
    latitud: float = Field(..., ge=-90.0, le=90.0)
    longitud: float = Field(..., ge=-180.0, le=180.0)


class ReporteOut(ReporteBase):
    model_config = ConfigDict(from_attributes=True)

    id: str
    usuario_id: str
    usuario_email: str = ""
    estado: EstadoReporte = "pendiente"
    creado_en: str
    evidencias: List[EvidenciaOut] = Field(default_factory=list)


class ReporteListResponse(BaseModel):
    success: bool = True
    count: int
    data: List[ReporteOut]


class ReporteDetailResponse(BaseModel):
    success: bool = True
    data: ReporteOut


class ReporteCreatedData(BaseModel):
    id: str
    titulo: str
    estado: EstadoReporte
    evidencia: EvidenciaOut


class ReporteCreateResponse(BaseModel):
    success: bool = True
    message: str
    data: ReporteCreatedData


class ReporteEstadoUpdate(BaseModel):
    estado: EstadoReporte
    nota: Optional[str] = Field(default=None, max_length=500)
