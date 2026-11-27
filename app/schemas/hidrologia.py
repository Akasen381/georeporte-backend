"""Esquemas Pydantic de entrada y salida para Hidrología, ETL y Machine Learning."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

NivelRiesgo = Literal["Bajo", "Medio", "Alto", "Critico"]


class RegionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    nombre: str
    descripcion: str
    color_hex: str
    centro_lat: float
    centro_lng: float
    nivel_riesgo_actual: NivelRiesgo


class RegionesListResponse(BaseModel):
    success: bool = True
    count: int
    data: List[RegionOut]


class EstacionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    nombre: str
    codigo_conagua: str
    region_id: int
    cuerpo_agua: str
    municipio: str
    latitud: float
    longitud: float
    nivel_riesgo_actual: NivelRiesgo
    base_dbo5: float
    base_ica: float


class EstacionesListResponse(BaseModel):
    success: bool = True
    count: int
    data: List[EstacionOut]


class MedicionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: Optional[int] = None
    estacion_id: str
    fecha: str
    anio: int
    mes: int
    es_temporada_lluvia: int
    dbo5: float
    dqo: float
    sst: float
    coliformes_fecales: float
    ph: float
    oxigeno_disuelto: float
    ica: float
    nivel_riesgo: NivelRiesgo
    origen_etl: str = "conagua_etl"


class MedicionesListResponse(BaseModel):
    success: bool = True
    count: int
    data: List[MedicionOut]


class PrediccionMLOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    estacion_id: str
    fecha_proyeccion: str
    dbo5_predicho: float
    dqo_predicho: float
    ica_predicho: float
    nivel_riesgo_predicho: NivelRiesgo
    probabilidad_confianza: float = Field(..., ge=0.0, le=1.0)
    modelo_utilizado: str


class PrediccionesEstacionResponse(BaseModel):
    success: bool = True
    estacion_id: str
    meses_proyectados: int
    predicciones: List[PrediccionMLOut]


class PrediccionesListResponse(BaseModel):
    success: bool = True
    count: int
    data: List[PrediccionMLOut]


class MLMetricasResponse(BaseModel):
    success: bool = True
    disponible: bool
    metricas: Dict[str, Any]


class EntrenamientoResponse(BaseModel):
    success: bool = True
    message: str
    metricas: Dict[str, Any]
    total_predicciones: int
    ejemplo: Optional[PrediccionMLOut] = None


class ETLEjecucionRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    split_strategy: Literal["temporal", "stratified"] = "temporal"
    subir_s3: bool = True
    sincronizar_postgres: bool = True


class ETLEjecucionResponse(BaseModel):
    success: bool = True
    message: str
    reporte_calidad: Dict[str, Any]
    rutas_almacenamiento: Dict[str, Any]
    registros_sincronizados_db: int = 0
