"""
Modelos ORM de SQLAlchemy para PostgreSQL.
Cubre reportes ciudadanos, evidencias, catálogo hidrológico, mediciones ETL,
predicciones de Machine Learning y auditoría de ejecuciones ETL.
"""

import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    String,
    Text,
    Float,
    Integer,
    DateTime,
    ForeignKey,
    UniqueConstraint,
    CheckConstraint,
)
from sqlalchemy.orm import relationship
from app.db.database import Base, GUID


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class ProfileORM(Base):
    __tablename__ = "profiles"

    id = Column(GUID(), primary_key=True, default=_new_uuid)
    nombre = Column(String(150), nullable=False)
    email = Column(String(255), nullable=True, index=True)
    rol = Column(String(30), nullable=False, default="ciudadano")
    creado_en = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    reportes = relationship("ReporteORM", back_populates="usuario", cascade="all, delete-orphan")


class ReporteORM(Base):
    __tablename__ = "reportes"
    __table_args__ = (
        CheckConstraint(
            "estado IN ('pendiente', 'en_progreso', 'resuelto', 'rechazado')",
            name="ck_reportes_estado",
        ),
    )

    id = Column(GUID(), primary_key=True, default=_new_uuid)
    usuario_id = Column(GUID(), ForeignKey("profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    usuario_email = Column(String(255), nullable=True)
    titulo = Column(String(200), nullable=False)
    descripcion = Column(Text, nullable=False)
    latitud = Column(Float, nullable=False)
    longitud = Column(Float, nullable=False)
    estado = Column(String(30), nullable=False, default="pendiente", index=True)
    creado_en = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    usuario = relationship("ProfileORM", back_populates="reportes")
    evidencias = relationship("EvidenciaORM", back_populates="reporte", cascade="all, delete-orphan")


class EvidenciaORM(Base):
    __tablename__ = "evidencias"

    id = Column(GUID(), primary_key=True, default=_new_uuid)
    reporte_id = Column(GUID(), ForeignKey("reportes.id", ondelete="CASCADE"), nullable=False, index=True)
    url_imagen = Column(Text, nullable=False)
    creado_en = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    reporte = relationship("ReporteORM", back_populates="evidencias")


class RegionHidrologicaORM(Base):
    __tablename__ = "regiones_hidrologicas"

    id = Column(Integer, primary_key=True, autoincrement=False)
    nombre = Column(String(120), nullable=False)
    descripcion = Column(Text, nullable=False)
    color_hex = Column(String(16), nullable=False)
    centro_lat = Column(Float, nullable=False)
    centro_lng = Column(Float, nullable=False)
    nivel_riesgo_actual = Column(String(20), nullable=False)

    estaciones = relationship("EstacionMonitoreoORM", back_populates="region")


class EstacionMonitoreoORM(Base):
    __tablename__ = "estaciones_monitoreo"

    id = Column(String(40), primary_key=True)
    nombre = Column(String(160), nullable=False)
    codigo_conagua = Column(String(60), nullable=False, unique=True)
    region_id = Column(Integer, ForeignKey("regiones_hidrologicas.id"), nullable=False, index=True)
    cuerpo_agua = Column(String(120), nullable=False)
    municipio = Column(String(120), nullable=False)
    latitud = Column(Float, nullable=False)
    longitud = Column(Float, nullable=False)
    nivel_riesgo_actual = Column(String(20), nullable=False)
    base_dbo5 = Column(Float, nullable=False)
    base_ica = Column(Float, nullable=False)

    region = relationship("RegionHidrologicaORM", back_populates="estaciones")
    mediciones = relationship("MedicionHidrologicaORM", back_populates="estacion", cascade="all, delete-orphan")
    predicciones = relationship("PrediccionMLORM", back_populates="estacion", cascade="all, delete-orphan")


class MedicionHidrologicaORM(Base):
    __tablename__ = "mediciones_hidrologicas"
    __table_args__ = (
        UniqueConstraint("estacion_id", "fecha", name="uq_medicion_estacion_fecha"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    estacion_id = Column(String(40), ForeignKey("estaciones_monitoreo.id", ondelete="CASCADE"), nullable=False, index=True)
    fecha = Column(String(10), nullable=False, index=True)
    anio = Column(Integer, nullable=False, index=True)
    mes = Column(Integer, nullable=False)
    es_temporada_lluvia = Column(Integer, nullable=False)
    dbo5 = Column(Float, nullable=False)
    dqo = Column(Float, nullable=False)
    sst = Column(Float, nullable=False)
    coliformes_fecales = Column(Float, nullable=False)
    ph = Column(Float, nullable=False)
    oxigeno_disuelto = Column(Float, nullable=False)
    ica = Column(Float, nullable=False)
    nivel_riesgo = Column(String(20), nullable=False, index=True)
    origen_etl = Column(String(80), nullable=False, default="conagua_etl")
    creado_en = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    estacion = relationship("EstacionMonitoreoORM", back_populates="mediciones")


class PrediccionMLORM(Base):
    __tablename__ = "predicciones_ml"
    __table_args__ = (
        UniqueConstraint("estacion_id", "fecha_proyeccion", name="uq_prediccion_estacion_fecha"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    estacion_id = Column(String(40), ForeignKey("estaciones_monitoreo.id", ondelete="CASCADE"), nullable=False, index=True)
    fecha_proyeccion = Column(String(10), nullable=False, index=True)
    dbo5_predicho = Column(Float, nullable=False)
    dqo_predicho = Column(Float, nullable=False)
    ica_predicho = Column(Float, nullable=False)
    nivel_riesgo_predicho = Column(String(20), nullable=False)
    probabilidad_confianza = Column(Float, nullable=False)
    modelo_utilizado = Column(String(120), nullable=False)
    creado_en = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    actualizado_en = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    estacion = relationship("EstacionMonitoreoORM", back_populates="predicciones")


class ETLEjecucionORM(Base):
    __tablename__ = "etl_ejecuciones"

    id = Column(Integer, primary_key=True, autoincrement=True)
    fecha_ejecucion = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    registros_crudos = Column(Integer, nullable=False)
    registros_procesados = Column(Integer, nullable=False)
    registros_train = Column(Integer, nullable=False)
    registros_test = Column(Integer, nullable=False)
    nulos_imputados = Column(Integer, nullable=False, default=0)
    outliers_tratados = Column(Integer, nullable=False, default=0)
    s3_raw_key = Column(String(255), nullable=True)
    s3_processed_key = Column(String(255), nullable=True)
    estado = Column(String(30), nullable=False, default="completado")
    detalle_json = Column(Text, nullable=True)
