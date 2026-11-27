"""
Configuración de SQLAlchemy ORM y gestión de sesiones con PostgreSQL.
Incluye compatibilidad con SQLite para pruebas automatizadas locales.
"""

import os
from typing import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from sqlalchemy.types import TypeDecorator, CHAR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from app.core.config import settings


class GUID(TypeDecorator):
    """Tipo UUID portable: UUID nativo en PostgreSQL y CHAR(36) en SQLite."""

    impl = CHAR
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_UUID(as_uuid=False))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return value
        return str(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return value
        return str(value)


def _build_engine():
    connect_args = {}
    url = settings.DATABASE_URL

    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    elif url.startswith("postgresql"):
        if settings.DB_SSLMODE:
            connect_args["sslmode"] = settings.DB_SSLMODE
        if settings.DB_SSLROOTCERT and os.path.exists(settings.DB_SSLROOTCERT):
            connect_args["sslrootcert"] = settings.DB_SSLROOTCERT

    engine_kwargs = {
        "echo": settings.DB_ECHO,
        "pool_pre_ping": True,
        "connect_args": connect_args,
    }
    if url.startswith("postgresql"):
        engine_kwargs["pool_size"] = 5
        engine_kwargs["max_overflow"] = 10

    return create_engine(url, **engine_kwargs)


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """Dependencia de FastAPI para inyectar una sesión SQLAlchemy por petición."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_db_connection() -> bool:
    """Verifica conectividad activa con PostgreSQL/SQLite."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def init_db() -> None:
    """Crea tablas definidas en el ORM si aún no existen y siembra catálogos base."""
    from app.db import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_catalogs(db)
    finally:
        db.close()


def seed_catalogs(db: Session) -> None:
    """Inserta de manera idempotente las 7 regiones y 9 estaciones de Puebla."""
    from app.db.models import RegionHidrologicaORM, EstacionMonitoreoORM
    from app.ml.conagua_dataset import ESTACIONES_CONFIG

    regiones_default = [
        {
            "id": 1,
            "nombre": "Angelópolis / Valle de Puebla",
            "descripcion": "Cuenca del Alto Atoyac y Presa Manuel Ávila Camacho (Valsequillo)",
            "color_hex": "#2563EB",
            "centro_lat": 19.0414,
            "centro_lng": -98.2063,
            "nivel_riesgo_actual": "Critico",
        },
        {
            "id": 2,
            "nombre": "Sierra Norte",
            "descripcion": "Cuenca de los Ríos Necaxa y San Marcos",
            "color_hex": "#059669",
            "centro_lat": 20.2500,
            "centro_lng": -98.0000,
            "nivel_riesgo_actual": "Bajo",
        },
        {
            "id": 3,
            "nombre": "Zona de Teziutlán",
            "descripcion": "Sierra Nororiental: Cuencas de Teziutlán y Río Apulco",
            "color_hex": "#0D9488",
            "centro_lat": 19.8167,
            "centro_lng": -97.3667,
            "nivel_riesgo_actual": "Bajo",
        },
        {
            "id": 4,
            "nombre": "Ciudad Serdán",
            "descripcion": "Valle de Serdán: Acuífero Libres-Oriental y Ciudad Serdán",
            "color_hex": "#7C3AED",
            "centro_lat": 18.9872,
            "centro_lng": -97.4464,
            "nivel_riesgo_actual": "Medio",
        },
        {
            "id": 5,
            "nombre": "Valle de Atlixco y Matamoros",
            "descripcion": "Río Nexapa y afluentes agrícolas",
            "color_hex": "#DB2777",
            "centro_lat": 18.9000,
            "centro_lng": -98.4333,
            "nivel_riesgo_actual": "Alto",
        },
        {
            "id": 6,
            "nombre": "Axutla",
            "descripcion": "Mixteca Poblana: Cuenca del Río Mixteco y Axutla con estrés hídrico",
            "color_hex": "#D97706",
            "centro_lat": 18.1567,
            "centro_lng": -98.3431,
            "nivel_riesgo_actual": "Medio",
        },
        {
            "id": 7,
            "nombre": "Tehuacán y Sierra Negra",
            "descripcion": "Valle de Tehuacán y afluentes del Papaloapan",
            "color_hex": "#4F46E5",
            "centro_lat": 18.4600,
            "centro_lng": -97.3900,
            "nivel_riesgo_actual": "Alto",
        },
    ]

    for reg in regiones_default:
        existing = db.get(RegionHidrologicaORM, reg["id"])
        if not existing:
            db.add(RegionHidrologicaORM(**reg))

    db.flush()

    for est in ESTACIONES_CONFIG:
        existing_est = db.get(EstacionMonitoreoORM, est["id"])
        if not existing_est:
            db.add(
                EstacionMonitoreoORM(
                    id=est["id"],
                    nombre=est["nombre"],
                    codigo_conagua=f"RNMCA-{est['id']}",
                    region_id=est["region_id"],
                    cuerpo_agua=est.get("cuerpo_agua", est["nombre"]),
                    municipio=est["municipio"],
                    latitud=est["latitud"],
                    longitud=est["longitud"],
                    nivel_riesgo_actual=est["nivel_riesgo_tipico"],
                    base_dbo5=est["base_dbo5"],
                    base_ica=est["base_ica"],
                )
            )

    db.commit()
