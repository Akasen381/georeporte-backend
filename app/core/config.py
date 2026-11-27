"""
Configuración centralizada del backend GeoReporte Seguro.
Carga variables de entorno desde .env de forma segura sin exponer credenciales.
"""

import os
from functools import lru_cache
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()


def _normalize_database_url(raw_url: Optional[str]) -> str:
    if not raw_url:
        return "sqlite:///./georeporte_local.db"
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql+psycopg2://", 1)
    if raw_url.startswith("postgresql://") and "+psycopg2" not in raw_url:
        return raw_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return raw_url


def _as_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "si"}


class Settings:
    """Parámetros de configuración de la aplicación."""

    def __init__(self) -> None:
        self.APP_NAME: str = os.getenv("APP_NAME", "GeoReporte Seguro API")
        self.APP_VERSION: str = os.getenv("APP_VERSION", "2.0.0")
        self.ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

        # Base de datos PostgreSQL (SQLAlchemy ORM)
        self.DATABASE_URL: str = _normalize_database_url(os.getenv("DATABASE_URL"))
        self.DB_SSLMODE: Optional[str] = os.getenv("DB_SSLMODE")
        self.DB_SSLROOTCERT: Optional[str] = os.getenv("DB_SSLROOTCERT")
        self.DB_ECHO: bool = _as_bool(os.getenv("DB_ECHO"), False)

        # Supabase Auth (opcional en pruebas locales; requerido para tokens móviles en producción)
        self.SUPABASE_URL: Optional[str] = os.getenv("SUPABASE_URL")
        self.SUPABASE_KEY: Optional[str] = os.getenv("SUPABASE_KEY")

        # Cloudinary (almacenamiento de imágenes de reportes)
        self.CLOUDINARY_CLOUD_NAME: Optional[str] = os.getenv("CLOUDINARY_CLOUD_NAME")
        self.CLOUDINARY_API_KEY: Optional[str] = os.getenv("CLOUDINARY_API_KEY")
        self.CLOUDINARY_API_SECRET: Optional[str] = os.getenv("CLOUDINARY_API_SECRET")

        # AWS S3 Data Warehouse
        self.AWS_ACCESS_KEY_ID: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID")
        self.AWS_SECRET_ACCESS_KEY: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.AWS_SESSION_TOKEN: Optional[str] = os.getenv("AWS_SESSION_TOKEN") or None
        self.AWS_REGION: str = os.getenv("AWS_REGION", "us-east-1")
        self.S3_BUCKET_NAME: Optional[str] = os.getenv("S3_BUCKET_NAME")
        self.S3_PREFIX: str = os.getenv("S3_PREFIX", "georeporte-dw").strip("/")
        self.S3_ENDPOINT_URL: Optional[str] = os.getenv("S3_ENDPOINT_URL") or None
        self.S3_ENABLED: bool = _as_bool(
            os.getenv("S3_ENABLED"),
            default=bool(self.S3_BUCKET_NAME and self.AWS_ACCESS_KEY_ID and self.AWS_SECRET_ACCESS_KEY),
        )
        self.LOCAL_DATA_LAKE_DIR: str = os.getenv(
            "LOCAL_DATA_LAKE_DIR",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_lake")),
        )

        # API / CORS / Streamlit
        cors_raw = os.getenv("CORS_ORIGINS", "*")
        self.CORS_ORIGINS: List[str] = [o.strip() for o in cors_raw.split(",") if o.strip()]
        self.API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

    @property
    def is_postgres(self) -> bool:
        return self.DATABASE_URL.startswith("postgresql")

    @property
    def supabase_configured(self) -> bool:
        return bool(self.SUPABASE_URL and self.SUPABASE_KEY)

    @property
    def cloudinary_configured(self) -> bool:
        return bool(
            self.CLOUDINARY_CLOUD_NAME
            and self.CLOUDINARY_API_KEY
            and self.CLOUDINARY_API_SECRET
        )


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
