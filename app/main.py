"""
Aplicación principal FastAPI - GeoReporte Seguro API.
Integra SQLAlchemy ORM + PostgreSQL, esquemas Pydantic, Supabase Auth,
Cloudinary/S3 para evidencias y el módulo de Hidrología + ML + ETL.
"""

import os
import traceback
from contextlib import asynccontextmanager
from typing import Optional

import cloudinary
import cloudinary.uploader
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.auth import verificar_usuario_autenticado
from app.core.config import settings
from app.db.database import check_db_connection, get_db, init_db
from app.db.models import EvidenciaORM, ProfileORM, ReporteORM
from app.etl.s3_warehouse import S3DataWarehouse
from app.ml.model_trainer import ml_pipeline
from app.routers.hidrologia import router as hidrologia_router
from app.schemas.common import HealthResponse, RootStatusResponse
from app.schemas.reportes import (
    EvidenciaOut,
    ReporteCreatedData,
    ReporteCreateResponse,
    ReporteDetailResponse,
    ReporteEstadoUpdate,
    ReporteListResponse,
    ReporteOut,
)

if settings.cloudinary_configured:
    cloudinary.config(
        cloud_name=settings.CLOUDINARY_CLOUD_NAME,
        api_key=settings.CLOUDINARY_API_KEY,
        api_secret=settings.CLOUDINARY_API_SECRET,
        secure=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    ml_pipeline.cargar_modelos()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="API geoespacial, ETL en S3 y Machine Learning para monitoreo hídrico y reportes ciudadanos en Puebla.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    hidrologia_router,
    prefix="/api/v1/hidrologia",
    tags=["Monitoreo Hídrico y ML Puebla"],
)


def _serializar_reporte(reporte: ReporteORM) -> ReporteOut:
    return ReporteOut(
        id=str(reporte.id),
        titulo=str(reporte.titulo),
        descripcion=str(reporte.descripcion),
        latitud=float(reporte.latitud),
        longitud=float(reporte.longitud),
        usuario_id=str(reporte.usuario_id),
        usuario_email=str(reporte.usuario_email or ""),
        estado=reporte.estado,
        creado_en=reporte.creado_en.isoformat() if reporte.creado_en else "",
        evidencias=[
            EvidenciaOut(id=str(ev.id), url_imagen=str(ev.url_imagen))
            for ev in (reporte.evidencias or [])
        ],
    )


@app.get("/", response_model=RootStatusResponse)
def read_root():
    return RootStatusResponse(
        status="online",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
    )


@app.get("/health", response_model=HealthResponse)
def health_check():
    db_ok = check_db_connection()
    ml_ready = ml_pipeline.modelo_regresion is not None and ml_pipeline.modelo_clasificacion is not None
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        database_connected=db_ok,
        database_dialect="postgresql" if settings.is_postgres else "sqlite",
        s3_enabled=settings.S3_ENABLED,
        s3_bucket=settings.S3_BUCKET_NAME,
        ml_models_ready=ml_ready,
        version=settings.APP_VERSION,
    )


@app.get("/api/v1/reportes", response_model=ReporteListResponse)
def obtener_reportes(
    estado: Optional[str] = Query(default=None),
    usuario=Depends(verificar_usuario_autenticado),
    db: Session = Depends(get_db),
):
    """Lista los reportes ciudadanos desde PostgreSQL mediante SQLAlchemy ORM."""
    query = db.query(ReporteORM)
    if estado:
        query = query.filter(ReporteORM.estado == estado)
    reportes = query.order_by(ReporteORM.creado_en.desc()).all()
    data = [_serializar_reporte(r) for r in reportes]
    return ReporteListResponse(success=True, count=len(data), data=data)


@app.get("/api/v1/reportes/publicos", response_model=ReporteListResponse)
def obtener_reportes_publicos(
    estado: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """Endpoint de solo lectura para analítica en Streamlit (sin exponer tokens)."""
    query = db.query(ReporteORM)
    if estado:
        query = query.filter(ReporteORM.estado == estado)
    reportes = query.order_by(ReporteORM.creado_en.desc()).limit(limit).all()
    data = [_serializar_reporte(r) for r in reportes]
    return ReporteListResponse(success=True, count=len(data), data=data)


@app.get("/api/v1/reportes/{reporte_id}", response_model=ReporteDetailResponse)
def obtener_reporte_detalle(
    reporte_id: str,
    usuario=Depends(verificar_usuario_autenticado),
    db: Session = Depends(get_db),
):
    reporte = db.get(ReporteORM, reporte_id)
    if not reporte:
        raise HTTPException(status_code=404, detail="Reporte no encontrado")
    return ReporteDetailResponse(success=True, data=_serializar_reporte(reporte))


@app.patch("/api/v1/reportes/{reporte_id}/estado", response_model=ReporteDetailResponse)
def actualizar_estado_reporte(
    reporte_id: str,
    payload: ReporteEstadoUpdate,
    usuario=Depends(verificar_usuario_autenticado),
    db: Session = Depends(get_db),
):
    reporte = db.get(ReporteORM, reporte_id)
    if not reporte:
        raise HTTPException(status_code=404, detail="Reporte no encontrado")
    reporte.estado = payload.estado
    db.commit()
    db.refresh(reporte)
    return ReporteDetailResponse(success=True, data=_serializar_reporte(reporte))


@app.post("/api/v1/reportes", response_model=ReporteCreateResponse)
async def crear_reporte(
    titulo: str = Form(..., min_length=3, max_length=200),
    descripcion: str = Form(..., min_length=5, max_length=4000),
    latitud: float = Form(..., ge=-90.0, le=90.0),
    longitud: float = Form(..., ge=-180.0, le=180.0),
    imagen: UploadFile = File(...),
    usuario=Depends(verificar_usuario_autenticado),
    db: Session = Depends(get_db),
):
    """Crea un reporte ciudadano con evidencia fotográfica y lo persiste en PostgreSQL."""
    # 1. Subida de imagen (Cloudinary o S3/local fallback)
    try:
        archivo_bytes = await imagen.read()
        if settings.cloudinary_configured:
            upload_result = cloudinary.uploader.upload(
                archivo_bytes,
                folder="reportcity/reportes",
                cloud_name=settings.CLOUDINARY_CLOUD_NAME,
                api_key=settings.CLOUDINARY_API_KEY,
                api_secret=settings.CLOUDINARY_API_SECRET,
            )
            imagen_url = str(upload_result.get("secure_url"))
        else:
            warehouse = S3DataWarehouse()
            filename = os.path.basename(imagen.filename or "evidencia.jpg")
            res = warehouse.upload_bytes(
                data=archivo_bytes,
                zone="evidencias",
                relative_path=f"{usuario['id']}/{filename}",
                content_type=imagen.content_type or "image/jpeg",
            )
            imagen_url = res.get("s3_uri") or f"local://{res['s3_key']}"
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error al almacenar imagen: {exc}")

    # 2. Persistencia transaccional en PostgreSQL vía SQLAlchemy ORM
    try:
        perfil = db.get(ProfileORM, usuario["id"])
        if perfil is None:
            email_str = str(usuario.get("email") or "")
            nombre_default = email_str.split("@")[0] if "@" in email_str else "Ciudadano"
            perfil = ProfileORM(
                id=usuario["id"],
                nombre=nombre_default,
                email=email_str,
                rol="ciudadano",
            )
            db.add(perfil)
            db.flush()

        nuevo_reporte = ReporteORM(
            usuario_id=usuario["id"],
            usuario_email=usuario.get("email") or "",
            titulo=titulo,
            descripcion=descripcion,
            latitud=latitud,
            longitud=longitud,
            estado="pendiente",
        )
        db.add(nuevo_reporte)
        db.flush()

        nueva_evidencia = EvidenciaORM(
            reporte_id=nuevo_reporte.id,
            url_imagen=imagen_url,
        )
        db.add(nueva_evidencia)
        db.commit()
        db.refresh(nuevo_reporte)
        db.refresh(nueva_evidencia)

        return ReporteCreateResponse(
            success=True,
            message="Reporte creado exitosamente",
            data=ReporteCreatedData(
                id=str(nuevo_reporte.id),
                titulo=str(nuevo_reporte.titulo),
                estado=nuevo_reporte.estado,
                evidencia=EvidenciaOut(
                    id=str(nueva_evidencia.id),
                    url_imagen=str(nueva_evidencia.url_imagen),
                ),
            ),
        )
    except Exception as exc:
        db.rollback()
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Error en base de datos: {exc}")
