"""
Router de Hidrología, ETL, Data Warehouse S3 y Predicción ML para el Estado de Puebla.
Persiste y consulta datos mediante SQLAlchemy ORM + PostgreSQL y expone esquemas Pydantic.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.database import get_db, seed_catalogs
from app.db.models import (
    EstacionMonitoreoORM,
    MedicionHidrologicaORM,
    PrediccionMLORM,
    RegionHidrologicaORM,
)
from app.etl.pipeline import HidrologiaETLPipeline
from app.ml.model_trainer import ml_pipeline
from app.schemas.hidrologia import (
    EntrenamientoResponse,
    EstacionesListResponse,
    EstacionOut,
    ETLEjecucionRequest,
    ETLEjecucionResponse,
    MedicionesListResponse,
    MedicionOut,
    MLMetricasResponse,
    PrediccionesEstacionResponse,
    PrediccionesListResponse,
    PrediccionMLOut,
    RegionesListResponse,
    RegionOut,
)

router = APIRouter()


@router.get("/puebla/regiones", response_model=RegionesListResponse)
def obtener_regiones(db: Session = Depends(get_db)):
    """Retorna las 7 regiones geográficas de Puebla desde PostgreSQL."""
    seed_catalogs(db)
    regiones = db.query(RegionHidrologicaORM).order_by(RegionHidrologicaORM.id).all()
    data = [RegionOut.model_validate(r) for r in regiones]
    return RegionesListResponse(success=True, count=len(data), data=data)


@router.get("/estaciones", response_model=EstacionesListResponse)
def obtener_estaciones(
    region_id: Optional[int] = Query(default=None, ge=1, le=7),
    nivel_riesgo: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Retorna el catálogo de estaciones de monitoreo RNMCA CONAGUA en Puebla."""
    seed_catalogs(db)
    query = db.query(EstacionMonitoreoORM)
    if region_id is not None:
        query = query.filter(EstacionMonitoreoORM.region_id == region_id)
    if nivel_riesgo is not None:
        query = query.filter(EstacionMonitoreoORM.nivel_riesgo_actual == nivel_riesgo)

    estaciones = query.order_by(EstacionMonitoreoORM.id).all()
    data = [EstacionOut.model_validate(e) for e in estaciones]
    return EstacionesListResponse(success=True, count=len(data), data=data)


@router.get("/mediciones", response_model=MedicionesListResponse)
def obtener_mediciones(
    estacion_id: Optional[str] = Query(default=None),
    region_id: Optional[int] = Query(default=None, ge=1, le=7),
    anio: Optional[int] = Query(default=None, ge=2000, le=2100),
    nivel_riesgo: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
    db: Session = Depends(get_db),
):
    """Consulta mediciones hidrológicas limpias almacenadas en PostgreSQL tras el ETL."""
    if db.query(MedicionHidrologicaORM).count() == 0:
        etl = HidrologiaETLPipeline()
        etl.run(save_to_storage=False, db=db)

    query = db.query(MedicionHidrologicaORM).join(EstacionMonitoreoORM)
    if estacion_id:
        query = query.filter(MedicionHidrologicaORM.estacion_id == estacion_id)
    if region_id is not None:
        query = query.filter(EstacionMonitoreoORM.region_id == region_id)
    if anio is not None:
        query = query.filter(MedicionHidrologicaORM.anio == anio)
    if nivel_riesgo:
        query = query.filter(MedicionHidrologicaORM.nivel_riesgo == nivel_riesgo)

    rows = (
        query.order_by(MedicionHidrologicaORM.fecha.desc(), MedicionHidrologicaORM.estacion_id)
        .limit(limit)
        .all()
    )
    data = [MedicionOut.model_validate(r) for r in rows]
    return MedicionesListResponse(success=True, count=len(data), data=data)


@router.get("/predicciones", response_model=PrediccionesListResponse)
def listar_predicciones(
    estacion_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Lista las predicciones ML almacenadas en PostgreSQL."""
    query = db.query(PrediccionMLORM)
    if estacion_id:
        query = query.filter(PrediccionMLORM.estacion_id == estacion_id)
    rows = query.order_by(PrediccionMLORM.estacion_id, PrediccionMLORM.fecha_proyeccion).all()
    data = [PrediccionMLOut.model_validate(r) for r in rows]
    return PrediccionesListResponse(success=True, count=len(data), data=data)


@router.get("/estaciones/{estacion_id}/predicciones", response_model=PrediccionesEstacionResponse)
def predecir_estacion(
    estacion_id: str,
    meses: int = Query(2, ge=1, le=12),
    db: Session = Depends(get_db),
):
    """
    Ejecuta en tiempo real la inferencia de ambos modelos de ML para la estación solicitada
    y persiste las proyecciones en PostgreSQL.
    """
    try:
        seed_catalogs(db)
        predicciones = ml_pipeline.predecir_futuro_estacion(estacion_id, meses_adelante=meses)

        for pred in predicciones:
            existing = (
                db.query(PrediccionMLORM)
                .filter(
                    PrediccionMLORM.estacion_id == pred["estacion_id"],
                    PrediccionMLORM.fecha_proyeccion == pred["fecha_proyeccion"],
                )
                .first()
            )
            if existing is None:
                existing = PrediccionMLORM(
                    estacion_id=pred["estacion_id"],
                    fecha_proyeccion=pred["fecha_proyeccion"],
                )
                db.add(existing)
            existing.dbo5_predicho = pred["dbo5_predicho"]
            existing.dqo_predicho = pred["dqo_predicho"]
            existing.ica_predicho = pred["ica_predicho"]
            existing.nivel_riesgo_predicho = pred["nivel_riesgo_predicho"]
            existing.probabilidad_confianza = pred["probabilidad_confianza"]
            existing.modelo_utilizado = pred["modelo_utilizado"]
        db.commit()

        return PrediccionesEstacionResponse(
            success=True,
            estacion_id=estacion_id,
            meses_proyectados=meses,
            predicciones=[PrediccionMLOut(**p) for p in predicciones],
        )
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en inferencia de ML: {str(e)}")


@router.get("/ml/metricas", response_model=MLMetricasResponse)
def obtener_metricas_ml():
    """Retorna las métricas formales de evaluación, CV e hiperparámetros de los modelos."""
    metricas = ml_pipeline.obtener_metricas()
    return MLMetricasResponse(
        success=True,
        disponible=bool(metricas),
        metricas=metricas,
    )


@router.post("/ml/entrenar-y-actualizar", response_model=EntrenamientoResponse)
def entrenar_modelos(db: Session = Depends(get_db)):
    """
    Ejecuta ETL formal, reentrena ambos modelos (RandomForest + XGBoost) con CV y GridSearchCV,
    guarda artefactos en disco/S3 y persiste proyecciones en PostgreSQL.
    """
    try:
        metricas = ml_pipeline.entrenar(db=db)
        predicciones_generadas = ml_pipeline.generar_y_sincronizar_todas_las_estaciones(db=db)

        return EntrenamientoResponse(
            success=True,
            message="Modelos reentrenados con validación cruzada y proyecciones actualizadas en PostgreSQL.",
            metricas=metricas,
            total_predicciones=len(predicciones_generadas),
            ejemplo=PrediccionMLOut(**predicciones_generadas[0]) if predicciones_generadas else None,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al entrenar modelos: {str(e)}")


@router.post("/etl/ejecutar", response_model=ETLEjecucionResponse)
def ejecutar_etl(
    payload: ETLEjecucionRequest = ETLEjecucionRequest(),
    db: Session = Depends(get_db),
):
    """Ejecuta el pipeline ETL completo (Extract, limpieza de nulos/outliers, split train/test, carga S3 + PostgreSQL)."""
    try:
        etl = HidrologiaETLPipeline()
        resultado = etl.run(
            test_size=payload.test_size,
            split_strategy=payload.split_strategy,
            save_to_storage=payload.subir_s3,
            db=db if payload.sincronizar_postgres else None,
        )
        return ETLEjecucionResponse(
            success=True,
            message="Pipeline ETL ejecutado exitosamente.",
            reporte_calidad=resultado["quality_report"],
            rutas_almacenamiento=resultado["storage_paths"],
            registros_sincronizados_db=resultado["db_synced_records"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al ejecutar ETL: {str(e)}")
