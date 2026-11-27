# GeoReporte Seguro — Backend, Data Warehouse S3, ML & Observatorio Streamlit

Plataforma integral de monitoreo ambiental ciudadano e inteligencia hídrica para las **7 regiones hidrológicas del Estado de Puebla** (CONAGUA / RNMCA + NOM-001-SEMARNAT-2021).

---

## Características Principales

1. **Data Warehouse en AWS S3 (`boto3`) y Pipeline ETL Formal (`app/etl/`)**
   - Ingesta y almacenamiento por zonas (`raw/`, `processed/`, `artifacts/`, `evidencias/`) en Amazon S3 mediante `boto3` (con espejo local `data_lake/` para operación offline).
   - Limpieza formal: validación de fechas, deduplicación por `(estacion_id, fecha)`, imputación de nulos por mediana de estación, tratamiento de outliers mediante cercas IQR + cotas físicas y partición temporal `train`/`test` sin fuga de datos.

2. **Machine Learning Evaluado y Optimizado (`app/ml/model_trainer.py`)**
   - **Modelo 1 (`RandomForestRegressor`):** Proyección multi-salida (`DBO5`, `DQO`, `ICA`) con `GridSearchCV` y validación cruzada `KFold(5)`. Métricas test: `R² = 0.9845`, `RMSE = 6.8549`, `MAE = 4.4251`.
   - **Modelo 2 (`XGBClassifier`):** Clasificación del semáforo de riesgo (`Bajo`, `Medio`, `Alto`, `Critico`) con `GridSearchCV` y `StratifiedKFold(5)`. Métricas test: `Accuracy = 0.9907`, `F1-Weighted = 0.9907`, `ROC-AUC OvR = 1.0000`.

3. **Persistencia con SQLAlchemy ORM + PostgreSQL y Esquemas Pydantic (`app/db/`, `app/schemas/`)**
   - Modelos ORM para `profiles`, `reportes`, `evidencias`, `regiones_hidrologicas`, `estaciones_monitoreo`, `mediciones_hidrologicas`, `predicciones_ml` y `etl_ejecuciones`.
   - Validación estricta de entrada/salida con Pydantic v2 manteniendo total compatibilidad con el contrato JSON del cliente móvil.

4. **Observatorio Analítico en Streamlit (`streamlit_app.py`)**
   - Tablero interactivo con **Storytelling en 4 Actos**, filtros dinámicos (regiones, estaciones, años, temporada lluvias/estiaje, riesgo, horizonte ML), mapas geoespaciales, matriz de confusión, métricas ML y auditoría S3/ETL.

---

## Estructura del Repositorio

```text
georeporte-backend/
├── app/
│   ├── core/config.py           # Configuración centralizada (.env)
│   ├── db/
│   │   ├── database.py          # Motor SQLAlchemy (PostgreSQL / SQLite test) y seeding
│   │   └── models.py            # Modelos ORM (reportes, hidrología, ETL, ML)
│   ├── etl/
│   │   ├── s3_warehouse.py      # Conector AWS S3 (boto3) por zonas raw/processed/artifacts
│   │   └── pipeline.py          # ETL formal: nulos, outliers IQR, split train/test
│   ├── ml/
│   │   ├── conagua_dataset.py   # Generador calibrado RNMCA Puebla
│   │   ├── model_trainer.py     # GridSearchCV, CV, métricas R²/RMSE/F1/ROC-AUC e inferencia
│   │   └── saved_models/        # Artefactos .joblib y metrics_report.json
│   ├── routers/
│   │   └── hidrologia.py        # Endpoints /api/v1/hidrologia/*
│   ├── schemas/                 # Esquemas Pydantic v2 (common, reportes, hidrologia)
│   ├── auth.py                  # Validación Bearer JWT (Supabase Auth)
│   └── main.py                  # FastAPI entrypoint y endpoints /api/v1/reportes
├── deploy/ec2/                  # Scripts systemd, Nginx y aprovisionamiento EC2
├── docs/
│   ├── ARQUITECTURA.md          # Arquitectura Cloud AWS, Security Groups y flujo móvil
│   └── REPORTE_TECNICO.md       # Reporte técnico ETL, ML y hallazgos en Puebla
├── tests/                       # Suite automatizada pytest (ETL, S3, ML, ORM, API)
├── streamlit_app.py             # Frontend analítico interactivo con Storytelling
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

---

## Instalación y Ejecución Local

```bash
# 1. Crear entorno virtual e instalar dependencias
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Configurar variables de entorno y proteger permisos
cp .env.example .env
chmod 600 .env

# 3. Ejecutar ETL + Entrenamiento y Evaluación ML
python -m app.ml.model_trainer

# 4. Iniciar Backend FastAPI (puerto 8000)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 5. Iniciar Tablero Streamlit (puerto 8501)
streamlit run streamlit_app.py --server.port 8501
```

---

## Endpoints Principales de la API

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Estado básico del servicio (`{"status": "online"}`) |
| `GET` | `/health` | Salud de PostgreSQL, AWS S3 y modelos ML |
| `GET` | `/api/v1/reportes` | Lista reportes ciudadanos (autenticado Bearer JWT) |
| `POST` | `/api/v1/reportes` | Crea reporte con imagen (`multipart/form-data`, contrato móvil) |
| `PATCH` | `/api/v1/reportes/{id}/estado` | Actualiza estado (`pendiente`, `en_progreso`, `resuelto`, `rechazado`) |
| `GET` | `/api/v1/hidrologia/puebla/regiones` | Las 7 regiones hidrológicas de Puebla |
| `GET` | `/api/v1/hidrologia/estaciones` | Catálogo de 9 estaciones CONAGUA RNMCA |
| `GET` | `/api/v1/hidrologia/mediciones` | Mediciones limpias tras ETL en PostgreSQL |
| `GET` | `/api/v1/hidrologia/estaciones/{id}/predicciones` | Predicciones ML futuras por estación |
| `GET` | `/api/v1/hidrologia/ml/metricas` | Métricas formales (R², RMSE, F1, ROC-AUC, CV, hiperparámetros) |
| `POST` | `/api/v1/hidrologia/ml/entrenar-y-actualizar` | Ejecuta ETL + GridSearchCV + actualiza predicciones en PostgreSQL |
| `POST` | `/api/v1/hidrologia/etl/ejecutar` | Ejecuta pipeline ETL hacia S3 (`boto3`) y PostgreSQL |

---

## Pruebas Automatizadas

```bash
./venv/bin/pytest -v
```

---

## Despliegue en AWS EC2

Consulta la guía completa de arquitectura, Security Groups, protección de `.env`, `systemd` y Nginx en [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md) y los scripts en `deploy/ec2/`.
