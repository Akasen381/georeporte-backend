# Arquitectura del Sistema y Despliegue en AWS EC2

## 1. Visión General de Arquitectura

GeoReporte Seguro sigue una arquitectura desacoplada orientada a la nube en AWS:

```mermaid
flowchart LR
    Mobile["Cliente Móvil (GeoReporte App)"] -->|"HTTPS / Bearer JWT + Multipart"| Nginx["Nginx Reverse Proxy (:80 / :443) en EC2"]
    Analyst["Analista / Público"] -->|"HTTPS / WebSockets"| Nginx

    Nginx -->|"/api/*, /docs, /health"| FastAPI["FastAPI + Uvicorn (:8000) [systemd]"]
    Nginx -->|"/*"| Streamlit["Streamlit Dashboard (:8501) [systemd]"]

    FastAPI -->|"Supabase Auth JWT"| Supabase["Supabase Auth"]
    FastAPI -->|"Imágenes Evidencia"| Cloudinary["Cloudinary CDN"]
    FastAPI -->|"SQLAlchemy ORM"| Postgres[("PostgreSQL (AWS RDS / Supabase DB)")]
    Streamlit -->|"Consultas / API"| Postgres

    ETL["ETL Pipeline (app/etl/pipeline.py)"] -->|"boto3 PutObject/GetObject"| S3[("AWS S3 Data Warehouse: raw / processed / artifacts")]
    ETL -->|"SQLAlchemy Sync"| Postgres
    ML["ML Pipeline (RandomForest + XGBoost)"] -->|"Carga/Guarda .joblib y métricas"| S3
```

---

## 2. Coherencia Backend (AWS EC2) ↔ Cliente Móvil

Para garantizar cero regresiones con la aplicación móvil:
- Se mantiene el contrato exacto de los endpoints consumidos por el cliente móvil:
  - `GET /` retorna `"status": "online"`.
  - `GET /api/v1/reportes` y `POST /api/v1/reportes` conservan los campos `titulo`, `descripcion`, `latitud`, `longitud`, `imagen`, `usuario_id`, `usuario_email`, `estado`, `creado_en` y `evidencias`, ahora respaldados transaccionalmente por **SQLAlchemy ORM + PostgreSQL** y validados con **Pydantic v2**.
  - `GET /api/v1/hidrologia/puebla/regiones`, `GET /api/v1/hidrologia/estaciones` y `GET /api/v1/hidrologia/estaciones/{estacion_id}/predicciones` mantienen la misma estructura de respuesta JSON (`success`, `count`/`predicciones`, etc.).
- `CORS_ORIGINS` configurable y proxy Nginx con `client_max_body_size 20M` para soportar fotografías enviadas desde dispositivos móviles.

---

## 3. Data Warehouse en AWS S3 (`boto3`)

Estructura estándar del bucket (`s3://<S3_BUCKET_NAME>/<S3_PREFIX>/`):
- `raw/conagua_puebla/dataset_raw.csv`: Ingesta cruda histórica.
- `processed/conagua_puebla/dataset_clean.csv`: Dataset limpio tras imputación de nulos y tratamiento de outliers.
- `processed/conagua_puebla/train.csv` y `test.csv`: Partición temporal sin fuga de datos.
- `processed/conagua_puebla/etl_quality_report.json`: Auditoría de calidad de datos.
- `artifacts/models/`: Artefactos serializados (`modelo_series_temporales.joblib`, `modelo_clasificador_riesgo.joblib`, `encoders.joblib`, `metrics_report.json`).
- `evidencias/`: Respaldo opcional de imágenes de reportes.

---

## 4. Configuración de Red, Puertos y Security Groups (AWS EC2)

### Reglas de Entrada recomendadas (Inbound Security Group — EC2)

| Tipo | Protocolo | Puerto | Origen | Propósito |
|---|---|---|---|---|
| SSH | TCP | `22` | IP del administrador (`/32`) | Administración segura (nunca `0.0.0.0/0`) |
| HTTP | TCP | `80` | `0.0.0.0/0` | Nginx Reverse Proxy (API + Streamlit) |
| HTTPS | TCP | `443` | `0.0.0.0/0` | Tráfico cifrado SSL/TLS (Certbot / ALB) |
| Custom TCP | TCP | `8000` | `0.0.0.0/0` *(opcional si móvil accede directo sin Nginx)* | Uvicorn / FastAPI |
| Custom TCP | TCP | `8501` | `0.0.0.0/0` *(opcional si se accede directo sin Nginx)* | Streamlit Dashboard |

### Security Group de Base de Datos (AWS RDS PostgreSQL)
- **Puerto `5432` (PostgreSQL):** Permitir tráfico **únicamente desde el Security Group de la instancia EC2** (nunca abierto públicamente a `0.0.0.0/0`).

---

## 5. Protección de Secretos y Servicios Activos en EC2

1. **Protección de `.env`:**
   - `.env` está excluido en `.gitignore` para evitar exposición en control de versiones.
   - En la instancia EC2 debe residir en `/opt/georeporte-backend/.env` con permisos estrictos `chmod 600 .env` y propietario `ubuntu:www-data` (o usuario de servicio).
2. **Aprovisionamiento automatizado:**
   ```bash
   sudo bash deploy/ec2/setup_ec2.sh
   ```
3. **Verificación de servicios activos y URL operativa:**
   ```bash
   sudo systemctl status georeporte-api georeporte-streamlit nginx
   curl -s http://127.0.0.1:8000/health
   curl -s http://<EC2_PUBLIC_IP>/api/v1/hidrologia/puebla/regiones
   ```
   - URL del Tablero Analítico Streamlit: `http://<EC2_PUBLIC_IP>/` (o `:8501`)
   - URL de API Documentada (Swagger): `http://<EC2_PUBLIC_IP>/docs`
