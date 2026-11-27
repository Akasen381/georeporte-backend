# Reporte Técnico: ETL, Data Warehouse S3 y Evaluación ML (Puebla)

## 1. Objetivo y Contexto del Problema

Monitorear y proyectar la calidad del agua superficial y subterránea en **9 estaciones representativas de la RNMCA (CONAGUA)** distribuidas en **7 regiones hidrológicas del Estado de Puebla**, contrastando parámetros fisicoquímicos normativos (`DBO5`, `DQO`, `SST`, `Coliformes Fecales`, `pH`, `Oxígeno Disuelto` e `ICA`) frente a criterios de la **NOM-001-SEMARNAT-2021** y reportes ciudadanos georreferenciados.

---

## 2. Pipeline ETL y Calidad de Datos (`app/etl/pipeline.py`)

El módulo ETL ejecuta cuatro fases formales conectadas al Data Warehouse en AWS S3 (`boto3`) y PostgreSQL (`SQLAlchemy`):

1. **Extract:** Carga de la serie histórica mensual calibrada (`2022-01` a `2026-11`, **531 registros** en 9 estaciones).
2. **Transform & Clean:**
   - Conversión estricta de tipos y parseo de fechas (`YYYY-MM-DD`).
   - Deduplicación por llave compuesta `(estacion_id, fecha)`.
   - **Imputación formal de nulos:** Conteo por columna e imputación por mediana agrupada por estación (y respaldo por mediana global).
   - **Tratamiento de outliers:** Detección mediante cercas de Tukey ($Q_1 - 1.5 \cdot IQR$, $Q_3 + 1.5 \cdot IQR$) combinadas con cotas físicas del dominio hídrico (e.g. `pH` $\in [4.0, 10.5]$, `ICA` $\in [0, 100]$, concentraciones no negativas) aplicando *winsorización* para preservar la continuidad temporal de cada estación.
   - En la corrida de referencia: **531 registros procesados**, **0 nulos** en fuente base y **10 valores atípicos suavizados** por cercas IQR.
3. **Partición Formal Train / Test:**
   - División cronológica por estación (`split_strategy="temporal"`, `test_size=0.2`), resultando en **423 registros de entrenamiento** y **108 registros de prueba** sin fuga de información futura.
4. **Load:** Publicación en S3 (`raw/conagua_puebla/dataset_raw.csv`, `processed/conagua_puebla/dataset_clean.csv`, `train.csv`, `test.csv`, `etl_quality_report.json`) y sincronización transaccional en PostgreSQL (`mediciones_hidrologicas`, `etl_ejecuciones`).

---

## 3. Evaluación y Optimización de Modelos ML (`app/ml/model_trainer.py`)

### 3.1 Modelo 1: Regresión Multi-salida (`RandomForestRegressor`)
- **Variables de entrada:** `estacion_cod`, `region_id`, `mes`, `anio`, `es_temporada_lluvia`.
- **Variables objetivo:** `dbo5`, `dqo`, `ica`.
- **Optimización:** `GridSearchCV` con `KFold(n_splits=5, shuffle=True, random_state=42)` optimizando `neg_root_mean_squared_error`.
- **Mejores hiperparámetros:** `{"max_depth": 6, "min_samples_leaf": 2, "min_samples_split": 5, "n_estimators": 150}`.
- **Resultados obtenidos:**
  - **Validación Cruzada (5-fold):** `R² = 0.9849 ± 0.0010`, `RMSE = 6.8040`.
  - **Conjunto de Prueba (`n = 108`):** `R² global = 0.9845`, `RMSE global = 6.8549`, `MAE global = 4.4251`.
  - **Desglose por variable en Test:**
    - `dbo5`: `R² = 0.9799`, `RMSE = 6.4081`, `MAE = 4.0492`
    - `dqo`: `R² = 0.9867`, `RMSE = 11.7589`, `MAE = 7.3678`
    - `ica`: `R² = 0.9869`, `RMSE = 2.3977`, `MAE = 1.8582`

### 3.2 Modelo 2: Clasificador de Semáforo de Riesgo (`XGBClassifier`)
- **Variables de entrada:** `dbo5`, `dqo`, `sst`, `ph`, `oxigeno_disuelto`, `ica`, `region_id`.
- **Clases:** `Bajo`, `Medio`, `Alto`, `Critico`.
- **Optimización:** `GridSearchCV` con `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` optimizando `f1_weighted`.
- **Mejores hiperparámetros:** `{"learning_rate": 0.05, "max_depth": 3, "n_estimators": 80, "subsample": 0.85}`.
- **Resultados obtenidos:**
  - **Validación Cruzada (5-fold):** `F1-Weighted = 0.9787 ± 0.0138`, `Accuracy = 0.9787`.
  - **Conjunto de Prueba (`n = 108`):**
    - `Accuracy = 0.9907`
    - `F1-Weighted = 0.9907` | `F1-Macro = 0.9904`
    - `Precision-Weighted = 0.9909` | `Recall-Weighted = 0.9907`
    - `ROC-AUC (OvR Weighted y Macro) = 1.0000`
  - **Matriz de Confusión en Test (`[Bajo, Medio, Alto, Critico]`):**
    - `Bajo`: 18/18 aciertos
    - `Medio`: 27/27 aciertos
    - `Alto`: 44/44 aciertos
    - `Critico`: 18/19 aciertos (1 muestra clasificada como `Alto`)

---

## 4. Hallazgos de Storytelling Analítico

1. **Brecha crítica territorial:** Las estaciones de **Angelópolis** (`PUE-ATOYAC-01` y `PUE-VALSEQ-02`) presentan los niveles más críticos (`ICA < 30`, `DBO5 > 110 mg/L`), en contraste con la **Sierra Norte** (`PUE-NECAX-05`, `ICA ~86`).
2. **Efecto estacional dual:** En **estiaje (Nov–May)** la reducción de caudal concentra la carga orgánica (`DBO5`, `DQO`), elevando el riesgo; durante **lluvias (Jun–Oct)** la dilución mejora levemente el `ICA`, pero incrementa el arrastre de sólidos suspendidos (`SST`).
3. **Valor operativo:** La integración de alertas tempranas ML con reportes ciudadanos georreferenciados permite priorizar inspecciones en cuencas vulnerables durante los meses de transición estacional.
