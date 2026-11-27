"""
Tablero Analítico Interactivo en Streamlit — GeoReporte Seguro (Puebla).
Combina Data Storytelling, filtros dinámicos, mapas geoespaciales,
evaluación formal de modelos ML (R², RMSE, F1, ROC-AUC), monitoreo ETL/S3
y reportes ciudadanos georreferenciados.
"""

import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from app.core.config import settings
from app.db.database import SessionLocal, init_db
from app.db.models import ETLEjecucionORM, MedicionHidrologicaORM, ReporteORM
from app.etl.pipeline import HidrologiaETLPipeline
from app.etl.s3_warehouse import S3DataWarehouse
from app.ml.conagua_dataset import ESTACIONES_CONFIG
from app.ml.model_trainer import ml_pipeline

st.set_page_config(
    page_title="GeoReporte Seguro | Observatorio Hídrico de Puebla",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_COLORS = {
    "Bajo": "#10B981",
    "Medio": "#F59E0B",
    "Alto": "#F97316",
    "Critico": "#EF4444",
}


@st.cache_data(ttl=120)
def cargar_datos_tablero(api_url: str):
    """Carga regiones, estaciones, mediciones, métricas ML y reportes desde API o SQLAlchemy local."""
    api_online = False
    try:
        resp_health = requests.get(f"{api_url}/health", timeout=2)
        api_online = resp_health.status_code == 200
    except Exception:
        api_online = False

    init_db()
    db = SessionLocal()
    try:
        if db.query(MedicionHidrologicaORM).count() == 0:
            HidrologiaETLPipeline().run(save_to_storage=True, db=db)

        regiones = pd.read_sql("SELECT * FROM regiones_hidrologicas ORDER BY id", db.bind)
        estaciones = pd.read_sql("SELECT * FROM estaciones_monitoreo ORDER BY id", db.bind)
        mediciones = pd.read_sql(
            """
            SELECT m.*, e.nombre AS nombre_estacion, e.region_id, e.municipio,
                   e.latitud, e.longitud, e.cuerpo_agua
            FROM mediciones_hidrologicas m
            JOIN estaciones_monitoreo e ON e.id = m.estacion_id
            ORDER BY m.fecha ASC
            """,
            db.bind,
        )
        reportes = pd.read_sql("SELECT * FROM reportes ORDER BY creado_en DESC", db.bind)
        etl_logs = pd.read_sql("SELECT * FROM etl_ejecuciones ORDER BY id DESC LIMIT 10", db.bind)
    finally:
        db.close()

    if not ml_pipeline.cargar_modelos():
        ml_pipeline.entrenar(subir_s3=True)
    metricas = ml_pipeline.obtener_metricas()

    return {
        "api_online": api_online,
        "regiones": regiones,
        "estaciones": estaciones,
        "mediciones": mediciones,
        "reportes": reportes,
        "etl_logs": etl_logs,
        "metricas": metricas,
    }


def main():
    api_url = settings.API_BASE_URL
    data = cargar_datos_tablero(api_url)

    regiones_df = data["regiones"]
    estaciones_df = data["estaciones"]
    mediciones_df = data["mediciones"]
    reportes_df = data["reportes"]
    etl_logs_df = data["etl_logs"]
    metricas = data["metricas"]

    # ------------------------------------------------------------------
    # SIDEBAR: FILTROS DINÁMICOS Y OPERACIÓN
    # ------------------------------------------------------------------
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/water.png", width=64)
        st.title("GeoReporte Seguro")
        st.caption("Observatorio Hídrico y Analítica Predictiva — Estado de Puebla")

        if data["api_online"]:
            st.success(f"Backend FastAPI activo ({api_url})")
        else:
            st.info("Modo local directo (SQLAlchemy + ML local)")

        st.divider()
        st.subheader("🎛️ Filtros Dinámicos")

        regiones_map = dict(zip(regiones_df["id"], regiones_df["nombre"]))
        regiones_opts = list(regiones_map.keys())
        regiones_sel = st.multiselect(
            "Regiones Hidrológicas",
            options=regiones_opts,
            default=regiones_opts,
            format_func=lambda x: f"{x}. {regiones_map.get(x, x)}",
        )

        est_filtradas_cat = estaciones_df[estaciones_df["region_id"].isin(regiones_sel)]
        est_opts = est_filtradas_cat["id"].tolist()
        estaciones_sel = st.multiselect(
            "Estaciones CONAGUA (RNMCA)",
            options=est_opts,
            default=est_opts,
            format_func=lambda x: f"{x} — {estaciones_df.loc[estaciones_df['id'] == x, 'nombre'].values[0]}",
        )

        anio_min = int(mediciones_df["anio"].min())
        anio_max = int(mediciones_df["anio"].max())
        rango_anios = st.slider(
            "Periodo Histórico (Años)",
            min_value=anio_min,
            max_value=anio_max,
            value=(anio_min, anio_max),
        )

        temporada_sel = st.radio(
            "Temporada Estacional",
            options=["Todas", "Lluvias (Jun-Oct)", "Estiaje (Nov-May)"],
            index=0,
        )

        riesgos_sel = st.multiselect(
            "Nivel de Riesgo",
            options=["Bajo", "Medio", "Alto", "Critico"],
            default=["Bajo", "Medio", "Alto", "Critico"],
        )

        meses_proyeccion = st.slider("Horizonte de Proyección ML (meses)", 1, 12, 4)

        st.divider()
        st.subheader("⚙️ Acciones de Pipeline")
        if st.button("Ejecutar ETL + Sync S3/DB", width="stretch"):
            with st.spinner("Ejecutando limpieza ETL y sincronizando almacenamiento..."):
                db = SessionLocal()
                try:
                    HidrologiaETLPipeline().run(save_to_storage=True, db=db)
                finally:
                    db.close()
                st.cache_data.clear()
                st.success("ETL ejecutado y sincronizado.")
                st.rerun()

        if st.button("Reentrenar Modelos ML", width="stretch"):
            with st.spinner("Ejecutando GridSearchCV + Validación Cruzada..."):
                db = SessionLocal()
                try:
                    ml_pipeline.entrenar(db=db)
                    ml_pipeline.generar_y_sincronizar_todas_las_estaciones(db=db)
                finally:
                    db.close()
                st.cache_data.clear()
                st.success("Modelos reentrenados y métricas actualizadas.")
                st.rerun()

    # Aplicar filtros dinámicos
    df_filt = mediciones_df[
        (mediciones_df["region_id"].isin(regiones_sel))
        & (mediciones_df["estacion_id"].isin(estaciones_sel))
        & (mediciones_df["anio"].between(rango_anios[0], rango_anios[1]))
        & (mediciones_df["nivel_riesgo"].isin(riesgos_sel))
    ].copy()

    if temporada_sel == "Lluvias (Jun-Oct)":
        df_filt = df_filt[df_filt["es_temporada_lluvia"] == 1]
    elif temporada_sel == "Estiaje (Nov-May)":
        df_filt = df_filt[df_filt["es_temporada_lluvia"] == 0]

    df_filt["temporada_label"] = df_filt["es_temporada_lluvia"].map(
        {1: "Lluvias (Jun-Oct)", 0: "Estiaje (Nov-May)"}
    )

    # ------------------------------------------------------------------
    # HEADER & STORYTELLING KPIS
    # ------------------------------------------------------------------
    st.title("💧 Observatorio de Calidad del Agua y Riesgo Hídrico — Puebla")
    st.markdown(
        """
        > **Historia de los datos:** El sistema monitorea **7 regiones hidrológicas** de Puebla integrando
        > mediciones fisicoquímicas calibradas de la red **CONAGUA (RNMCA)**, un Data Warehouse en **AWS S3**,
        > modelos predictivos (**RandomForest + XGBoost**) y reportes ciudadanos georreferenciados.
        """
    )

    if df_filt.empty:
        st.warning("No hay mediciones que coincidan con los filtros seleccionados. Ajusta los filtros en la barra lateral.")
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    ica_prom = df_filt["ica"].mean()
    dbo_prom = df_filt["dbo5"].mean()
    pct_critico = (df_filt["nivel_riesgo"].isin(["Alto", "Critico"]).mean()) * 100.0
    k1.metric("Mediciones Analizadas", f"{len(df_filt):,}")
    k2.metric("ICA Promedio (0-100)", f"{ica_prom:.1f}", delta=f"{ica_prom - 50:.1f} vs umbral 50")
    k3.metric("DBO5 Promedio (mg/L)", f"{dbo_prom:.1f}", delta="NOM-001 límite ref: 30", delta_color="inverse")
    k4.metric("Muestras en Riesgo Alto/Crítico", f"{pct_critico:.1f}%")
    k5.metric("Reportes Ciudadanos", f"{len(reportes_df)}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📖 Acto 1: Panorama y Mapa Geoespacial",
        "📈 Acto 2: Estacionalidad y Fisicoquímica",
        "🤖 Acto 3: Predicción y Evaluación ML",
        "🗄️ Acto 4: Data Warehouse S3 y Reportes",
    ])

    # ==================================================================
    # ACTO 1: STORYTELLING GEOESPACIAL
    # ==================================================================
    with tab1:
        st.subheader("1. Contraste territorial: Cuenca Alto Atoyac vs Sierra Norte")
        st.markdown(
            "Mientras la **Sierra Norte (Presa Necaxa)** y **Teziutlán (Río Apulco)** mantienen índices ICA "
            "superiores a 75 (riesgo **Bajo**), el corredor urbano-industrial **Angelópolis (Río Atoyac y Presa Valsequillo)** "
            "concentra las mayores cargas orgánicas (`DBO5 > 100 mg/L`, riesgo **Crítico**)."
        )

        col_map, col_bar = st.columns([1.3, 1])

        with col_map:
            est_summary = (
                df_filt.groupby(["estacion_id", "nombre_estacion", "municipio", "latitud", "longitud"], as_index=False)
                .agg(
                    ica_promedio=("ica", "mean"),
                    dbo5_promedio=("dbo5", "mean"),
                    dqo_promedio=("dqo", "mean"),
                    riesgo_predominante=("nivel_riesgo", lambda s: s.mode().iloc[0]),
                )
            )
            fig_map = px.scatter_map(
                est_summary,
                lat="latitud",
                lon="longitud",
                color="riesgo_predominante",
                size="dbo5_promedio",
                hover_name="nombre_estacion",
                hover_data={
                    "municipio": True,
                    "ica_promedio": ":.1f",
                    "dbo5_promedio": ":.1f",
                    "dqo_promedio": ":.1f",
                    "latitud": False,
                    "longitud": False,
                },
                color_discrete_map=RISK_COLORS,
                zoom=7.3,
                center={"lat": 19.05, "lon": -97.95},
                map_style="open-street-map",
                title="Mapa de Estaciones CONAGUA y Carga Orgánica (tamaño = DBO5)",
                height=470,
            )
            if not reportes_df.empty:
                fig_map.add_trace(
                    go.Scattermap(
                        lat=reportes_df["latitud"],
                        lon=reportes_df["longitud"],
                        mode="markers",
                        marker=go.scattermap.Marker(size=10, color="#2563EB"),
                        text=reportes_df["titulo"],
                        name="Reportes Ciudadanos",
                    )
                )
            st.plotly_chart(fig_map, width="stretch")

        with col_bar:
            est_rank = est_summary.sort_values("ica_promedio", ascending=True)
            fig_rank = px.bar(
                est_rank,
                x="ica_promedio",
                y="nombre_estacion",
                color="riesgo_predominante",
                color_discrete_map=RISK_COLORS,
                orientation="h",
                title="Ranking de Índice de Calidad del Agua (ICA) por Estación",
                labels={"ica_promedio": "ICA Promedio", "nombre_estacion": "Estación"},
                height=470,
            )
            fig_rank.add_vline(x=50, line_dash="dash", line_color="#6B7280", annotation_text="Umbral Medio (50)")
            fig_rank.add_vline(x=70, line_dash="dot", line_color="#10B981", annotation_text="Bueno (70)")
            st.plotly_chart(fig_rank, width="stretch")

    # ==================================================================
    # ACTO 2: ESTACIONALIDAD Y FISICOQUÍMICA
    # ==================================================================
    with tab2:
        st.subheader("2. Dinámica Estacional: Estiaje (concentración) vs Lluvias (dilución y arrastre)")
        st.markdown(
            "Durante el **estiaje (Nov–May)**, el menor caudal incrementa la concentración de `DBO5` y `DQO`, "
            "reduciendo el `ICA`. En **lluvias (Jun–Oct)** mejora parcialmente el oxígeno disuelto y el `ICA` por dilución, "
            "pero aumentan los **Sólidos Suspendidos Totales (SST)** por escurrimiento y deslaves."
        )

        c1, c2 = st.columns(2)
        with c1:
            param_ts = st.selectbox(
                "Parámetro en Serie Temporal",
                options=["ica", "dbo5", "dqo", "sst", "oxigeno_disuelto", "ph", "coliformes_fecales"],
                index=0,
            )
            fig_ts = px.line(
                df_filt,
                x="fecha",
                y=param_ts,
                color="nombre_estacion",
                title=f"Evolución Histórica de {param_ts.upper()}",
                labels={"fecha": "Fecha", param_ts: param_ts.upper()},
                height=420,
            )
            st.plotly_chart(fig_ts, width="stretch")

        with c2:
            fig_season = px.box(
                df_filt,
                x="temporada_label",
                y="dbo5",
                color="temporada_label",
                points="outliers",
                title="Distribución de DBO5: Estiaje vs Temporada de Lluvias",
                labels={"temporada_label": "Temporada", "dbo5": "DBO5 (mg/L)"},
                height=420,
            )
            st.plotly_chart(fig_season, width="stretch")

        num_cols = ["dbo5", "dqo", "sst", "coliformes_fecales", "ph", "oxigeno_disuelto", "ica"]
        corr = df_filt[num_cols].corr().round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matriz de Correlación de Parámetros Fisicoquímicos",
            height=430,
        )
        st.plotly_chart(fig_corr, width="stretch")

    # ==================================================================
    # ACTO 3: MACHINE LEARNING Y EVALUACIÓN FORMAL
    # ==================================================================
    with tab3:
        st.subheader("3. Inteligencia Predictiva y Evaluación Formal de Modelos")

        col_pred_ctrl, col_pred_chart = st.columns([1, 2])
        with col_pred_ctrl:
            est_ml = st.selectbox(
                "Estación a Proyectar",
                options=estaciones_sel,
                format_func=lambda x: f"{x} — {estaciones_df.loc[estaciones_df['id'] == x, 'nombre'].values[0]}",
            )
            preds = ml_pipeline.predecir_futuro_estacion(est_ml, meses_adelante=meses_proyeccion)
            df_preds = pd.DataFrame(preds)
            st.markdown("**Proyección Futura (RandomForest + XGBoost):**")
            st.dataframe(
                df_preds[["fecha_proyeccion", "dbo5_predicho", "dqo_predicho", "ica_predicho", "nivel_riesgo_predicho", "probabilidad_confianza"]],
                width="stretch",
                hide_index=True,
            )

        with col_pred_chart:
            hist_est = mediciones_df[mediciones_df["estacion_id"] == est_ml].tail(24)
            fig_proj = go.Figure()
            fig_proj.add_trace(go.Scatter(
                x=hist_est["fecha"], y=hist_est["ica"],
                mode="lines+markers", name="ICA Histórico", line=dict(color="#2563EB")
            ))
            fig_proj.add_trace(go.Scatter(
                x=df_preds["fecha_proyeccion"], y=df_preds["ica_predicho"],
                mode="lines+markers", name="ICA Proyectado (ML)",
                line=dict(color="#F97316", dash="dash", width=3)
            ))
            fig_proj.update_layout(
                title=f"Serie Histórica vs Proyección ML de ICA — {est_ml}",
                xaxis_title="Fecha",
                yaxis_title="ICA (0-100)",
                height=400,
            )
            st.plotly_chart(fig_proj, width="stretch")

        st.divider()
        st.subheader("📏 Métricas Formales de Evaluación (Train/Test + Validación Cruzada + GridSearchCV)")

        if metricas:
            reg_m = metricas.get("modelo_regresion", {})
            clf_m = metricas.get("modelo_clasificacion", {})
            ds_m = metricas.get("dataset", {})

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Train / Test", f"{ds_m.get('registros_train', 0)} / {ds_m.get('registros_test', 0)}")
            m2.metric("Regresión R² (Test)", f"{reg_m.get('test_r2', 0):.4f}")
            m3.metric("Regresión RMSE (Test)", f"{reg_m.get('test_rmse', 0):.3f}")
            m4.metric("Clasificador Accuracy", f"{clf_m.get('test_accuracy', 0):.4f}")
            m5.metric("Clasificador F1-Weighted", f"{clf_m.get('test_f1_weighted', 0):.4f}")
            roc_val = clf_m.get("test_roc_auc_ovr_weighted")
            m6.metric("Clasificador ROC-AUC", f"{roc_val:.4f}" if roc_val is not None else "N/A")

            c_reg, c_clf = st.columns(2)
            with c_reg:
                st.markdown("**Modelo 1 — RandomForestRegressor (DBO5, DQO, ICA)**")
                st.json({
                    "cv_folds": reg_m.get("cv_folds"),
                    "cv_r2_mean_std": f"{reg_m.get('cv_r2_mean')} ± {reg_m.get('cv_r2_std')}",
                    "cv_rmse_mean": reg_m.get("cv_rmse_mean"),
                    "best_params": reg_m.get("best_params"),
                    "por_variable_test": reg_m.get("por_variable"),
                })

            with c_clf:
                st.markdown("**Modelo 2 — XGBClassifier (Semáforo de Riesgo)**")
                cm = clf_m.get("confusion_matrix", [])
                clases = clf_m.get("clases", ["Bajo", "Medio", "Alto", "Critico"])
                if cm:
                    fig_cm = px.imshow(
                        cm,
                        x=clases,
                        y=clases,
                        text_auto=True,
                        color_continuous_scale="Blues",
                        labels={"x": "Predicho", "y": "Real", "color": "Muestras"},
                        title="Matriz de Confusión en Conjunto Test",
                        height=330,
                    )
                    st.plotly_chart(fig_cm, width="stretch")
                st.caption(f"Mejores hiperparámetros XGBoost: `{clf_m.get('best_params')}` | CV F1: `{clf_m.get('cv_f1_weighted_mean')} ± {clf_m.get('cv_f1_weighted_std')}`")

    # ==================================================================
    # ACTO 4: DATA WAREHOUSE S3 Y REPORTES CIUDADANOS
    # ==================================================================
    with tab4:
        st.subheader("4. Data Warehouse AWS S3 (boto3), Auditoría ETL y Reportes Ciudadanos")
        wh = S3DataWarehouse()
        wh_health = wh.health_check()

        col_s3, col_etl = st.columns(2)
        with col_s3:
            st.markdown("**Estado del Data Warehouse S3**")
            st.json(wh_health)
            zones_summary = {z: wh.list_zone_objects(z) for z in ("raw", "processed", "artifacts")}
            st.markdown("**Objetos por Zona (`raw/`, `processed/`, `artifacts/`):**")
            st.json(zones_summary)

        with col_etl:
            st.markdown("**Historial de Ejecuciones ETL (PostgreSQL)**")
            if not etl_logs_df.empty:
                st.dataframe(
                    etl_logs_df[["id", "fecha_ejecucion", "registros_crudos", "registros_procesados", "nulos_imputados", "outliers_tratados", "estado"]],
                    width="stretch",
                    hide_index=True,
                )
                latest_detail = etl_logs_df.iloc[0].get("detalle_json")
                if latest_detail:
                    with st.expander("Ver reporte detallado de calidad ETL (última ejecución)"):
                        st.json(json.loads(latest_detail))
            else:
                st.info("Aún no hay ejecuciones ETL registradas.")

        st.divider()
        st.markdown("**Reportes Ciudadanos Registrados (SQLAlchemy + PostgreSQL)**")
        if not reportes_df.empty:
            st.dataframe(reportes_df, width="stretch", hide_index=True)
        else:
            st.info("Aún no hay reportes ciudadanos registrados en la base de datos. Los reportes enviados desde la app móvil aparecerán aquí.")


if __name__ == "__main__":
    main()
