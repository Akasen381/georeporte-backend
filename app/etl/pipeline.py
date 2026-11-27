"""
Módulo ETL formal para la Red Nacional de Monitoreo de Calidad del Agua (CONAGUA - Puebla).

Etapas:
  1. Extract: Ingesta desde dataset histórico CONAGUA o archivo CSV/S3 raw.
  2. Transform & Data Quality:
     - Normalización de tipos, fechas y eliminación de duplicados (estacion_id, fecha).
     - Manejo formal de valores nulos (imputación por mediana de estación y reglas de dominio).
     - Detección y tratamiento de outliers (cercas IQR por estación + límites físicos NOM-001/ICA).
     - Ingeniería de variables (anio, mes, es_temporada_lluvia, relacion_dqo_dbo5).
  3. Split Train/Test: Partición temporal por estación (sin fuga de datos) o estratificada.
  4. Load: Almacenamiento en Data Warehouse AWS S3 (raw/, processed/) y sincronización PostgreSQL.
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.etl.s3_warehouse import S3DataWarehouse
from app.ml.conagua_dataset import (
    ESTACIONES_CONFIG,
    calcular_nivel_riesgo,
    generar_dataset_historico_puebla,
)

NUMERIC_COLUMNS = [
    "dbo5",
    "dqo",
    "sst",
    "coliformes_fecales",
    "ph",
    "oxigeno_disuelto",
    "ica",
]

PHYSICAL_BOUNDS = {
    "dbo5": (0.5, 600.0),
    "dqo": (1.0, 1500.0),
    "sst": (1.0, 1000.0),
    "coliformes_fecales": (1.0, 1_000_000.0),
    "ph": (4.0, 10.5),
    "oxigeno_disuelto": (0.0, 14.0),
    "ica": (0.0, 100.0),
}


class HidrologiaETLPipeline:
    """Pipeline completo Extract-Transform-Load hacia AWS S3 y PostgreSQL."""

    def __init__(self, warehouse: Optional[S3DataWarehouse] = None) -> None:
        self.warehouse = warehouse or S3DataWarehouse()

    def extract(
        self,
        df_raw: Optional[pd.DataFrame] = None,
        anios_inicio: int = 2022,
        anios_fin: int = 2026,
    ) -> pd.DataFrame:
        """Extrae el dataset crudo histórico de Puebla o recibe un DataFrame de ingesta."""
        if df_raw is not None:
            return df_raw.copy()
        return generar_dataset_historico_puebla(anios_inicio=anios_inicio, anios_fin=anios_fin)

    def transform_and_clean(self, df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Aplica limpieza formal: deduplicación, manejo de nulos, tratamiento de outliers
        (IQR + cotas físicas) e ingeniería de características.
        """
        df = df_raw.copy()
        registros_crudos = len(df)

        # 1. Validación de llaves críticas y fechas
        df = df.dropna(subset=["estacion_id", "fecha"]).copy()
        df["fecha_dt"] = pd.to_datetime(df["fecha"], errors="coerce")
        fechas_invalidas = int(df["fecha_dt"].isna().sum())
        df = df.dropna(subset=["fecha_dt"]).copy()
        df["fecha"] = df["fecha_dt"].dt.strftime("%Y-%m-%d")

        # 2. Deduplicación por (estacion_id, fecha)
        antes_dedup = len(df)
        df = df.sort_values(["estacion_id", "fecha_dt"]).drop_duplicates(
            subset=["estacion_id", "fecha"], keep="last"
        )
        duplicados_eliminados = int(antes_dedup - len(df))

        # Completar metadatos de estación si faltan
        est_map = {e["id"]: e for e in ESTACIONES_CONFIG}
        if "region_id" not in df.columns:
            df["region_id"] = df["estacion_id"].map(lambda x: est_map.get(x, {}).get("region_id", 1))
        else:
            df["region_id"] = df["region_id"].fillna(
                df["estacion_id"].map(lambda x: est_map.get(x, {}).get("region_id", 1))
            ).astype(int)

        if "nombre_estacion" not in df.columns:
            df["nombre_estacion"] = df["estacion_id"].map(lambda x: est_map.get(x, {}).get("nombre", x))
        if "municipio" not in df.columns:
            df["municipio"] = df["estacion_id"].map(lambda x: est_map.get(x, {}).get("municipio", "Puebla"))

        # 3. Conversión numérica y conteo/imputación formal de nulos
        nulos_por_columna: Dict[str, int] = {}
        nulos_imputados_total = 0

        for col in NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            null_count = int(df[col].isna().sum())
            nulos_por_columna[col] = null_count
            if null_count > 0:
                station_medians = df.groupby("estacion_id")[col].transform("median")
                global_median = float(df[col].median()) if not df[col].dropna().empty else 0.0
                df[col] = df[col].fillna(station_medians).fillna(global_median)
                nulos_imputados_total += null_count

        # 4. Detección y tratamiento de outliers (IQR por estación + cotas físicas)
        outliers_por_columna: Dict[str, int] = {}
        outliers_tratados_total = 0

        for col in NUMERIC_COLUMNS:
            low_phys, high_phys = PHYSICAL_BOUNDS[col]
            col_outliers = 0
            cleaned_series = df[col].copy()

            for estacion_id, idx in df.groupby("estacion_id").groups.items():
                vals = df.loc[idx, col]
                if len(vals) >= 4:
                    q1 = float(vals.quantile(0.25))
                    q3 = float(vals.quantile(0.75))
                    iqr = q3 - q1
                    if iqr > 0:
                        lower_iqr = max(low_phys, q1 - 1.5 * iqr)
                        upper_iqr = min(high_phys, q3 + 1.5 * iqr)
                    else:
                        lower_iqr, upper_iqr = low_phys, high_phys
                else:
                    lower_iqr, upper_iqr = low_phys, high_phys

                mask_out = (vals < lower_iqr) | (vals > upper_iqr)
                col_outliers += int(mask_out.sum())
                cleaned_series.loc[idx] = vals.clip(lower=lower_iqr, upper=upper_iqr)

            df[col] = cleaned_series.round(2 if col != "coliformes_fecales" else 1)
            outliers_por_columna[col] = col_outliers
            outliers_tratados_total += col_outliers

        # 5. Ingeniería de variables y consistencia de etiquetas
        df["anio"] = df["fecha_dt"].dt.year.astype(int)
        df["mes"] = df["fecha_dt"].dt.month.astype(int)
        df["es_temporada_lluvia"] = df["mes"].between(6, 10).astype(int)
        df["relacion_dqo_dbo5"] = (df["dqo"] / df["dbo5"].clip(lower=0.5)).round(3)
        df["nivel_riesgo"] = df.apply(
            lambda r: calcular_nivel_riesgo(float(r["ica"]), float(r["dbo5"])),
            axis=1,
        )

        df = df.drop(columns=["fecha_dt"]).sort_values(["estacion_id", "fecha"]).reset_index(drop=True)

        quality_report: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "registros_crudos": registros_crudos,
            "registros_procesados": len(df),
            "fechas_invalidas_descartadas": fechas_invalidas,
            "duplicados_eliminados": duplicados_eliminados,
            "nulos_imputados_total": nulos_imputados_total,
            "nulos_por_columna": nulos_por_columna,
            "outliers_tratados_total": outliers_tratados_total,
            "outliers_por_columna": outliers_por_columna,
            "distribucion_riesgo": {
                str(k): int(v) for k, v in df["nivel_riesgo"].value_counts().to_dict().items()
            },
            "estaciones_cubiertas": int(df["estacion_id"].nunique()),
        }
        return df, quality_report

    def split_train_test(
        self,
        df_clean: pd.DataFrame,
        test_size: float = 0.2,
        strategy: Literal["temporal", "stratified"] = "temporal",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Partición formal train/test:
          - temporal: toma el último `test_size` cronológico por estación (sin fuga temporal).
          - stratified: partición estratificada por `nivel_riesgo` y estación.
        """
        if not 0.05 <= test_size <= 0.5:
            raise ValueError("test_size debe estar entre 0.05 y 0.5")

        if strategy == "stratified":
            from sklearn.model_selection import train_test_split

            strata = df_clean["estacion_id"].astype(str) + "_" + df_clean["nivel_riesgo"].astype(str)
            # Fallback a nivel_riesgo si alguna combinación tiene <2 muestras
            if strata.value_counts().min() < 2:
                strata = df_clean["nivel_riesgo"]
            train_df, test_df = train_test_split(
                df_clean,
                test_size=test_size,
                random_state=42,
                stratify=strata,
            )
            return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

        train_parts = []
        test_parts = []
        for _, group in df_clean.groupby("estacion_id", sort=True):
            group_sorted = group.sort_values("fecha")
            n_total = len(group_sorted)
            n_test = max(1, int(round(n_total * test_size)))
            if n_total <= n_test:
                train_parts.append(group_sorted)
            else:
                train_parts.append(group_sorted.iloc[:-n_test])
                test_parts.append(group_sorted.iloc[-n_test:])

        train_df = pd.concat(train_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True) if test_parts else df_clean.iloc[0:0].copy()
        return train_df, test_df

    def sync_to_postgres(
        self,
        db: Session,
        df_clean: pd.DataFrame,
        quality_report: Dict[str, Any],
        n_train: int,
        n_test: int,
        s3_raw_key: Optional[str] = None,
        s3_processed_key: Optional[str] = None,
    ) -> int:
        """Persiste mediciones limpias y el registro de auditoría ETL en PostgreSQL vía SQLAlchemy."""
        from app.db.database import seed_catalogs
        from app.db.models import ETLEjecucionORM, MedicionHidrologicaORM

        seed_catalogs(db)

        existing = {
            (row.estacion_id, row.fecha): row
            for row in db.query(MedicionHidrologicaORM).all()
        }

        count = 0
        for row in df_clean.to_dict(orient="records"):
            key = (row["estacion_id"], row["fecha"])
            obj = existing.get(key)
            if obj is None:
                obj = MedicionHidrologicaORM(
                    estacion_id=row["estacion_id"],
                    fecha=row["fecha"],
                )
                db.add(obj)

            obj.anio = int(row["anio"])
            obj.mes = int(row["mes"])
            obj.es_temporada_lluvia = int(row["es_temporada_lluvia"])
            obj.dbo5 = float(row["dbo5"])
            obj.dqo = float(row["dqo"])
            obj.sst = float(row["sst"])
            obj.coliformes_fecales = float(row["coliformes_fecales"])
            obj.ph = float(row["ph"])
            obj.oxigeno_disuelto = float(row["oxigeno_disuelto"])
            obj.ica = float(row["ica"])
            obj.nivel_riesgo = str(row["nivel_riesgo"])
            obj.origen_etl = "conagua_s3_etl"
            count += 1

        audit = ETLEjecucionORM(
            registros_crudos=int(quality_report["registros_crudos"]),
            registros_procesados=int(quality_report["registros_procesados"]),
            registros_train=int(n_train),
            registros_test=int(n_test),
            nulos_imputados=int(quality_report["nulos_imputados_total"]),
            outliers_tratados=int(quality_report["outliers_tratados_total"]),
            s3_raw_key=s3_raw_key,
            s3_processed_key=s3_processed_key,
            estado="completado",
            detalle_json=json.dumps(quality_report, ensure_ascii=False),
        )
        db.add(audit)
        db.commit()
        return count

    def run(
        self,
        df_raw: Optional[pd.DataFrame] = None,
        test_size: float = 0.2,
        split_strategy: Literal["temporal", "stratified"] = "temporal",
        save_to_storage: bool = True,
        db: Optional[Session] = None,
    ) -> Dict[str, Any]:
        """Ejecuta el flujo ETL completo: Extract -> Transform -> Split -> Load (S3 + PostgreSQL)."""
        extracted = self.extract(df_raw=df_raw)
        df_clean, quality_report = self.transform_and_clean(extracted)
        train_df, test_df = self.split_train_test(
            df_clean, test_size=test_size, strategy=split_strategy
        )

        quality_report["split_strategy"] = split_strategy
        quality_report["test_size"] = test_size
        quality_report["registros_train"] = len(train_df)
        quality_report["registros_test"] = len(test_df)

        storage_paths: Dict[str, Any] = {}
        if save_to_storage:
            raw_info = self.warehouse.upload_dataframe(
                extracted, zone="raw", relative_path="conagua_puebla/dataset_raw.csv"
            )
            clean_info = self.warehouse.upload_dataframe(
                df_clean, zone="processed", relative_path="conagua_puebla/dataset_clean.csv"
            )
            train_info = self.warehouse.upload_dataframe(
                train_df, zone="processed", relative_path="conagua_puebla/train.csv"
            )
            test_info = self.warehouse.upload_dataframe(
                test_df, zone="processed", relative_path="conagua_puebla/test.csv"
            )
            report_info = self.warehouse.upload_json(
                quality_report, zone="processed", relative_path="conagua_puebla/etl_quality_report.json"
            )
            storage_paths = {
                "raw": raw_info,
                "clean": clean_info,
                "train": train_info,
                "test": test_info,
                "quality_report": report_info,
            }

        db_count = 0
        if db is not None:
            db_count = self.sync_to_postgres(
                db=db,
                df_clean=df_clean,
                quality_report=quality_report,
                n_train=len(train_df),
                n_test=len(test_df),
                s3_raw_key=storage_paths.get("raw", {}).get("s3_key"),
                s3_processed_key=storage_paths.get("clean", {}).get("s3_key"),
            )

        return {
            "df_clean": df_clean,
            "train_df": train_df,
            "test_df": test_df,
            "quality_report": quality_report,
            "storage_paths": storage_paths,
            "db_synced_records": db_count,
        }


if __name__ == "__main__":
    etl = HidrologiaETLPipeline()
    resultado = etl.run()
    print("✅ ETL completado:")
    print(json.dumps(resultado["quality_report"], indent=2, ensure_ascii=False))
