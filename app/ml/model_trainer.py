"""
Pipeline de Entrenamiento, Validación, Optimización y Predicción de Machine Learning
para Contaminación Hídrica en Puebla.

Modelos implementados:
1. Modelo 1 (Regresión Multi-salida / Series Temporales):
   - Proyecta cuantitativamente DBO5, DQO e ICA considerando estacionalidad (lluvias/estiaje).
   - RandomForestRegressor optimizado con GridSearchCV y Validación Cruzada (KFold).
   - Métricas formales en test: RMSE, MAE y R² (global y por variable).
2. Modelo 2 (Clasificador de Semáforo de Riesgo):
   - Clasifica muestras en Bajo, Medio, Alto o Crítico con probabilidad de confianza.
   - XGBClassifier optimizado con GridSearchCV y StratifiedKFold.
   - Métricas formales en test: Accuracy, F1-score (macro/weighted), Precision, Recall,
     ROC-AUC (OvR) y matriz de confusión.
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from app.etl.pipeline import HidrologiaETLPipeline
from app.etl.s3_warehouse import S3DataWarehouse
from app.ml.conagua_dataset import ESTACIONES_CONFIG

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_1_PATH = os.path.join(MODEL_DIR, "modelo_series_temporales.joblib")
MODEL_2_PATH = os.path.join(MODEL_DIR, "modelo_clasificador_riesgo.joblib")
ENCODERS_PATH = os.path.join(MODEL_DIR, "encoders.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics_report.json")

RIESGO_MAP = {
    0: "Bajo",
    1: "Medio",
    2: "Alto",
    3: "Critico",
}
RIESGO_REVERSE_MAP = {v: k for k, v in RIESGO_MAP.items()}

REG_FEATURES = ["estacion_cod", "region_id", "mes", "anio", "es_temporada_lluvia"]
REG_TARGETS = ["dbo5", "dqo", "ica"]
CLF_FEATURES = ["dbo5", "dqo", "sst", "ph", "oxigeno_disuelto", "ica", "region_id"]


class HidrologiaMLPipeline:
    def __init__(self, warehouse: Optional[S3DataWarehouse] = None) -> None:
        self.modelo_regresion = None
        self.modelo_clasificacion = None
        self.encoder_estacion = LabelEncoder()
        self.encoder_riesgo = LabelEncoder()
        self.metrics_report: Dict[str, Any] = {}
        self.warehouse = warehouse or S3DataWarehouse()

    def entrenar(
        self,
        df_historico: Optional[pd.DataFrame] = None,
        test_size: float = 0.2,
        subir_s3: bool = True,
        db: Optional[Session] = None,
    ) -> Dict[str, Any]:
        """
        Ejecuta ETL (limpieza, nulos, outliers, split train/test), validación cruzada,
        ajuste de hiperparámetros y evaluación formal en conjunto de prueba.
        """
        etl = HidrologiaETLPipeline(warehouse=self.warehouse)
        etl_res = etl.run(
            df_raw=df_historico,
            test_size=test_size,
            split_strategy="temporal",
            save_to_storage=subir_s3,
            db=db,
        )
        train_df = etl_res["train_df"].copy()
        test_df = etl_res["test_df"].copy()

        print(
            f"🔄 Entrenamiento formal con ETL: train={len(train_df)}, test={len(test_df)} "
            f"(nulos imputados={etl_res['quality_report']['nulos_imputados_total']}, "
            f"outliers tratados={etl_res['quality_report']['outliers_tratados_total']})"
        )

        # ---------------------------------------------------------
        # 1. MODELO 1: REGRESIÓN / SERIES TEMPORALES (RandomForest)
        # ---------------------------------------------------------
        self.encoder_estacion.fit(train_df["estacion_id"])
        train_df["estacion_cod"] = self.encoder_estacion.transform(train_df["estacion_id"])
        test_df["estacion_cod"] = test_df["estacion_id"].map(
            lambda x: int(self.encoder_estacion.transform([x])[0])
            if x in set(self.encoder_estacion.classes_)
            else 0
        )

        X_reg_train = train_df[REG_FEATURES]
        y_reg_train = train_df[REG_TARGETS]
        X_reg_test = test_df[REG_FEATURES]
        y_reg_test = test_df[REG_TARGETS]

        cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)
        param_grid_reg = {
            "n_estimators": [80, 150],
            "max_depth": [6, 10, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        }
        grid_reg = GridSearchCV(
            estimator=RandomForestRegressor(random_state=42, n_jobs=1),
            param_grid=param_grid_reg,
            scoring="neg_root_mean_squared_error",
            cv=cv_reg,
            n_jobs=1,
        )
        grid_reg.fit(X_reg_train, y_reg_train)
        self.modelo_regresion = grid_reg.best_estimator_

        cv_reg_scores = cross_validate(
            self.modelo_regresion,
            X_reg_train,
            y_reg_train,
            cv=cv_reg,
            scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"},
            n_jobs=-1,
        )

        y_reg_pred = self.modelo_regresion.predict(X_reg_test)
        rmse_reg_global = float(root_mean_squared_error(y_reg_test, y_reg_pred))
        mae_reg_global = float(mean_absolute_error(y_reg_test, y_reg_pred))
        r2_reg_global = float(r2_score(y_reg_test, y_reg_pred))

        por_variable: Dict[str, Dict[str, float]] = {}
        for idx, target_name in enumerate(REG_TARGETS):
            yt = y_reg_test.iloc[:, idx].to_numpy()
            yp = y_reg_pred[:, idx]
            por_variable[target_name] = {
                "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
                "mae": round(float(mean_absolute_error(yt, yp)), 4),
                "r2": round(float(r2_score(yt, yp)), 4),
            }

        reg_metrics = {
            "algoritmo": "RandomForestRegressor",
            "cv_folds": 5,
            "best_params": grid_reg.best_params_,
            "cv_r2_mean": round(float(np.mean(cv_reg_scores["test_r2"])), 4),
            "cv_r2_std": round(float(np.std(cv_reg_scores["test_r2"])), 4),
            "cv_rmse_mean": round(float(-np.mean(cv_reg_scores["test_rmse"])), 4),
            "test_r2": round(r2_reg_global, 4),
            "test_rmse": round(rmse_reg_global, 4),
            "test_mae": round(mae_reg_global, 4),
            "por_variable": por_variable,
        }
        print(
            f"✅ Modelo 1 (Regresión): Test R²={reg_metrics['test_r2']}, "
            f"RMSE={reg_metrics['test_rmse']}, CV R²={reg_metrics['cv_r2_mean']}±{reg_metrics['cv_r2_std']}"
        )

        # ---------------------------------------------------------
        # 2. MODELO 2: CLASIFICADOR DE RIESGO (XGBoost)
        # ---------------------------------------------------------
        ordered_labels = [lbl for lbl in ["Bajo", "Medio", "Alto", "Critico"] if lbl in set(train_df["nivel_riesgo"])]
        self.encoder_riesgo.fit(ordered_labels)

        # Mapeo canónico cuando existen las 4 clases; fallback seguro a LabelEncoder
        if len(ordered_labels) == 4:
            y_clf_train = train_df["nivel_riesgo"].map(RIESGO_REVERSE_MAP).astype(int)
            y_clf_test = test_df["nivel_riesgo"].map(RIESGO_REVERSE_MAP).astype(int)
            class_names = [RIESGO_MAP[i] for i in range(4)]
        else:
            y_clf_train = pd.Series(self.encoder_riesgo.transform(train_df["nivel_riesgo"]))
            y_clf_test = pd.Series(self.encoder_riesgo.transform(test_df["nivel_riesgo"]))
            class_names = list(self.encoder_riesgo.classes_)

        X_clf_train = train_df[CLF_FEATURES]
        X_clf_test = test_df[CLF_FEATURES]

        min_class_count = int(y_clf_train.value_counts().min())
        n_splits_clf = max(2, min(5, min_class_count))
        cv_clf = StratifiedKFold(n_splits=n_splits_clf, shuffle=True, random_state=42)

        param_grid_clf = {
            "n_estimators": [80, 140],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.85, 1.0],
        }
        base_xgb = XGBClassifier(
            objective="multi:softprob" if len(class_names) > 2 else "binary:logistic",
            eval_metric="mlogloss" if len(class_names) > 2 else "logloss",
            random_state=42,
            n_jobs=1,
        )
        grid_clf = GridSearchCV(
            estimator=base_xgb,
            param_grid=param_grid_clf,
            scoring="f1_weighted",
            cv=cv_clf,
            n_jobs=-1,
        )
        grid_clf.fit(X_clf_train, y_clf_train)
        self.modelo_clasificacion = grid_clf.best_estimator_

        cv_clf_scores = cross_validate(
            self.modelo_clasificacion,
            X_clf_train,
            y_clf_train,
            cv=cv_clf,
            scoring={"f1_weighted": "f1_weighted", "accuracy": "accuracy"},
            n_jobs=-1,
        )

        y_clf_pred = self.modelo_clasificacion.predict(X_clf_test)
        y_clf_proba = self.modelo_clasificacion.predict_proba(X_clf_test)

        acc_test = float(accuracy_score(y_clf_test, y_clf_pred))
        f1_w = float(f1_score(y_clf_test, y_clf_pred, average="weighted", zero_division=0))
        f1_m = float(f1_score(y_clf_test, y_clf_pred, average="macro", zero_division=0))
        prec_w = float(precision_score(y_clf_test, y_clf_pred, average="weighted", zero_division=0))
        rec_w = float(recall_score(y_clf_test, y_clf_pred, average="weighted", zero_division=0))

        roc_auc_w = None
        roc_auc_m = None
        try:
            present_labels = sorted(list(set(y_clf_test.unique())))
            if len(present_labels) == y_clf_proba.shape[1] and len(present_labels) >= 2:
                roc_auc_w = round(
                    float(roc_auc_score(y_clf_test, y_clf_proba, multi_class="ovr", average="weighted")),
                    4,
                )
                roc_auc_m = round(
                    float(roc_auc_score(y_clf_test, y_clf_proba, multi_class="ovr", average="macro")),
                    4,
                )
        except Exception:
            pass

        labels_idx = list(range(len(class_names)))
        cm = confusion_matrix(y_clf_test, y_clf_pred, labels=labels_idx).tolist()
        clf_rep = classification_report(
            y_clf_test,
            y_clf_pred,
            labels=labels_idx,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        clf_metrics = {
            "algoritmo": "XGBClassifier",
            "cv_folds": n_splits_clf,
            "best_params": grid_clf.best_params_,
            "cv_f1_weighted_mean": round(float(np.mean(cv_clf_scores["test_f1_weighted"])), 4),
            "cv_f1_weighted_std": round(float(np.std(cv_clf_scores["test_f1_weighted"])), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_clf_scores["test_accuracy"])), 4),
            "test_accuracy": round(acc_test, 4),
            "test_f1_weighted": round(f1_w, 4),
            "test_f1_macro": round(f1_m, 4),
            "test_precision_weighted": round(prec_w, 4),
            "test_recall_weighted": round(rec_w, 4),
            "test_roc_auc_ovr_weighted": roc_auc_w,
            "test_roc_auc_ovr_macro": roc_auc_m,
            "clases": class_names,
            "confusion_matrix": cm,
            "classification_report": clf_rep,
        }
        print(
            f"✅ Modelo 2 (XGBoost): Test Acc={clf_metrics['test_accuracy']}, "
            f"F1={clf_metrics['test_f1_weighted']}, ROC-AUC={clf_metrics['test_roc_auc_ovr_weighted']}"
        )

        self.metrics_report = {
            "fecha_entrenamiento_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "registros_totales": int(len(train_df) + len(test_df)),
                "registros_train": int(len(train_df)),
                "registros_test": int(len(test_df)),
                "split_strategy": "temporal",
                "etl_quality": etl_res["quality_report"],
            },
            "modelo_regresion": reg_metrics,
            "modelo_clasificacion": clf_metrics,
            # Claves resumidas retrocompatibles
            "score_regresion_r2": reg_metrics["test_r2"],
            "score_regresion_rmse": reg_metrics["test_rmse"],
            "score_clasificador_acc": clf_metrics["test_accuracy"],
            "score_clasificador_f1": clf_metrics["test_f1_weighted"],
            "score_clasificador_roc_auc": clf_metrics["test_roc_auc_ovr_weighted"],
        }

        self._guardar_modelos(subir_s3=subir_s3)
        return self.metrics_report

    def _guardar_modelos(self, subir_s3: bool = True) -> None:
        joblib.dump(self.modelo_regresion, MODEL_1_PATH)
        joblib.dump(self.modelo_clasificacion, MODEL_2_PATH)
        joblib.dump(
            {
                "encoder_estacion": self.encoder_estacion,
                "encoder_riesgo": self.encoder_riesgo,
            },
            ENCODERS_PATH,
        )
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.metrics_report, f, indent=2, ensure_ascii=False)

        if subir_s3:
            self.warehouse.upload_file(
                MODEL_1_PATH, zone="artifacts", relative_path="models/modelo_series_temporales.joblib"
            )
            self.warehouse.upload_file(
                MODEL_2_PATH, zone="artifacts", relative_path="models/modelo_clasificador_riesgo.joblib"
            )
            self.warehouse.upload_file(
                ENCODERS_PATH, zone="artifacts", relative_path="models/encoders.joblib"
            )
            self.warehouse.upload_json(
                self.metrics_report, zone="artifacts", relative_path="models/metrics_report.json"
            )
        print(f"💾 Modelos y métricas guardados en: {MODEL_DIR}")

    def cargar_modelos(self) -> bool:
        """Carga los modelos entrenados y métricas desde disco."""
        if os.path.exists(MODEL_1_PATH) and os.path.exists(MODEL_2_PATH) and os.path.exists(ENCODERS_PATH):
            self.modelo_regresion = joblib.load(MODEL_1_PATH)
            self.modelo_clasificacion = joblib.load(MODEL_2_PATH)
            encoders_obj = joblib.load(ENCODERS_PATH)
            if isinstance(encoders_obj, dict):
                self.encoder_estacion = encoders_obj.get("encoder_estacion", LabelEncoder())
                self.encoder_riesgo = encoders_obj.get("encoder_riesgo", LabelEncoder())
            else:
                self.encoder_estacion = encoders_obj
            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH, "r", encoding="utf-8") as f:
                    self.metrics_report = json.load(f)
            return True
        return False

    def obtener_metricas(self) -> Dict[str, Any]:
        if not self.metrics_report and os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                self.metrics_report = json.load(f)
        return self.metrics_report

    def predecir_futuro_estacion(self, estacion_id: str, meses_adelante: int = 2) -> List[Dict[str, Any]]:
        """
        Genera proyecciones a futuro para una estación específica combinando
        ambos modelos de Machine Learning.
        """
        if self.modelo_regresion is None or self.modelo_clasificacion is None:
            if not self.cargar_modelos():
                self.entrenar()

        estacion_meta = next((e for e in ESTACIONES_CONFIG if e["id"] == estacion_id), None)
        if not estacion_meta:
            raise ValueError(f"Estación '{estacion_id}' no encontrada en el catálogo de Puebla.")

        ahora = datetime.now()
        predicciones: List[Dict[str, Any]] = []

        try:
            estacion_cod = int(self.encoder_estacion.transform([estacion_id])[0])
        except Exception:
            estacion_cod = 0

        for m in range(1, meses_adelante + 1):
            mes_futuro = (ahora.month - 1 + m) % 12 + 1
            anio_futuro = ahora.year + ((ahora.month - 1 + m) // 12)
            es_lluvia = 1 if 6 <= mes_futuro <= 10 else 0

            entrada_reg = pd.DataFrame([{
                "estacion_cod": estacion_cod,
                "region_id": estacion_meta["region_id"],
                "mes": mes_futuro,
                "anio": anio_futuro,
                "es_temporada_lluvia": es_lluvia,
            }])

            pred_cuantitativa = self.modelo_regresion.predict(entrada_reg)[0]
            dbo5_pred = max(2.0, float(pred_cuantitativa[0]))
            dqo_pred = max(5.0, float(pred_cuantitativa[1]))
            ica_pred = min(98.0, max(5.0, float(pred_cuantitativa[2])))

            sst_estimado = dbo5_pred * 1.15
            ph_estimado = float(estacion_meta.get("base_ph", 7.5))
            oxigeno_estimado = max(0.5, (ica_pred / 100.0) * 8.5)

            entrada_clf = pd.DataFrame([{
                "dbo5": dbo5_pred,
                "dqo": dqo_pred,
                "sst": sst_estimado,
                "ph": ph_estimado,
                "oxigeno_disuelto": oxigeno_estimado,
                "ica": ica_pred,
                "region_id": estacion_meta["region_id"],
            }])

            probabilidades = self.modelo_clasificacion.predict_proba(entrada_clf)[0]
            clase_predicha_idx = int(np.argmax(probabilidades))
            nivel_riesgo_predicho = RIESGO_MAP.get(clase_predicha_idx, "Medio")
            confianza = float(probabilidades[clase_predicha_idx])

            fecha_proyeccion = f"{anio_futuro}-{mes_futuro:02d}-01"

            predicciones.append({
                "estacion_id": estacion_id,
                "fecha_proyeccion": fecha_proyeccion,
                "dbo5_predicho": round(dbo5_pred, 1),
                "dqo_predicho": round(dqo_pred, 1),
                "ica_predicho": round(ica_pred, 0),
                "nivel_riesgo_predicho": nivel_riesgo_predicho,
                "probabilidad_confianza": round(confianza, 2),
                "modelo_utilizado": "RandomForest (Series) + XGBoost (Riesgo)",
            })

        return predicciones

    def generar_y_sincronizar_todas_las_estaciones(
        self,
        supabase_client: Any = None,
        db: Optional[Session] = None,
        meses_adelante: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Ejecuta la inferencia de ambos modelos para todas las estaciones de Puebla
        y persiste los resultados en PostgreSQL (SQLAlchemy ORM) y opcionalmente Supabase.
        """
        if self.modelo_regresion is None or self.modelo_clasificacion is None:
            if not self.cargar_modelos():
                self.entrenar(db=db)

        todas_predicciones: List[Dict[str, Any]] = []
        for estacion in ESTACIONES_CONFIG:
            pred_estacion = self.predecir_futuro_estacion(estacion["id"], meses_adelante=meses_adelante)
            todas_predicciones.extend(pred_estacion)

        if db is not None:
            from app.db.database import seed_catalogs
            from app.db.models import PrediccionMLORM

            seed_catalogs(db)
            existing = {
                (p.estacion_id, p.fecha_proyeccion): p
                for p in db.query(PrediccionMLORM).all()
            }
            for pred in todas_predicciones:
                key = (pred["estacion_id"], pred["fecha_proyeccion"])
                obj = existing.get(key)
                if obj is None:
                    obj = PrediccionMLORM(
                        estacion_id=pred["estacion_id"],
                        fecha_proyeccion=pred["fecha_proyeccion"],
                    )
                    db.add(obj)
                obj.dbo5_predicho = float(pred["dbo5_predicho"])
                obj.dqo_predicho = float(pred["dqo_predicho"])
                obj.ica_predicho = float(pred["ica_predicho"])
                obj.nivel_riesgo_predicho = str(pred["nivel_riesgo_predicho"])
                obj.probabilidad_confianza = float(pred["probabilidad_confianza"])
                obj.modelo_utilizado = str(pred["modelo_utilizado"])
            db.commit()

        if supabase_client is not None:
            try:
                for pred in todas_predicciones:
                    supabase_client.table("predicciones_ml").upsert(
                        pred,
                        on_conflict="estacion_id,fecha_proyeccion",
                    ).execute()
                print(f"🚀 {len(todas_predicciones)} predicciones guardadas en Supabase.")
            except Exception as e:
                print(f"⚠️ No se pudo guardar en Supabase: {e}")

        return todas_predicciones


ml_pipeline = HidrologiaMLPipeline()

if __name__ == "__main__":
    reporte = ml_pipeline.entrenar()
    print("\n📊 Resumen de evaluación:")
    print(json.dumps({
        "regresion": reporte["modelo_regresion"],
        "clasificacion": {
            k: v
            for k, v in reporte["modelo_clasificacion"].items()
            if k != "classification_report"
        },
    }, indent=2, ensure_ascii=False))
    test_pred = ml_pipeline.predecir_futuro_estacion("PUE-ATOYAC-01", meses_adelante=2)
    print("\n🔍 Test de predicción futura para PUE-ATOYAC-01:")
    for p in test_pred:
        print(p)
