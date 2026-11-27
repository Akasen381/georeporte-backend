"""Pruebas del pipeline ML: split train/test, CV, GridSearchCV y métricas formales."""

from app.etl.s3_warehouse import S3DataWarehouse
from app.ml.model_trainer import HidrologiaMLPipeline


def test_ml_pipeline_training_cv_and_formal_metrics(tmp_path):
    wh = S3DataWarehouse(local_dir=str(tmp_path / "lake"), s3_enabled=False)
    pipeline = HidrologiaMLPipeline(warehouse=wh)
    report = pipeline.entrenar(subir_s3=True)

    reg = report["modelo_regresion"]
    clf = report["modelo_clasificacion"]

    assert report["dataset"]["registros_train"] > report["dataset"]["registros_test"] > 0
    assert reg["cv_folds"] == 5
    assert reg["test_r2"] > 0.90
    assert reg["test_rmse"] > 0
    assert "dbo5" in reg["por_variable"] and "ica" in reg["por_variable"]

    assert clf["test_accuracy"] > 0.90
    assert clf["test_f1_weighted"] > 0.90
    assert clf["test_roc_auc_ovr_weighted"] is not None
    assert clf["test_roc_auc_ovr_weighted"] >= 0.95
    assert len(clf["confusion_matrix"]) == 4

    preds = pipeline.predecir_futuro_estacion("PUE-ATOYAC-01", meses_adelante=3)
    assert len(preds) == 3
    assert preds[0]["estacion_id"] == "PUE-ATOYAC-01"
    assert preds[0]["nivel_riesgo_predicho"] in {"Bajo", "Medio", "Alto", "Critico"}
