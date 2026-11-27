"""Pruebas del Data Warehouse AWS S3 (boto3) y Pipeline ETL formal."""

import io
import json
from unittest.mock import MagicMock

import pandas as pd
from botocore.stub import Stubber
import boto3

from app.etl.pipeline import HidrologiaETLPipeline
from app.etl.s3_warehouse import S3DataWarehouse


def test_s3_warehouse_boto3_put_and_get(tmp_path):
    s3_client = boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
    )
    stubber = Stubber(s3_client)
    stubber.add_response(
        "put_object",
        {"ETag": '"abc123"'},
        {
            "Bucket": "georeporte-test-bucket",
            "Key": "dw/processed/sample.csv",
            "Body": b"estacion_id,ica\nPUE-ATOYAC-01,22.5\n",
            "ContentType": "text/csv",
        },
    )
    stubber.add_response(
        "get_object",
        {"Body": io.BytesIO(b"estacion_id,ica\nPUE-ATOYAC-01,22.5\n")},
        {
            "Bucket": "georeporte-test-bucket",
            "Key": "dw/processed/sample.csv",
        },
    )
    stubber.activate()

    wh = S3DataWarehouse(
        bucket_name="georeporte-test-bucket",
        prefix="dw",
        local_dir=str(tmp_path / "lake"),
        s3_enabled=True,
        s3_client=s3_client,
    )
    df_in = pd.DataFrame([{"estacion_id": "PUE-ATOYAC-01", "ica": 22.5}])
    upload_res = wh.upload_dataframe(df_in, zone="processed", relative_path="sample.csv")
    assert upload_res["uploaded_to_s3"] is True
    assert upload_res["s3_uri"] == "s3://georeporte-test-bucket/dw/processed/sample.csv"

    df_out = wh.download_dataframe(zone="processed", relative_path="sample.csv")
    assert len(df_out) == 1
    assert float(df_out.iloc[0]["ica"]) == 22.5
    stubber.deactivate()


def test_etl_handles_nulls_duplicates_outliers_and_splits(tmp_path):
    etl = HidrologiaETLPipeline(
        warehouse=S3DataWarehouse(
            local_dir=str(tmp_path / "lake"),
            s3_enabled=False,
        )
    )
    raw = etl.extract(anios_inicio=2023, anios_fin=2024)
    # Inyectar duplicado, nulos y outliers extremos
    dirty = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    dirty.loc[1, "dbo5"] = None
    dirty.loc[2, "ph"] = None
    dirty.loc[3, "dbo5"] = 99999.0
    dirty.loc[4, "ica"] = -50.0

    result = etl.run(df_raw=dirty, test_size=0.2, split_strategy="temporal", save_to_storage=True)
    qr = result["quality_report"]

    assert qr["duplicados_eliminados"] == 1
    assert qr["nulos_imputados_total"] == 2
    assert qr["outliers_tratados_total"] >= 2
    assert result["df_clean"]["dbo5"].isna().sum() == 0
    assert result["df_clean"]["ph"].isna().sum() == 0
    assert result["df_clean"]["dbo5"].max() <= 600.0
    assert result["df_clean"]["ica"].min() >= 0.0
    assert len(result["train_df"]) + len(result["test_df"]) == len(result["df_clean"])
    assert len(result["test_df"]) > 0
    assert (tmp_path / "lake" / "processed" / "conagua_puebla" / "etl_quality_report.json").exists()
