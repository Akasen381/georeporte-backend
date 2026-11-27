"""
Conector de Data Warehouse en AWS S3 mediante boto3.
Gestiona las zonas del Data Lake:
  - raw/: Datasets crudos históricos e ingestas originales
  - processed/: Datasets limpios, particiones train/test y reportes de calidad ETL
  - artifacts/: Modelos serializados (.joblib) y reportes de métricas ML (.json)
  - evidencias/: Respaldo opcional de imágenes de reportes ciudadanos

Incluye espejo/respaldo local en data_lake/ cuando S3 no está habilitado o en desarrollo offline.
"""

import io
import json
import os
from typing import Any, Dict, List, Optional

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

from app.core.config import settings


class S3DataWarehouse:
    """Cliente de Data Warehouse sobre AWS S3 (boto3) con respaldo local."""

    ZONES = ("raw", "processed", "artifacts", "evidencias")

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        prefix: Optional[str] = None,
        region_name: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        local_dir: Optional[str] = None,
        s3_enabled: Optional[bool] = None,
        s3_client: Any = None,
    ) -> None:
        self.bucket_name = bucket_name or settings.S3_BUCKET_NAME
        self.prefix = (prefix if prefix is not None else settings.S3_PREFIX).strip("/")
        self.region_name = region_name or settings.AWS_REGION
        self.endpoint_url = endpoint_url if endpoint_url is not None else settings.S3_ENDPOINT_URL
        self.local_dir = local_dir or settings.LOCAL_DATA_LAKE_DIR
        self.s3_enabled = settings.S3_ENABLED if s3_enabled is None else s3_enabled

        os.makedirs(self.local_dir, exist_ok=True)
        for zone in self.ZONES:
            os.makedirs(os.path.join(self.local_dir, zone), exist_ok=True)

        self._client = s3_client
        if self._client is None and self.s3_enabled and self.bucket_name:
            client_kwargs: Dict[str, Any] = {"region_name": self.region_name}
            if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
                client_kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY_ID
                client_kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY
                if settings.AWS_SESSION_TOKEN:
                    client_kwargs["aws_session_token"] = settings.AWS_SESSION_TOKEN
            if self.endpoint_url:
                client_kwargs["endpoint_url"] = self.endpoint_url
            self._client = boto3.client("s3", **client_kwargs)

    @property
    def client(self):
        return self._client

    def is_s3_active(self) -> bool:
        return bool(self._client is not None and self.bucket_name and self.s3_enabled)

    def build_key(self, zone: str, relative_path: str) -> str:
        clean_zone = zone.strip("/")
        clean_rel = relative_path.lstrip("/")
        if self.prefix:
            return f"{self.prefix}/{clean_zone}/{clean_rel}"
        return f"{clean_zone}/{clean_rel}"

    def _local_path(self, zone: str, relative_path: str) -> str:
        path = os.path.join(self.local_dir, zone.strip("/"), relative_path.lstrip("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def upload_bytes(
        self,
        data: bytes,
        zone: str,
        relative_path: str,
        content_type: str = "application/octet-stream",
        mirror_local: bool = True,
    ) -> Dict[str, Any]:
        s3_key = self.build_key(zone, relative_path)
        local_path = self._local_path(zone, relative_path)

        if mirror_local:
            with open(local_path, "wb") as f:
                f.write(data)

        uploaded_to_s3 = False
        s3_uri = None
        if self.is_s3_active():
            self._client.put_object(
                Bucket=self.bucket_name,
                Key=s3_key,
                Body=data,
                ContentType=content_type,
            )
            uploaded_to_s3 = True
            s3_uri = f"s3://{self.bucket_name}/{s3_key}"

        return {
            "zone": zone,
            "s3_key": s3_key,
            "s3_uri": s3_uri,
            "uploaded_to_s3": uploaded_to_s3,
            "local_path": local_path if mirror_local else None,
        }

    def upload_dataframe(
        self,
        df: pd.DataFrame,
        zone: str,
        relative_path: str,
        mirror_local: bool = True,
    ) -> Dict[str, Any]:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        return self.upload_bytes(
            data=csv_bytes,
            zone=zone,
            relative_path=relative_path,
            content_type="text/csv",
            mirror_local=mirror_local,
        )

    def download_dataframe(self, zone: str, relative_path: str) -> pd.DataFrame:
        s3_key = self.build_key(zone, relative_path)
        if self.is_s3_active():
            try:
                response = self._client.get_object(Bucket=self.bucket_name, Key=s3_key)
                body = response["Body"].read()
                return pd.read_csv(io.BytesIO(body))
            except (ClientError, BotoCoreError):
                pass

        local_path = self._local_path(zone, relative_path)
        if not os.path.exists(local_path):
            raise FileNotFoundError(
                f"Dataset no encontrado ni en S3 ({s3_key}) ni en caché local ({local_path})."
            )
        return pd.read_csv(local_path)

    def upload_json(
        self,
        payload: Dict[str, Any],
        zone: str,
        relative_path: str,
        mirror_local: bool = True,
    ) -> Dict[str, Any]:
        raw = json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")
        return self.upload_bytes(
            data=raw,
            zone=zone,
            relative_path=relative_path,
            content_type="application/json",
            mirror_local=mirror_local,
        )

    def upload_file(
        self,
        source_path: str,
        zone: str,
        relative_path: str,
        content_type: str = "application/octet-stream",
        mirror_local: bool = True,
    ) -> Dict[str, Any]:
        with open(source_path, "rb") as f:
            data = f.read()
        return self.upload_bytes(
            data=data,
            zone=zone,
            relative_path=relative_path,
            content_type=content_type,
            mirror_local=mirror_local,
        )

    def list_zone_objects(self, zone: str) -> List[str]:
        if self.is_s3_active():
            try:
                prefix = self.build_key(zone, "")
                resp = self._client.list_objects_v2(Bucket=self.bucket_name, Prefix=prefix)
                return [obj["Key"] for obj in resp.get("Contents", [])]
            except (ClientError, BotoCoreError):
                pass

        zone_dir = os.path.join(self.local_dir, zone.strip("/"))
        items: List[str] = []
        for root, _, files in os.walk(zone_dir):
            for name in sorted(files):
                rel = os.path.relpath(os.path.join(root, name), self.local_dir)
                items.append(rel.replace(os.sep, "/"))
        return items

    def health_check(self) -> Dict[str, Any]:
        status: Dict[str, Any] = {
            "s3_enabled": self.s3_enabled,
            "s3_active": self.is_s3_active(),
            "bucket": self.bucket_name,
            "prefix": self.prefix,
            "local_data_lake": self.local_dir,
            "reachable": False,
        }
        if self.is_s3_active():
            try:
                self._client.head_bucket(Bucket=self.bucket_name)
                status["reachable"] = True
            except Exception as exc:
                status["error"] = str(exc)
        return status
