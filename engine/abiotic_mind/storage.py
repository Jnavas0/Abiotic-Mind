from __future__ import annotations

import shutil
from pathlib import Path

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ClientError

from .settings import Settings


class ObjectStorage:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.backend = settings.storage_backend
        self.root = settings.storage_path.expanduser().resolve()
        self.client: BaseClient | None = None
        self.presign_client: BaseClient | None = None
        if self.backend == "s3":
            if not settings.s3_access_key_id or not settings.s3_secret_access_key:
                raise RuntimeError("S3 storage requires access and secret keys")
            self.client = boto3.client(
                "s3",
                endpoint_url=settings.s3_endpoint_url,
                region_name=settings.s3_region,
                aws_access_key_id=settings.s3_access_key_id.get_secret_value(),
                aws_secret_access_key=settings.s3_secret_access_key.get_secret_value(),
                config=Config(signature_version="s3v4", retries={"max_attempts": 4, "mode": "standard"}),
            )
            self.presign_client = self.client
            if settings.s3_presign_endpoint_url and settings.s3_presign_endpoint_url != settings.s3_endpoint_url:
                self.presign_client = boto3.client(
                    "s3",
                    endpoint_url=settings.s3_presign_endpoint_url,
                    region_name=settings.s3_region,
                    aws_access_key_id=settings.s3_access_key_id.get_secret_value(),
                    aws_secret_access_key=settings.s3_secret_access_key.get_secret_value(),
                    config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
                )
            if settings.s3_auto_create_bucket:
                try:
                    self.client.head_bucket(Bucket=settings.s3_bucket)
                except ClientError:
                    kwargs = {"Bucket": settings.s3_bucket}
                    if settings.s3_region != "us-east-1":
                        kwargs["CreateBucketConfiguration"] = {"LocationConstraint": settings.s3_region}
                    self.client.create_bucket(**kwargs)
        elif self.backend == "local":
            self.root.mkdir(parents=True, exist_ok=True)
        else:
            raise RuntimeError("storage_backend must be local or s3")

    def _local_path(self, key: str) -> Path:
        target = (self.root / key).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError("Invalid object key")
        return target

    def put_path(self, key: str, source: Path, *, content_type: str = "application/octet-stream") -> None:
        if self.client:
            self.client.upload_file(
                str(source),
                self.settings.s3_bucket,
                key,
                ExtraArgs={"ContentType": content_type, "ServerSideEncryption": "AES256"},
            )
            return
        target = self._local_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def download_to_path(self, key: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.client:
            self.client.download_file(self.settings.s3_bucket, key, str(target))
            return
        shutil.copyfile(self._local_path(key), target)

    def local_path(self, key: str) -> Path | None:
        return None if self.client else self._local_path(key)

    def presign_get(self, key: str) -> str | None:
        if not self.presign_client:
            return None
        return self.presign_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.settings.s3_bucket, "Key": key},
            ExpiresIn=self.settings.s3_presign_seconds,
        )

    def presign_put(self, key: str, *, content_type: str) -> str | None:
        if not self.presign_client:
            return None
        return self.presign_client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.settings.s3_bucket,
                "Key": key,
                "ContentType": content_type,
                "ServerSideEncryption": "AES256",
            },
            ExpiresIn=self.settings.s3_presign_seconds,
        )

    def head(self, key: str) -> dict[str, int | str] | None:
        if self.client:
            try:
                response = self.client.head_object(Bucket=self.settings.s3_bucket, Key=key)
            except ClientError as exc:
                if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                    return None
                raise
            return {"size": int(response["ContentLength"]), "etag": str(response.get("ETag", "")).strip('"')}
        path = self._local_path(key)
        return {"size": path.stat().st_size, "etag": ""} if path.exists() else None

    def delete(self, key: str) -> None:
        if self.client:
            self.client.delete_object(Bucket=self.settings.s3_bucket, Key=key)
        else:
            self._local_path(key).unlink(missing_ok=True)

    def ready(self) -> bool:
        if self.client:
            self.client.head_bucket(Bucket=self.settings.s3_bucket)
            return True
        return self.root.is_dir()
