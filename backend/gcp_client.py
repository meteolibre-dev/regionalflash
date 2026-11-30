"""Google Cloud Storage client supporting ADC, service-account file, or JSON secret env var."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from typing import Optional

from google.cloud import storage
from google.oauth2 import service_account
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import GCPConfig, get_config

logger = logging.getLogger("regionalflash.backend.gcp")


@dataclass
class GCSFileInfo:
    name: str
    bucket: str
    blob_name: str
    size: int
    updated: datetime
    gcs_uri: str


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Parse `gs://bucket/path/to/obj` -> `(bucket, path/to/obj)`."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {uri}")
    rest = uri[5:]
    bucket, _, blob = rest.partition("/")
    if not bucket or not blob:
        raise ValueError(f"Invalid gs:// URI: {uri}")
    return bucket, blob


class GCPStorageClient:
    """Thin retrying GCS wrapper matching FlashNet conventions."""

    def __init__(self, config: Optional[GCPConfig] = None) -> None:
        self.config = config or get_config().gcp
        self._client: Optional[storage.Client] = None

    def _get_client(self) -> storage.Client:
        if self._client is not None:
            return self._client

        credentials = None
        # 1. Explicit file path
        cred_path = self.config.credentials_path or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if cred_path and os.path.isfile(cred_path):
            credentials = service_account.Credentials.from_service_account_file(cred_path)
        else:
            # 2. Inline JSON secret (Cloud Run --set-secrets GCP_CREDENTIALS=GCP-CREDENTIALS-SECRET:latest)
            raw_json = os.environ.get("GCP_CREDENTIALS")
            if raw_json:
                stripped = raw_json.strip()
                if stripped.startswith("{"):
                    credentials = service_account.Credentials.from_service_account_info(json.loads(stripped))
                elif os.path.isfile(stripped):
                    credentials = service_account.Credentials.from_service_account_file(stripped)

        # 3. Fallback to GCE/Cloud Run Workload Identity (ADC) when credentials is None
        self._client = storage.Client(project=self.config.project_id, credentials=credentials)
        return self._client

    def _bucket(self, bucket_name: str) -> storage.Bucket:
        return self._get_client().bucket(bucket_name)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10), retry=retry_if_exception_type(Exception))
    def download_uri(self, gcs_uri: str, dest_path: str | Path) -> Path:
        bucket_name, blob_name = parse_gcs_uri(gcs_uri)
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        logger.info("Downloading %s -> %s", gcs_uri, dest)
        self._bucket(bucket_name).blob(blob_name).download_to_filename(str(tmp))
        tmp.replace(dest)
        return dest

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10), retry=retry_if_exception_type(Exception))
    def upload_file(
        self,
        local_path: str | Path,
        dest_blob: str,
        bucket_name: Optional[str] = None,
        content_type: Optional[str] = None,
        cache_control: Optional[str] = None,
    ) -> str:
        bucket_name = bucket_name or self.config.dest_bucket
        blob_name = dest_blob.lstrip("/")
        blob = self._bucket(bucket_name).blob(blob_name)
        if cache_control:
            blob.cache_control = cache_control
        logger.info("Uploading %s -> gs://%s/%s", local_path, bucket_name, blob_name)
        blob.upload_from_filename(str(local_path), content_type=content_type)
        return f"gs://{bucket_name}/{blob_name}"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10), retry=retry_if_exception_type(Exception))
    def upload_text(
        self,
        text: str,
        dest_blob: str,
        bucket_name: Optional[str] = None,
        content_type: str = "application/json",
        cache_control: Optional[str] = "no-cache, max-age=60",
    ) -> str:
        bucket_name = bucket_name or self.config.dest_bucket
        blob_name = dest_blob.lstrip("/")
        blob = self._bucket(bucket_name).blob(blob_name)
        if cache_control:
            blob.cache_control = cache_control
        blob.upload_from_string(text, content_type=content_type)
        logger.info("Uploaded text -> gs://%s/%s", bucket_name, blob_name)
        return f"gs://{bucket_name}/{blob_name}"

    def blob_exists(self, blob_name: str, bucket_name: Optional[str] = None) -> bool:
        bucket_name = bucket_name or self.config.source_bucket
        return self._bucket(bucket_name).blob(blob_name.lstrip("/")).exists()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10), retry=retry_if_exception_type(Exception))
    def list_files(
        self,
        prefix: str = "",
        bucket_name: Optional[str] = None,
        extension: Optional[str] = None,
    ) -> list[GCSFileInfo]:
        bucket_name = bucket_name or self.config.source_bucket
        full_prefix = prefix.lstrip("/")
        blobs = self._bucket(bucket_name).list_blobs(prefix=full_prefix)
        out: list[GCSFileInfo] = []
        for b in blobs:
            if extension and not b.name.endswith(extension):
                continue
            out.append(
                GCSFileInfo(
                    name=os.path.basename(b.name),
                    bucket=bucket_name,
                    blob_name=b.name,
                    size=int(b.size or 0),
                    updated=b.updated,
                    gcs_uri=f"gs://{bucket_name}/{b.name}",
                )
            )
        return out

    def get_latest_input(self, date_prefix: Optional[str] = None) -> Optional[GCSFileInfo]:
        """Return newest `.h5` input file in `gs://{source_bucket}/{source_prefix}/`."""
        base = self.config.source_prefix.rstrip("/")
        prefix = f"{base}/{date_prefix}" if date_prefix else f"{base}/"
        files = self.list_files(prefix=prefix, bucket_name=self.config.source_bucket, extension=".h5")
        if not files:
            return None
        # Filenames start with YYYY-MM-DD_HH-MM so lexical sort matches forecast time; tie-break by updated
        files.sort(key=lambda f: (f.name, f.updated), reverse=True)
        return files[0]
