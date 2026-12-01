"""S3 access and the canonical key layout.

Every function here is synchronous (boto3). Call them from async code via an executor, never
directly on the event loop.

theseus-datasets/
  pool/{projectId}/{hash[0:2]}/{hash}{ext}   content-addressed, deduplicated upload pool
  snapshots/{versionId}/dataset.parquet      immutable, cut from the pool
  snapshots/{versionId}/manifest.json
  snapshots/{versionId}/preprocessed/{hh}/{hash}{ext}   preprocessed replacements built with that snapshot (not pooled)
  snapshots/{versionId}/augmented/{hh}/{hash}{ext}   augmented copies built with that snapshot (not pooled)
  snapshots/{versionId}/exports/{exportId}.zip       dataset exports of that snapshot (CSV, YOLO, COCO, ...)
  thumbnails/{size}/{key of the original object}.jpg   cached JPEG thumbnails, made on first request (see thumbnails.py)
theseus-training/
  {runId}/config.yaml                        compiled training config
  {runId}/results/                           the backend's output tree (model, names.json, ...)
  {runId}/evaluation/report.json             bounded evaluation report
  {runId}/evaluation/predictions.parquet     full per-row predictions
theseus-models/
  {runId}/model.{onnx|zip}                   converted export artifacts (shared by formats)
  {runId}/bundles/{exportId}.zip             assembled devkit/app bundles
  {runId}/expected.json                      golden sample for verify scripts
  custom/{modelId}/bundle.zip                a bring-your-own model upload, see custom_models.py
"""

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError

from omnitrain.core import constants as C
from omnitrain.settings import get_settings

if TYPE_CHECKING:
    from types_boto3_s3.client import S3Client

logger = logging.getLogger(__name__)

BUCKETS = (C.BUCKET_DATASETS, C.BUCKET_TRAINING, C.BUCKET_MODELS)
# upload_file goes multipart past one part, so a file of any size uploads (a single PUT stops at 5 GiB).
MULTIPART_BYTES = 64 * 1024**2


@lru_cache
def s3(endpoint_url: str | None = None) -> "S3Client":
    """Created lazily so importing the app never needs S3 to be reachable."""
    s = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url or s.s3_endpoint,
        aws_access_key_id=s.s3_access_key,
        aws_secret_access_key=s.s3_secret_key,
        region_name="us-east-1",
        # Explicit SigV4. Against a custom endpoint boto3 signs presigned URLs the legacy SigV2 way
        # (AWSAccessKeyId/Signature/Expires), which RustFS rejects with 403 SignatureDoesNotMatch.
        config=Config(signature_version="s3v4"),
    )


def check_buckets(timeout: float) -> None:
    """Raise unless every bucket answers. A client of its own with short timeouts and no retries, so a readiness probe
    against an unreachable store fails fast instead of tying up a thread."""
    s = get_settings()
    client = boto3.client(
        "s3",
        endpoint_url=s.s3_endpoint,
        aws_access_key_id=s.s3_access_key,
        aws_secret_access_key=s.s3_secret_key,
        region_name="us-east-1",
        config=Config(
            signature_version="s3v4",
            connect_timeout=timeout,
            read_timeout=timeout,
            retries={"max_attempts": 1, "mode": "standard"},
        ),
    )
    for bucket in BUCKETS:
        client.head_bucket(Bucket=bucket)


def ensure_buckets() -> None:
    """Create required buckets if they do not exist (idempotent)."""
    for bucket in BUCKETS:
        try:
            s3().head_bucket(Bucket=bucket)
        except ClientError:
            try:
                s3().create_bucket(Bucket=bucket)
                logger.info("Bucket %s created.", bucket)
            except Exception as e:
                logger.warning("Could not create bucket %s: %s", bucket, e)


# -- Key builders ----------------------------------------------------------------------------


def pool_key(project_id: str, content_hash: str, ext: str) -> str:
    return f"pool/{project_id}/{content_hash[:2]}/{content_hash}{ext}"


def snapshot_parquet_key(version_id: str) -> str:
    return f"snapshots/{version_id}/{C.DATASET_VERSION_FILENAME}"


def snapshot_manifest_key(version_id: str) -> str:
    return f"snapshots/{version_id}/manifest.json"


def augmented_prefix(version_id: str) -> str:
    """Everything a snapshot's augmentation wrote. Version-scoped on purpose, NOT in the content-addressed
    pool: an augmented copy belongs to exactly one snapshot, so deleting the snapshot deletes the prefix
    and no copy can be shared with (or deduplicated onto) a real pool item."""
    return f"snapshots/{version_id}/augmented/"


def augmented_key(version_id: str, content_hash: str, ext: str) -> str:
    return f"{augmented_prefix(version_id)}{content_hash[:2]}/{content_hash}{ext}"


def preprocessed_prefix(version_id: str) -> str:
    """Everything a snapshot's preprocessing wrote. Version-scoped, NOT in the content-addressed pool:
    a preprocessed replacement belongs to exactly one snapshot, so deleting the snapshot deletes the
    prefix and no replacement can be shared with (or deduplicated onto) a real pool item."""
    return f"snapshots/{version_id}/preprocessed/"


def preprocessed_key(version_id: str, content_hash: str, ext: str) -> str:
    return f"{preprocessed_prefix(version_id)}{content_hash[:2]}/{content_hash}{ext}"


# Long-edge pixel sizes a thumbnail may be requested at. A fixed set, so the cache can't grow without bound.
THUMBNAIL_SIZES = (128, 256, 512)


def thumbnail_key(source_key: str, size: int) -> str:
    """Where the cached thumbnail of `source_key` lives. Mirrors the original's path, so deleting
    an object (or a snapshot's preprocessed/augmented prefix) can find and delete its thumbnails."""
    return f"thumbnails/{size}/{source_key}.jpg"


def thumbnail_prefixes(source_prefix: str) -> list[str]:
    """One prefix per cached size covering the thumbnails of everything under `source_prefix`
    (a project's pool folder, a snapshot's folder), for prefix deletes."""
    return [f"thumbnails/{size}/{source_prefix}" for size in THUMBNAIL_SIZES]


def training_config_key(run_id: str) -> str:
    return f"{run_id}/{C.TRAINING_CONFIG_FILENAME}"


def training_results_prefix(run_id: str) -> str:
    return f"{run_id}/results/"


def evaluation_prefix(run_id: str) -> str:
    return f"{run_id}/evaluation/"


def evaluation_report_key(run_id: str) -> str:
    return f"{evaluation_prefix(run_id)}report.json"


def evaluation_predictions_key(run_id: str) -> str:
    return f"{evaluation_prefix(run_id)}predictions.parquet"


def dataset_exports_prefix(version_id: str) -> str:
    return f"snapshots/{version_id}/exports/"


def dataset_export_key(version_id: str, export_id: str) -> str:
    return f"{dataset_exports_prefix(version_id)}{export_id}.zip"


def export_key(run_id: str, artifact_filename: str) -> str:
    """The converted model artifact, e.g. `{run}/model.onnx`. Shared by every format built from it."""
    return f"{run_id}/{artifact_filename}"


def bundle_key(run_id: str, export_id: str) -> str:
    return f"{run_id}/bundles/{export_id}.zip"


def expected_sample_key(run_id: str) -> str:
    return f"{run_id}/expected.json"


def s3fs_path(bucket: str, key: str) -> str:
    """A path pandas can open through s3fs."""
    return f"s3://{bucket}/{key}"


# -- Object operations -----------------------------------------------------------------------


def get_upload_url(bucket: str, key: str, expires_in: int = 3600, content_type: str | None = None) -> str:
    """A time-limited presigned PUT URL, so the BROWSER can upload a large file straight to object storage
    instead of streaming it through this process. Signed against `s3_public_endpoint` for the same reason as
    `get_download_url`. The client must send the same Content-Type it was signed with."""
    params: dict[str, Any] = {"Bucket": bucket, "Key": key}
    if content_type:
        params["ContentType"] = content_type
    client = s3(get_settings().s3_public_endpoint)  # None falls back to s3_endpoint
    return client.generate_presigned_url("put_object", Params=params, ExpiresIn=expires_in)


def get_download_url(bucket: str, key: str, expires_in: int = 3600) -> str:
    """A time-limited URL for the BROWSER (dataset thumbnails, export/log/batch downloads).

    Signed against `s3_public_endpoint`, not the endpoint this process uses for its own S3 calls: the
    signature covers the Host header and the URL embeds the host, so a URL signed for a container-network
    hostname is useless to a browser on the host. Every other operation here keeps using `s3_endpoint`.
    """
    s = get_settings()
    client = s3(s.s3_public_endpoint)  # None falls back to s3_endpoint
    return client.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=expires_in)


def upload_bytes(bucket: str, key: str, data: bytes, content_type: str | None = None) -> None:
    extra: dict[str, Any] = {"ContentType": content_type} if content_type else {}
    s3().put_object(Bucket=bucket, Key=key, Body=data, **extra)


def download_bytes(bucket: str, key: str) -> bytes:
    return s3().get_object(Bucket=bucket, Key=key)["Body"].read()


def file_exists(bucket: str, key: str) -> bool:
    try:
        s3().head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def delete_file(bucket: str, key: str) -> None:
    s3().delete_object(Bucket=bucket, Key=key)


def delete_files(bucket: str, keys: list[str]) -> None:
    """Delete many objects in batches of 1000 (the S3 DeleteObjects limit)."""
    for i in range(0, len(keys), 1000):
        batch = [{"Key": k} for k in keys[i : i + 1000]]
        s3().delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": True})


def list_keys(bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    for page in s3().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(obj["Key"] for obj in page.get("Contents", []))
    return keys


def delete_prefix(bucket: str, prefix: str) -> int:
    """Delete everything under a prefix in batches of 1000 (the S3 DeleteObjects limit)."""
    keys = list_keys(bucket, prefix)
    delete_files(bucket, keys)
    return len(keys)


def delete_thumbnails(bucket: str, source_key: str) -> None:
    """Drop every cached size of one object's thumbnail."""
    delete_files(bucket, [thumbnail_key(source_key, size) for size in THUMBNAIL_SIZES])


class PoolUpload(NamedTuple):
    key: str
    hash: str
    byte_size: int
    is_duplicate: bool


def upload_to_pool(project_id: str, data: bytes, ext: str, content_type: str | None = None) -> PoolUpload:
    """Upload to the project's content-addressed pool, skipping the write if that hash already exists.

    Every dataset upload path must go through this, or per-project dedup silently breaks.
    """
    digest = hashlib.sha256(data).hexdigest()
    key = pool_key(project_id, digest, ext)
    existing = file_exists(C.BUCKET_DATASETS, key)
    if not existing:
        upload_bytes(C.BUCKET_DATASETS, key, data, content_type)
    return PoolUpload(key, digest, len(data), existing)


# -- Local files and model directories ------------------------------------------------


def download_file(bucket: str, key: str, local_path: str) -> str:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    s3().download_file(bucket, key, local_path)
    return local_path


def upload_file(bucket: str, key: str, local_path: str, content_type: str | None = None) -> None:
    config = TransferConfig(multipart_threshold=MULTIPART_BYTES, multipart_chunksize=MULTIPART_BYTES)
    extra = {"ContentType": content_type} if content_type else None
    s3().upload_file(local_path, bucket, key, ExtraArgs=extra, Config=config)


def object_size(bucket: str, key: str) -> int:
    return s3().head_object(Bucket=bucket, Key=key)["ContentLength"]


def free_bytes(path: str | os.PathLike[str]) -> int:
    """Free space on the disk that holds `path`."""
    return shutil.disk_usage(path).free


def upload_dir(bucket: str, prefix: str, local_dir: str, *, include: Callable[[str], bool] | None = None) -> int:
    """Upload files under local_dir to `prefix`, keeping relative paths (posix separators).

    `include` receives each file's relative posix path and returns whether to upload it.
    """
    count = 0
    for root, _dirs, files in os.walk(local_dir):
        for name in sorted(files):
            rel = os.path.relpath(os.path.join(root, name), local_dir).replace(os.sep, "/")
            if include is not None and not include(rel):
                continue
            upload_file(bucket, f"{prefix.rstrip('/')}/{rel}", os.path.join(root, name))
            count += 1
    logger.info("Uploaded %d files to s3://%s/%s", count, bucket, prefix)
    return count


def upload_json(bucket: str, key: str, data: Any) -> None:
    """Serialize and upload as a JSON object (no temp file)."""
    upload_bytes(
        bucket,
        key,
        json.dumps(data, indent=2, default=str).encode("utf-8"),
        "application/json",
    )


def download_prefix(bucket: str, prefix: str, local_dir: str) -> int:
    """Download every object under a prefix into local_dir, keeping relative paths."""
    count = 0
    for key in list_keys(bucket, prefix):
        rel = key[len(prefix) :].lstrip("/")
        if not rel:
            continue
        local_path = os.path.join(local_dir, rel)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        s3().download_file(bucket, key, local_path)
        count += 1
    logger.info("Downloaded %d files from s3://%s/%s", count, bucket, prefix)
    return count


_DOWNLOAD_COMPLETE_MARKER = ".download_complete"


def download_model(run_id: str) -> str:
    """Download a run's results directory to a local cache and return its path.

    Cache validity is a marker file written only after the download finishes, not merely a
    non-empty directory, so a download that died partway is never mistaken for a cache hit.
    """
    local_dir = str(get_settings().temp_dir / "models" / run_id)
    marker = os.path.join(local_dir, _DOWNLOAD_COMPLETE_MARKER)
    if not os.path.isfile(marker):
        shutil.rmtree(local_dir, ignore_errors=True)
        download_prefix(C.BUCKET_TRAINING, training_results_prefix(run_id), local_dir)
        with open(marker, "w"):
            pass
    return local_dir


def temp_dir_for(subdir: str, job_id: str) -> Path:
    """The local working folder of one job; `cleanup_temp` removes it."""
    return get_settings().temp_dir / subdir / job_id


def cleanup_temp(subdir: str, job_id: str) -> None:
    """Remove a local temp working directory for a finished job."""
    shutil.rmtree(get_settings().temp_dir / subdir / job_id, ignore_errors=True)
