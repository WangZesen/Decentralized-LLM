"""Private R2 inputs and incremental, verified tuning-result snapshots."""

import base64
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit

from loguru import logger

from decentralized_llm.runtime import atomic_json

CHUNK_BYTES = 1024 * 1024
DEFAULT_INTERVAL_SECONDS = 900.0
_OMIT_DIRECTORIES = {".aws", ".cache", ".git", ".ssh", ".venv", "__pycache__"}
_OMIT_RUNTIME_DIRECTORIES = {"cache", "caches", "data", "datasets"}
_OMIT_SUFFIXES = {".bin", ".ckpt", ".key", ".pem", ".pt", ".pth", ".pyc", ".safetensors", ".so", ".tmp"}


def safe_error_details(error: Exception) -> str:
    """Expose recognized error codes, never SDK messages, request URLs, or credentials."""
    from botocore.exceptions import ClientError

    hints = {
        "Unauthorized": "check the R2 S3 Access Key ID and Secret Access Key pair",
        "InvalidAccessKeyId": "check the R2 S3 Access Key ID",
        "AccessDenied": "check Object Read & Write permission for this bucket",
        "SignatureDoesNotMatch": "check the R2 Secret Access Key and account endpoint",
        "ExpiredToken": "refresh temporary credentials",
        "InvalidToken": "check or remove AWS_SESSION_TOKEN for permanent R2 credentials",
        "ExpiredRequest": "check the host clock",
        "RequestTimeTooSkewed": "check the host clock",
        "NoSuchKey": "check the specification object key",
        "NoSuchBucket": "check the bucket and account endpoint",
        "NotEntitled": "check R2 access for this account",
        "SlowDown": "retry after rate limiting",
        "TooManyRequests": "retry after rate limiting",
        "InternalError": "retry the R2 request",
        "ServiceUnavailable": "retry the R2 request",
    }
    if isinstance(error, ClientError):
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        label = f"HTTP {status}" if type(status) is int and 100 <= status <= 599 else "R2 request rejected"
        code = error.response.get("Error", {}).get("Code")
        if isinstance(code, str) and code in hints:
            return f"{label}; {code}: {hints[code]}"
        return label
    known_types = {
        "EndpointConnectionError",
        "ConnectTimeoutError",
        "ReadTimeoutError",
        "ConnectionClosedError",
        "SSLError",
        "ProxyConnectionError",
        "NoCredentialsError",
        "PartialCredentialsError",
    }
    name = type(error).__name__
    return name if name in known_types else "request or local file operation failed"


class _InvalidSpecification(ValueError):
    """Only our own validation messages may escape the network error redaction."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def parse_s3_uri(value: str) -> tuple[str, str]:
    """Return a bucket and literal object key/prefix, rejecting ambiguous URI syntax."""
    parsed = urlsplit(value)
    if (
        parsed.scheme != "s3"
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", parsed.netloc)
        or parsed.query
        or parsed.fragment
        or not parsed.path.startswith("/")
        or any(part in {".", ".."} for part in parsed.path.split("/"))
    ):
        raise ValueError("Use an s3://bucket/object-key or s3://bucket/results-prefix URI without query or fragment")
    key = parsed.path.lstrip("/").rstrip("/")
    if not key:
        raise ValueError("An R2 object key or results prefix is required after the bucket")
    return parsed.netloc, key


def _endpoint(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("R2_ENDPOINT_URL must be an HTTPS account endpoint without a bucket, path, or credentials")
    return value.rstrip("/")


def results_uri_for_spec(uri: str) -> str:
    """Keep separate launch results beside the uploaded specification."""
    bucket, key = parse_s3_uri(uri)
    parent = key.rpartition("/")[0]
    return f"s3://{bucket}/{parent + '/' if parent else ''}runs"


def client_from_environment(endpoint: str | None = None) -> Any:
    """Use only explicit environment credentials; never probe host profiles or metadata."""
    selected_endpoint = _endpoint(endpoint or os.environ.get("R2_ENDPOINT_URL", ""))
    access_key = os.environ.get("AWS_ACCESS_KEY_ID", "")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    if not access_key or not secret_key:
        raise ValueError("Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY to R2 object read/write credentials")
    import boto3
    import botocore.session
    from botocore.config import Config

    try:
        session = botocore.session.Session()
        config_store = session.get_component("config_store")
        config_store.set_config_variable("profile", None)
        config_store.set_config_variable("config_file", os.devnull)
        config_store.set_config_variable("credentials_file", os.devnull)
        return boto3.Session(botocore_session=session).client(
            "s3",
            endpoint_url=selected_endpoint,
            region_name="auto",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            aws_session_token=os.environ.get("AWS_SESSION_TOKEN") or None,
            config=Config(
                signature_version="s3v4",
                connect_timeout=10,
                read_timeout=30,
                retries={"mode": "standard", "total_max_attempts": 3},
                s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )
    except Exception:
        raise RuntimeError("Cannot initialize the R2 client; check its endpoint and environment credentials") from None


def download_spec(url: str, max_bytes: int) -> bytes:
    bucket, key = parse_s3_uri(url)
    client = client_from_environment()
    last_error: Exception = RuntimeError()
    for attempt in range(3):
        try:
            response = client.get_object(Bucket=bucket, Key=key)
            body = response["Body"]
            try:
                if response.get("ContentLength", 0) > max_bytes:
                    raise _InvalidSpecification("tuning specification exceeds the 1 MiB limit")
                payload = body.read(max_bytes + 1)
            finally:
                body.close()
            if len(payload) > max_bytes:
                raise _InvalidSpecification("tuning specification exceeds the 1 MiB limit")
            if not payload.strip():
                raise _InvalidSpecification("tuning specification is empty")
            return payload
        except _InvalidSpecification:
            raise
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"R2 specification download failed; {safe_error_details(last_error)}") from None


def _included(path: Path) -> bool:
    if any(part in _OMIT_DIRECTORIES for part in path.parts):
        return False
    if (
        len(path.parts) > 1
        and path.parts[0] == "study"
        and path.parts[1] in _OMIT_RUNTIME_DIRECTORIES | {"checkpoints"}
    ):
        return False
    name = path.name.lower()
    return not (
        name.startswith(".env")
        or name.endswith(".env")
        or name in {"credentials", "credentials.json", "secrets.json", "secrets.yaml", "secrets.yml"}
        or name.endswith((".lock", "~"))
        and name != "uv.lock"
        or path.suffix.lower() in _OMIT_SUFFIXES
    )


def _artifact_paths(work_dir: Path) -> Iterator[Path]:
    """Never follow symlinks or collect general contents of the working directory."""
    for name in ("startup.json", "startup.log"):
        path = work_dir / name
        if path.is_file() and not path.is_symlink():
            yield Path(name)
    for subtree in ("inputs", "study"):
        root = work_dir / subtree
        if root.is_symlink() or not root.is_dir():
            continue
        for directory, directories, filenames in os.walk(root, followlinks=False):
            directories[:] = sorted(
                name
                for name in directories
                if _included((Path(directory) / name).relative_to(work_dir))
                and not (Path(directory) / name).is_symlink()
            )
            for name in sorted(filenames):
                path = Path(directory) / name
                relative = path.relative_to(work_dir)
                if _included(relative) and path.is_file() and not path.is_symlink():
                    yield relative


def _open_artifact(work_dir: Path, relative: Path) -> BinaryIO:
    """Use no-follow opens for every path component, including against rename races."""
    descriptor = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for component in relative.parts[:-1]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        file_descriptor = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
    finally:
        os.close(descriptor)
    if not stat.S_ISREG(os.fstat(file_descriptor).st_mode):
        os.close(file_descriptor)
        raise ValueError("R2 snapshots accept regular files only")
    return os.fdopen(file_descriptor, "rb")


class UploadManager:
    """Upload immutable file contents, then publish a manifest only after verification."""

    def __init__(self, work_dir: Path, settings: dict[str, Any], client: Any, interval: float) -> None:
        self.work_dir = work_dir
        self.endpoint: str = settings["endpoint"]
        self.bucket: str = settings["bucket"]
        self.run_prefix: str = settings["run_prefix"]
        self.client = client
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._verified: set[tuple[str, int]] = set()
        self._last_snapshot: str | None = None

    @classmethod
    def create(cls, work_dir: Path) -> UploadManager | None:
        work_dir = work_dir.resolve()
        settings_path = work_dir / "r2.json"
        selected_uri = os.environ.get("TUNING_RESULTS_URI", "")
        selected_endpoint = os.environ.get("R2_ENDPOINT_URL", "")
        if not settings_path.exists() and not selected_uri:
            spec_uri = os.environ.get("TUNING_SPEC_URL", "")
            has_study = (work_dir / "inputs/spec.yaml").exists() or (work_dir / "study/state.json").exists()
            if not has_study and urlsplit(spec_uri).scheme == "s3":
                selected_uri = results_uri_for_spec(spec_uri)
        if settings_path.exists():
            try:
                settings = json.loads(settings_path.read_text())
                bucket, prefix = parse_s3_uri(settings["results_uri"])
                endpoint = _endpoint(settings["endpoint"])
                if (
                    settings["version"] != 1
                    or settings["bucket"] != bucket
                    or not settings["run_prefix"].startswith(prefix + "/")
                    or len(settings["run_prefix"][len(prefix) + 1 :].split("/")) != 1
                ):
                    raise ValueError
            except Exception:
                raise ValueError("Invalid frozen R2 destination in r2.json") from None
            if selected_uri and parse_s3_uri(selected_uri) != (bucket, prefix):
                raise ValueError("TUNING_RESULTS_URI differs from the frozen destination; use a new working directory")
            if selected_endpoint and _endpoint(selected_endpoint) != endpoint:
                raise ValueError("R2_ENDPOINT_URL differs from the frozen destination; use a new working directory")
        elif selected_uri:
            bucket, prefix = parse_s3_uri(selected_uri)
            endpoint = _endpoint(selected_endpoint)
            run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
            settings = {
                "version": 1,
                "endpoint": endpoint,
                "bucket": bucket,
                "results_uri": f"s3://{bucket}/{prefix}",
                "run_prefix": f"{prefix}/{run_id}",
            }
        else:
            return None
        try:
            interval = float(os.environ.get("TUNING_UPLOAD_INTERVAL_SECONDS", str(DEFAULT_INTERVAL_SECONDS)))
            if not math.isfinite(interval) or interval <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("TUNING_UPLOAD_INTERVAL_SECONDS must be a positive finite number") from None
        client = client_from_environment(endpoint)
        work_dir.mkdir(parents=True, exist_ok=True)
        if not settings_path.exists():
            atomic_json(settings_path, settings)
        return cls(work_dir, settings, client, interval)

    def _status(self, status: str, final: bool, **details: Any) -> None:
        atomic_json(
            self.work_dir / "uploads.json",
            {
                "version": 1,
                "status": status,
                "updated_at": _now(),
                "run_uri": f"s3://{self.bucket}/{self.run_prefix}",
                "final": final,
                "snapshot_key": self._last_snapshot,
                **details,
            },
        )

    def _verify(self, key: str, size: int, sha256: str) -> None:
        metadata = self.client.head_object(Bucket=self.bucket, Key=key)
        if metadata["ContentLength"] != size or metadata.get("Metadata", {}).get("sha256") != sha256:
            raise RuntimeError("R2 object verification failed")

    def _put(self, key: str, body: Any, size: int, sha256: str, md5: str, content_type: str | None = None) -> None:
        options: dict[str, Any] = {"ContentType": content_type} if content_type else {}
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentLength=size,
            ContentMD5=md5,
            Metadata={"sha256": sha256},
            **options,
        )
        self._verify(key, size, sha256)

    def _put_json(self, key: str, value: dict[str, Any]) -> None:
        payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
        md5 = base64.b64encode(hashlib.md5(payload, usedforsecurity=False).digest()).decode()
        self._put(key, payload, len(payload), hashlib.sha256(payload).hexdigest(), md5, "application/json")

    def _upload_file(self, relative: Path) -> dict[str, Any]:
        temporary_dir = self.work_dir / "tmp"
        temporary_dir.mkdir(exist_ok=True)
        with _open_artifact(self.work_dir, relative) as source, tempfile.TemporaryFile(dir=temporary_dir) as snapshot:
            size = os.fstat(source.fileno()).st_size
            remaining = size
            digest = hashlib.sha256()
            md5_digest = hashlib.md5(usedforsecurity=False)
            while remaining:
                chunk = source.read(min(CHUNK_BYTES, remaining))
                if not chunk:
                    raise RuntimeError("An artifact was truncated during snapshot; retry the upload")
                snapshot.write(chunk)
                digest.update(chunk)
                md5_digest.update(chunk)
                remaining -= len(chunk)
            sha256 = digest.hexdigest()
            key = f"{self.run_prefix}/objects/{sha256}"
            if (sha256, size) not in self._verified:
                from botocore.exceptions import ClientError

                try:
                    self._verify(key, size, sha256)
                except ClientError as error:
                    if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
                        raise
                    snapshot.seek(0)
                    self._put(key, snapshot, size, sha256, base64.b64encode(md5_digest.digest()).decode())
                self._verified.add((sha256, size))
            return {"key": key, "sha256": sha256, "size": size}

    def snapshot(self, *, final: bool = False) -> bool:
        """A periodic snapshot is a set of per-file captures, not a transaction or checkpoint."""
        try:
            if final:
                # Recheck reused objects at exit, including after an external lifecycle deletion.
                self._verified.clear()
            self._status("uploading", final)
            entries = {}
            for relative in _artifact_paths(self.work_dir):
                if not final and self._stop.is_set():
                    return False
                try:
                    entries[relative.as_posix()] = self._upload_file(relative)
                except FileNotFoundError:
                    # A report's optional winner or an atomic output can disappear between enumeration and open.
                    if final:
                        raise
            state_path = self.work_dir / "startup.json"
            status = json.loads(state_path.read_text()).get("status") if state_path.exists() else None
            snapshot_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
            snapshot_key = f"{self.run_prefix}/snapshots/{snapshot_id}.json"
            manifest = {
                "version": 1,
                "run_prefix": self.run_prefix,
                "created_at": _now(),
                "final": final,
                "tuning_status": status,
                "snapshot_key": snapshot_key,
                "files": entries,
            }
            if not final and self._stop.is_set():
                return False
            self._put_json(snapshot_key, manifest)
            if not final and self._stop.is_set():
                return False
            self._put_json(f"{self.run_prefix}/latest.json", manifest)
            self._last_snapshot = snapshot_key
            if not final and self._stop.is_set():
                return False
            self._status("complete", final, files=len(entries), bytes=sum(item["size"] for item in entries.values()))
            logger.info("R2 snapshot uploaded: {} files (final={})", len(entries), final)
            return True
        except Exception as error:
            if not final and self._stop.is_set():
                return False
            # SDK exceptions may contain signed URLs, request headers or credentials.
            message = f"R2 snapshot upload failed; {safe_error_details(error)}"
            try:
                self._status("failed", final, error=message)
            except OSError:
                pass
            logger.error(message)
            return False

    def _periodic(self) -> None:
        while not self._stop.is_set():
            self.snapshot()
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("The R2 uploader is already started")
        self._thread = threading.Thread(target=self._periodic, name="tuning-r2-upload", daemon=True)
        self._thread.start()

    def finish(self) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self.snapshot(final=True)
