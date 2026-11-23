"""Upload tuning YAML and retrieve verified result snapshots from R2."""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from botocore.exceptions import ClientError

from decentralized_llm.launch.r2 import client_from_environment, parse_s3_uri, results_uri_for_spec, safe_error_details

MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_SPEC_BYTES = 1024 * 1024


def _read_object(client: Any, bucket: str, key: str, limit: int) -> bytes:
    response = client.get_object(Bucket=bucket, Key=key)
    with response["Body"] as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("R2 object exceeds the permitted download size")
    return payload


def _experiment_folder(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", path.stem).strip("-")[:80] or "spec"
    return f"{stem}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:12]}"


def upload_spec(path: Path, prefix_uri: str) -> str:
    """Create a unique experiment folder, verify the uploaded YAML, and return its URI."""
    bucket, prefix = parse_s3_uri(prefix_uri)
    with path.open("rb") as stream:
        payload = stream.read(MAX_SPEC_BYTES + 1)
    if not payload.strip() or len(payload) > MAX_SPEC_BYTES:
        raise ValueError("The specification must be nonempty and at most 1 MiB")
    digest = hashlib.sha256(payload).hexdigest()
    client = client_from_environment()
    for _ in range(3):
        key = f"{prefix}/{_experiment_folder(path)}/spec.yaml"
        try:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=payload,
                IfNoneMatch="*",
                ContentMD5=base64.b64encode(hashlib.md5(payload, usedforsecurity=False).digest()).decode(),
                ContentType="application/yaml",
                Metadata={"sha256": digest},
            )
        except ClientError as error:
            if (
                error.response.get("Error", {}).get("Code") in {"PreconditionFailed", "412"}
                or error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 412
            ):
                continue
            raise
        head = client.head_object(Bucket=bucket, Key=key)
        if head.get("ContentLength") != len(payload) or head.get("Metadata", {}).get("sha256") != digest:
            raise ValueError("R2 specification upload verification failed")
        return f"s3://{bucket}/{key}"
    raise ValueError("Could not create a unique R2 experiment folder after 3 attempts")


def _validate_manifest(manifest: Any, prefix: str) -> dict[str, dict[str, Any]]:
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or manifest.get("run_prefix") != prefix:
        raise ValueError("Unsupported or mismatched R2 snapshot manifest")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("R2 snapshot manifest has no file mapping")
    for name, record in files.items():
        path = PurePosixPath(name)
        if (
            not name
            or path.is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))
            or "\\" in name
            or any(ord(char) < 32 for char in name)
            or not isinstance(record, dict)
        ):
            raise ValueError("Unsafe file path in R2 snapshot manifest")
        digest = record.get("sha256")
        size = record.get("size")
        if (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or type(size) is not int
            or size < 0
            or record.get("key") != f"{prefix}/objects/{digest}"
        ):
            raise ValueError("Invalid file record in R2 snapshot manifest")
    # File/directory conflicts must fail before any remote artifact is downloaded.
    names = set(files)
    if any(str(parent) in names for name in files for parent in PurePosixPath(name).parents):
        raise ValueError("Conflicting file paths in R2 snapshot manifest")
    return files


def download_results(uri: str, output: Path) -> dict[str, Any]:
    """Restore latest.json into a fresh directory, verifying every file before publication."""
    bucket, prefix = parse_s3_uri(uri)
    prefix = prefix.rstrip("/")
    # Do not resolve the leaf: a dangling output symlink is also an existing target.
    output = Path(os.path.abspath(output))
    if output.exists() or output.is_symlink():
        raise ValueError("The results output path must not already exist")
    client = client_from_environment()
    payload = _read_object(client, bucket, f"{prefix}/latest.json", MAX_MANIFEST_BYTES)
    manifest = json.loads(payload)
    files = _validate_manifest(manifest, prefix)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".r2-download-", dir=output.parent))
    try:
        for name, record in files.items():
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            response = client.get_object(Bucket=bucket, Key=record["key"])
            digest = hashlib.sha256()
            length = 0
            with response["Body"] as source, target.open("xb") as destination:
                while chunk := source.read(1024 * 1024):
                    length += len(chunk)
                    if length > record["size"]:
                        raise ValueError("R2 result size verification failed")
                    digest.update(chunk)
                    destination.write(chunk)
            if length != record["size"] or digest.hexdigest() != record["sha256"]:
                raise ValueError("R2 result checksum verification failed")
        if output.exists() or output.is_symlink():
            raise ValueError("The results output path appeared during the download")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


def main() -> None:
    from decentralized_llm.launch.bootstrap import restore_environment

    restore_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    upload = subparsers.add_parser("upload-spec", help="create an experiment folder and upload its tuning YAML")
    upload.add_argument("path", type=Path)
    upload.add_argument("--prefix", help="parent folder, such as s3://bucket/tuning")
    upload.add_argument("--uri", dest="legacy_uri", help=argparse.SUPPRESS)
    download = subparsers.add_parser("download", help="download and verify a run's latest result snapshot")
    download.add_argument("uri", help="s3://bucket/prefix/run-id shown in uploads.json")
    download.add_argument("--output", type=Path, required=True, help="new local directory")
    args = parser.parse_args()
    if args.command == "upload-spec":
        if args.legacy_uri is not None:
            parser.error(
                "--uri was replaced by --prefix s3://bucket/tuning; uploads now create a new experiment folder"
            )
        if args.prefix is None:
            parser.error("upload-spec requires --prefix s3://bucket/tuning")
    try:
        if args.command == "upload-spec":
            spec_uri = upload_spec(args.path, args.prefix)
            print(f"Specification uploaded and verified: {spec_uri}")
            print(f"TUNING_SPEC_URL={spec_uri}")
            print(f"TUNING_RESULTS_URI={results_uri_for_spec(spec_uri)}")
        else:
            manifest = download_results(args.uri, args.output)
            print(f"Downloaded and verified {len(manifest['files'])} files to {args.output}")
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    except Exception as error:
        # SDK errors can contain request URLs or credentials; keep them out of output.
        parser.exit(1, f"R2 transfer failed; {safe_error_details(error)}\n")


if __name__ == "__main__":
    main()
