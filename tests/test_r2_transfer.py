"""Exercise signed SDK requests, snapshots, and verified restoration over a local S3 fixture."""

import base64
import hashlib
import json
import re
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import boto3
import pytest
from botocore.config import Config

from decentralized_llm.launch import r2, r2_cli


@pytest.fixture
def s3_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    objects: dict[str, tuple[bytes, dict[str, str]]] = {}
    requests: list[tuple[str, str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def object_key(self) -> str:
            requests.append((self.command, self.path, self.headers.get("Authorization", "")))
            return unquote(urlsplit(self.path).path)

        def do_PUT(self) -> None:
            key = self.object_key()
            content = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("If-None-Match") == "*" and key in objects:
                self.send_error(412, "Precondition failed")
                return
            md5 = base64.b64encode(hashlib.md5(content, usedforsecurity=False).digest()).decode()
            if self.headers.get("Content-MD5") != md5:
                self.send_error(400, "Invalid digest")
                return
            metadata = {
                name.lower(): value for name, value in self.headers.items() if name.lower().startswith("x-amz-meta-")
            }
            objects[key] = (content, metadata)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.send_header("ETag", '"' + hashlib.md5(content, usedforsecurity=False).hexdigest() + '"')
            self.end_headers()

        def send_object(self, *, body: bool) -> None:
            key = self.object_key()
            if key not in objects:
                self.send_error(404, "Not found")
                return
            content, metadata = objects[key]
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            for name, value in metadata.items():
                self.send_header(name, value)
            self.end_headers()
            if body:
                self.wfile.write(content)

        def do_HEAD(self) -> None:
            self.send_object(body=False)

        def do_GET(self) -> None:
            self.send_object(body=True)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = boto3.client(
        "s3",
        endpoint_url=f"http://127.0.0.1:{server.server_port}",
        aws_access_key_id="fixture-access",
        aws_secret_access_key="fixture-secret",
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            retries={"total_max_attempts": 1},
        ),
    )
    monkeypatch.setattr(r2, "client_from_environment", lambda endpoint=None: client)
    monkeypatch.setattr(r2_cli, "client_from_environment", lambda endpoint=None: client)
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://fixture.r2.cloudflarestorage.com")
    monkeypatch.setenv("TUNING_RESULTS_URI", "s3://fixture-bucket/tuning")
    monkeypatch.delenv("TUNING_SPEC_URL", raising=False)
    monkeypatch.delenv("TUNING_UPLOAD_INTERVAL_SECONDS", raising=False)
    try:
        yield {"objects": objects, "requests": requests, "client": client}
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_signed_sdk_round_trip_and_incremental_snapshots(
    s3_server: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text("base:\n  configs: [../base.yaml]\n")
    spec_uri = r2_cli.upload_spec(spec, "s3://fixture-bucket/tuning")
    assert r2.download_spec(spec_uri, 1024) == spec.read_bytes()
    monkeypatch.setenv("TUNING_SPEC_URL", spec_uri)
    monkeypatch.delenv("TUNING_RESULTS_URI")
    work = tmp_path / "work"
    manager = r2.UploadManager.create(work)
    assert manager is not None
    assert f"s3://{manager.bucket}/{manager.run_prefix}".startswith(spec_uri.removesuffix("/spec.yaml") + "/runs/")
    (work / "inputs").mkdir(parents=True)
    (work / "study").mkdir()
    (work / "inputs/spec.yaml").write_bytes(spec.read_bytes())
    (work / "startup.json").write_text('{"status":"running"}')
    (work / "study/report.md").write_text("First report\n")
    assert manager.snapshot()
    first = json.loads(s3_server["objects"][f"/fixture-bucket/{manager.run_prefix}/latest.json"][0])
    (work / "study/report.md").write_text("Final report\n")
    (work / "startup.json").write_text('{"status":"complete"}')
    assert manager.finish()
    manifest = r2_cli.download_results(f"s3://fixture-bucket/{manager.run_prefix}", tmp_path / "restored")
    assert manifest["final"] and manifest["tuning_status"] == "complete"
    assert (tmp_path / "restored/study/report.md").read_text() == "Final report\n"
    assert (tmp_path / "restored/inputs/spec.yaml").read_bytes() == spec.read_bytes()
    assert first["files"]["study/report.md"]["key"] != manifest["files"]["study/report.md"]["key"]
    unchanged_key = f"/fixture-bucket/{manifest['files']['inputs/spec.yaml']['key']}"
    assert sum(method == "PUT" and path == unchanged_key for method, path, _ in s3_server["requests"]) == 1
    assert all(auth.startswith("AWS4-HMAC-SHA256 ") for _, _, auth in s3_server["requests"])
    assert not list((work / "tmp").iterdir())


def test_spec_upload_creates_unique_named_folders(s3_server: dict[str, Any], tmp_path: Path) -> None:
    spec = tmp_path / "Learning rate (20M).yaml"
    spec.write_text("base: {}\n")
    first = r2_cli.upload_spec(spec, "s3://fixture-bucket/tuning/")
    second = r2_cli.upload_spec(spec, "s3://fixture-bucket/tuning")
    assert first != second
    for uri in (first, second):
        assert re.fullmatch(r"s3://fixture-bucket/tuning/Learning-rate-20M-\d{8}T\d{6}Z-[a-f0-9]{12}/spec.yaml", uri)
        assert r2.download_spec(uri, 1024) == spec.read_bytes()


@pytest.mark.parametrize("exhausted", [False, True])
def test_spec_collision_never_overwrites_existing_object(
    s3_server: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exhausted: bool
) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text("base: {}\n")
    old_key = "/fixture-bucket/tuning/taken/spec.yaml"
    s3_server["objects"][old_key] = (b"existing experiment", {})
    folders = iter(["taken", "taken", "taken"] if exhausted else ["taken", "available"])
    monkeypatch.setattr(r2_cli, "_experiment_folder", lambda _: next(folders))
    if exhausted:
        with pytest.raises(ValueError, match="after 3 attempts"):
            r2_cli.upload_spec(spec, "s3://fixture-bucket/tuning")
    else:
        assert (
            r2_cli.upload_spec(spec, "s3://fixture-bucket/tuning") == "s3://fixture-bucket/tuning/available/spec.yaml"
        )
    assert s3_server["objects"][old_key][0] == b"existing experiment"


def test_upload_cli_emits_settings_for_the_same_folder(
    s3_server: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text("base: {}\n")
    monkeypatch.setattr(sys, "argv", ["tuning-r2", "upload-spec", str(spec), "--prefix", "s3://fixture-bucket/tuning"])
    r2_cli.main()
    settings = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines() if line.startswith("TUNING_"))
    assert settings["TUNING_RESULTS_URI"] == settings["TUNING_SPEC_URL"].removesuffix("/spec.yaml") + "/runs"
    assert r2.download_spec(settings["TUNING_SPEC_URL"], 1024) == spec.read_bytes()


@pytest.mark.parametrize("argument", ["--uri", "--uri=s3://fixture-bucket/old.yaml"])
def test_upload_cli_rejects_old_uri_with_migration_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argument: str
) -> None:
    args = ["tuning-r2", "upload-spec", "spec.yaml", argument]
    if argument == "--uri":
        args.append("s3://fixture-bucket/old.yaml")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        r2_cli.main()
    assert error.value.code == 2
    assert "--uri was replaced by --prefix" in capsys.readouterr().err


def test_corruption_never_publishes_restored_directory(s3_server: dict[str, Any], tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "startup.json").write_text('{"status":"complete"}')
    manager = r2.UploadManager.create(work)
    assert manager is not None and manager.finish()
    manifest = json.loads(s3_server["objects"][f"/fixture-bucket/{manager.run_prefix}/latest.json"][0])
    key = f"/fixture-bucket/{manifest['files']['startup.json']['key']}"
    content, metadata = s3_server["objects"][key]
    s3_server["objects"][key] = (b"x" * len(content), metadata)
    with pytest.raises(ValueError, match="checksum"):
        r2_cli.download_results(f"s3://fixture-bucket/{manager.run_prefix}", tmp_path / "restored")
    assert not (tmp_path / "restored").exists()
    assert not list(tmp_path.glob(".r2-download-*"))


@pytest.mark.parametrize("path", ["../escape", "/absolute", "study/../escape", "study//bad", "study\\bad"])
def test_restore_rejects_unsafe_manifest_paths(path: str) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        r2_cli._validate_manifest({"version": 1, "run_prefix": "tuning/run", "files": {path: {}}}, "tuning/run")


def test_restore_rejects_objects_outside_run_and_file_directory_conflicts() -> None:
    digest = "a" * 64
    record = {"sha256": digest, "size": 1, "key": f"different-run/objects/{digest}"}
    manifest: dict[str, Any] = {"version": 1, "run_prefix": "tuning/run", "files": {"study/report.md": record}}
    with pytest.raises(ValueError, match="Invalid file record"):
        r2_cli._validate_manifest(manifest, "tuning/run")
    record["key"] = f"tuning/run/objects/{digest}"
    manifest["files"] = {"study": record, "study/report.md": record}
    with pytest.raises(ValueError, match="Conflicting"):
        r2_cli._validate_manifest(manifest, "tuning/run")


def test_restore_refuses_existing_output_without_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def unexpected() -> None:
        pytest.fail("Existing output must fail before constructing client")

    monkeypatch.setattr(r2_cli, "client_from_environment", unexpected)
    with pytest.raises(ValueError, match="already exist"):
        r2_cli.download_results("s3://fixture-bucket/tuning/run", tmp_path)
