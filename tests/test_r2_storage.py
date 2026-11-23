"""R2 snapshots preserve verified artifacts without collecting data or credentials."""

import base64
import hashlib
import io
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from decentralized_llm.launch import r2


class MemoryS3:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}
        self.puts: list[str] = []
        self.heads: list[str] = []
        self.fail_put: str | None = None
        self.corrupt_head: str | None = None

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.heads.append(Key)
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        payload, metadata = self.objects[Key]
        return {"ContentLength": len(payload) + (Key == self.corrupt_head), "Metadata": metadata}

    def put_object(self, *, Bucket: str, Key: str, Body: Any, **kwargs: Any) -> None:
        if self.fail_put is not None and self.fail_put in Key:
            raise RuntimeError("SECRET-CREDENTIAL signed-URL-SECRET")
        payload = Body if isinstance(Body, bytes) else Body.read()
        assert len(payload) == kwargs["ContentLength"]
        assert kwargs["ContentMD5"] == base64.b64encode(hashlib.md5(payload, usedforsecurity=False).digest()).decode()
        assert kwargs["Metadata"]["sha256"] == hashlib.sha256(payload).hexdigest()
        self.objects[Key] = (payload, kwargs["Metadata"])
        self.puts.append(Key)


@pytest.fixture(autouse=True)
def isolate_r2(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "R2_ENDPOINT_URL",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "TUNING_RESULTS_URI",
        "TUNING_SPEC_URL",
        "TUNING_UPLOAD_INTERVAL_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> MemoryS3:
    client = MemoryS3()
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com")
    monkeypatch.setenv("TUNING_RESULTS_URI", "s3://decentralized-llm/tuning")
    monkeypatch.setattr(r2, "client_from_environment", lambda endpoint=None: client)
    return client


def write(path: Path, payload: bytes = b"artifact") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def manager(tmp_path: Path) -> r2.UploadManager:
    result = r2.UploadManager.create(tmp_path)
    assert result is not None
    return result


def latest(client: MemoryS3, uploader: r2.UploadManager) -> dict[str, Any]:
    return json.loads(client.objects[f"{uploader.run_prefix}/latest.json"][0])


@pytest.mark.parametrize(
    "value",
    [
        "https://example.org/bucket/file",
        "s3://user:secret@bucket/file",
        "s3://bucket/../file",
        "s3://bucket/file?token=secret",
        "s3://bucket/file#fragment",
        "s3://bucket/",
        "s3://bucket",
    ],
)
def test_s3_uri_rejects_ambiguous_input(value: str) -> None:
    with pytest.raises(ValueError) as error:
        r2.parse_s3_uri(value)
    assert "secret" not in str(error.value)


def test_s3_uri_preserves_literal_key() -> None:
    assert r2.parse_s3_uri("s3://decentralized-llm/tuning/specs/a file.yaml") == (
        "decentralized-llm",
        "tuning/specs/a file.yaml",
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "http://account.r2.cloudflarestorage.com",
        "https://account.r2.cloudflarestorage.com/bucket",
        "https://secret:credential@example.org",
        "https://example.org?secret=credential",
    ],
)
def test_client_rejects_invalid_endpoint_before_credentials(endpoint: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2_ENDPOINT_URL", endpoint)
    with pytest.raises(ValueError, match="account endpoint"):
        r2.client_from_environment()


def test_client_requires_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com")
    monkeypatch.setenv("AWS_PROFILE", "some-host-profile")
    with pytest.raises(ValueError, match="AWS_ACCESS_KEY_ID"):
        r2.client_from_environment()


def test_client_passes_only_explicit_credentials_and_r2_options(monkeypatch: pytest.MonkeyPatch) -> None:
    import boto3

    calls = []
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com/")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "temporary")
    monkeypatch.setattr(boto3.Session, "client", lambda *args, **kwargs: calls.append((args, kwargs)))
    r2.client_from_environment()
    options = calls[0][1]
    assert options["region_name"] == "auto"
    assert options["endpoint_url"] == "https://account.r2.cloudflarestorage.com"
    assert options["aws_access_key_id"] == "access"
    assert options["aws_secret_access_key"] == "secret"
    assert options["aws_session_token"] == "temporary"
    assert options["config"].retries["total_max_attempts"] == 3
    assert options["config"].request_checksum_calculation == "when_required"


def test_client_ignores_host_aws_profiles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_PROFILE", "nonexistent-profile")
    invalid = tmp_path / "invalid-aws-config"
    invalid.write_text("this is not a valid AWS configuration")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(invalid))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(invalid))
    client = r2.client_from_environment()
    assert client.meta.endpoint_url == "https://account.r2.cloudflarestorage.com"
    client.close()


@pytest.mark.parametrize(
    "payload,content_length,message",
    [
        (b"   ", 3, "empty"),
        (b"123456", 6, "limit"),
        (b"123456", 0, "limit"),
    ],
)
def test_spec_download_is_bounded_and_closes_body(
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
    content_length: int,
    message: str,
) -> None:
    body = io.BytesIO(payload)

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            return {"Body": body, "ContentLength": content_length}

    monkeypatch.setattr(r2, "client_from_environment", lambda: Client())
    with pytest.raises(ValueError, match=message):
        r2.download_spec("s3://bucket/spec.yaml", 5)
    assert body.closed


@pytest.mark.parametrize("exception_type", [RuntimeError, ValueError])
def test_spec_retries_transport_errors_without_disclosing_credentials(
    monkeypatch: pytest.MonkeyPatch, exception_type: type[Exception]
) -> None:
    calls = []
    sleeps = []

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            raise exception_type("secret-key and signed-url")

    monkeypatch.setattr(r2, "client_from_environment", lambda: Client())
    monkeypatch.setattr(r2.time, "sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="R2 specification download failed") as error:
        r2.download_spec("s3://bucket/spec.yaml", 5)
    assert len(calls) == 3
    assert sleeps == [1, 2]
    assert "secret-key" not in str(error.value)


def test_spec_download_returns_yaml_after_transient_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    body = io.BytesIO(b"name: tuning\n")

    class Client:
        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("connection reset")
            assert kwargs == {"Bucket": "bucket", "Key": "specs/tuning.yaml"}
            return {"Body": body}

    monkeypatch.setattr(r2, "client_from_environment", lambda: Client())
    monkeypatch.setattr(r2.time, "sleep", lambda _: None)
    assert r2.download_spec("s3://bucket/specs/tuning.yaml", 100) == b"name: tuning\n"
    assert body.closed


def test_disabled_uploads_do_not_require_credentials(tmp_path: Path) -> None:
    assert r2.UploadManager.create(tmp_path) is None
    assert not (tmp_path / "r2.json").exists()


def test_destination_is_frozen_without_credentials_and_reused(
    tmp_path: Path,
    storage: MemoryS3,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "SECRET-ACCESS")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET-KEY")
    first = manager(tmp_path)
    saved = (tmp_path / "r2.json").read_text()
    assert "SECRET" not in saved
    monkeypatch.delenv("TUNING_RESULTS_URI")
    monkeypatch.delenv("R2_ENDPOINT_URL")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ROTATED-SECRET")
    second = manager(tmp_path)
    assert second.run_prefix == first.run_prefix
    assert second.endpoint == first.endpoint


@pytest.mark.parametrize(
    "name,value",
    [
        ("TUNING_RESULTS_URI", "s3://different-bucket/tuning"),
        ("R2_ENDPOINT_URL", "https://another.r2.cloudflarestorage.com"),
    ],
)
def test_restart_rejects_destination_changes(
    tmp_path: Path,
    storage: MemoryS3,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
) -> None:
    manager(tmp_path)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="frozen destination"):
        manager(tmp_path)


@pytest.mark.parametrize("interval", ["0", "-1", "nan", "inf", "invalid"])
def test_invalid_upload_intervals_fail_before_freezing(
    tmp_path: Path,
    storage: MemoryS3,
    monkeypatch: pytest.MonkeyPatch,
    interval: str,
) -> None:
    monkeypatch.setenv("TUNING_UPLOAD_INTERVAL_SECONDS", interval)
    with pytest.raises(ValueError, match="positive finite"):
        manager(tmp_path)
    assert not (tmp_path / "r2.json").exists()


def test_new_work_directories_get_distinct_run_prefixes(tmp_path: Path, storage: MemoryS3) -> None:
    assert manager(tmp_path / "one").run_prefix != manager(tmp_path / "two").run_prefix


def test_s3_spec_automatically_groups_separate_runs(
    tmp_path: Path, storage: MemoryS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TUNING_RESULTS_URI")
    monkeypatch.setenv("TUNING_SPEC_URL", "s3://decentralized-llm/tuning/experiment/spec.yaml")
    first = manager(tmp_path / "one")
    second = manager(tmp_path / "two")
    assert first.run_prefix.startswith("tuning/experiment/runs/")
    assert second.run_prefix.startswith("tuning/experiment/runs/")
    assert first.run_prefix != second.run_prefix
    # The saved location remains authoritative even if the URL changes or disappears.
    monkeypatch.setenv("TUNING_SPEC_URL", "s3://different-bucket/another/spec.yaml")
    assert manager(tmp_path / "one").run_prefix == first.run_prefix
    monkeypatch.delenv("TUNING_SPEC_URL")
    assert manager(tmp_path / "one").run_prefix == first.run_prefix


def test_explicit_destination_overrides_spec_folder(
    tmp_path: Path, storage: MemoryS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TUNING_SPEC_URL", "s3://decentralized-llm/tuning/experiment/spec.yaml")
    uploader = manager(tmp_path)
    assert uploader.run_prefix.startswith("tuning/")
    assert not uploader.run_prefix.startswith("tuning/experiment/")


def test_https_spec_does_not_guess_an_upload_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNING_SPEC_URL", "https://example.org/spec.yaml")
    assert r2.UploadManager.create(tmp_path) is None


@pytest.mark.parametrize("existing", ["inputs/spec.yaml", "study/state.json"])
def test_existing_study_without_uploads_is_not_relocated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    write(tmp_path / existing)
    monkeypatch.setenv("TUNING_SPEC_URL", "s3://decentralized-llm/tuning/changed/spec.yaml")
    assert r2.UploadManager.create(tmp_path) is None


def test_bucket_root_spec_groups_runs_under_bucket() -> None:
    assert r2.results_uri_for_spec("s3://decentralized-llm/spec.yaml") == "s3://decentralized-llm/runs"


@pytest.mark.parametrize("override,interval", [(None, 900.0), ("37.5", 37.5)])
def test_periodic_interval_with_controlled_clock_and_immediate_final_uploads(
    tmp_path: Path, storage: MemoryS3, monkeypatch: pytest.MonkeyPatch, override: str | None, interval: float
) -> None:
    if override is not None:
        monkeypatch.setenv("TUNING_UPLOAD_INTERVAL_SECONDS", override)
    uploader = manager(tmp_path)
    calls = []

    class Clock:
        now = 0.0
        stopped = False

        def is_set(self) -> bool:
            return self.stopped

        def wait(self, seconds: float) -> None:
            assert seconds == interval
            self.now += seconds
            self.stopped = self.now >= 2 * interval

        def set(self) -> None:
            self.stopped = True

    clock = Clock()
    monkeypatch.setattr(uploader, "_stop", clock)

    def snapshot(*, final: bool = False) -> bool:
        calls.append((clock.now, final))
        return True

    monkeypatch.setattr(uploader, "snapshot", snapshot)
    uploader._periodic()
    assert uploader.finish()
    assert calls == [(0.0, False), (interval, False), (2 * interval, True)]


def test_snapshot_collects_results_and_source_without_data_caches_or_secrets(tmp_path: Path, storage: MemoryS3) -> None:
    included = [
        "startup.json",
        "startup.log",
        "inputs/spec.yaml",
        "study/report.md",
        "study/report.json",
        "study/winner.yaml",
        "study/heatmaps/lr.svg",
        "study/trials/a/metrics.jsonl",
        "study/trials/data/candidate/attempt-001/run/metrics.jsonl",
        "study/trials/cache/candidate/attempt-001/run/metrics.jsonl",
        "study/trials/checkpoints/candidate/attempt-001/run/result.json",
        "study/snapshot/src/decentralized_llm/data/cache.py",
        "study/snapshot/uv.lock",
    ]
    excluded = [
        "data/train.bin",
        "cache/compiler.so",
        "tmp/temp",
        "unrelated.txt",
        "study/.study.lock",
        "study/report.json.tmp",
        "study/checkpoints/model.pt",
        "study/.env",
        "study/.env.production",
        "study/r2.env",
        "study/.aws/credentials",
        "study/private.key",
        "study/secrets.json",
        "study/data/cache.json",
        "study/snapshot/src/decentralized_llm/data/__pycache__/cache.pyc",
    ]
    for name in included + excluded:
        write(tmp_path / name)
    write(tmp_path / "startup.json", b'{"status": "complete"}')
    outside = tmp_path / "private"
    write(outside / "credentials.txt", b"DO-NOT-UPLOAD")
    (tmp_path / "study/leaked-directory").symlink_to(outside, target_is_directory=True)
    (tmp_path / "study/leaked-file").symlink_to(outside / "credentials.txt")
    uploader = manager(tmp_path)
    assert uploader.finish()
    manifest = latest(storage, uploader)
    assert set(manifest["files"]) == set(included)
    assert manifest["tuning_status"] == "complete"
    assert manifest["final"] is True
    assert {path.name for path in (tmp_path / "tmp").iterdir()} == {"temp"}
    assert "DO-NOT-UPLOAD" not in repr(storage.objects)
    status = json.loads((tmp_path / "uploads.json").read_text())
    assert status["status"] == "complete"
    assert status["run_uri"] == f"s3://decentralized-llm/{uploader.run_prefix}"


def test_snapshots_reuse_content_and_keep_old_manifest_immutable(tmp_path: Path, storage: MemoryS3) -> None:
    write(tmp_path / "study/report.md", b"first report")
    write(tmp_path / "study/unchanged.json", b"unchanged")
    uploader = manager(tmp_path)
    assert uploader.snapshot()
    original = latest(storage, uploader)
    before_objects = [key for key in storage.puts if "/objects/" in key]
    write(tmp_path / "study/report.md", b"new report")
    assert uploader.snapshot()
    after_objects = [key for key in storage.puts if "/objects/" in key]
    assert len(after_objects) == len(before_objects) + 1
    assert json.loads(storage.objects[original["snapshot_key"]][0]) == original
    assert storage.objects[original["files"]["study/report.md"]["key"]][0] == b"first report"
    restarted = manager(tmp_path)
    assert restarted.finish()
    assert [key for key in storage.puts if "/objects/" in key] == after_objects


def test_final_snapshot_rechecks_and_repairs_deleted_remote_objects(tmp_path: Path, storage: MemoryS3) -> None:
    write(tmp_path / "study/report.md", b"report")
    uploader = manager(tmp_path)
    assert uploader.snapshot()
    key = latest(storage, uploader)["files"]["study/report.md"]["key"]
    del storage.objects[key]
    assert uploader.finish()
    assert storage.objects[key][0] == b"report"
    assert storage.puts.count(key) == 2


def test_failed_upload_keeps_last_manifest_and_reports_safe_error(tmp_path: Path, storage: MemoryS3) -> None:
    write(tmp_path / "study/report.md", b"report")
    uploader = manager(tmp_path)
    assert uploader.snapshot()
    previous = latest(storage, uploader)
    write(tmp_path / "study/report.md", b"changed")
    storage.fail_put = "/objects/"
    assert not uploader.finish()
    assert latest(storage, uploader) == previous
    status = (tmp_path / "uploads.json").read_text()
    assert json.loads(status)["status"] == "failed"
    assert "SECRET" not in status
    storage.fail_put = None
    assert manager(tmp_path).finish()
    assert latest(storage, uploader)["files"]["study/report.md"] != previous["files"]["study/report.md"]


def test_head_verification_failure_prevents_manifest_publication(tmp_path: Path, storage: MemoryS3) -> None:
    payload = b"report"
    write(tmp_path / "study/report.md", payload)
    uploader = manager(tmp_path)
    key = f"{uploader.run_prefix}/objects/{hashlib.sha256(payload).hexdigest()}"
    storage.corrupt_head = key
    assert not uploader.finish()
    assert f"{uploader.run_prefix}/latest.json" not in storage.objects


def test_periodic_thread_retries_failure_and_finalizes(tmp_path: Path, storage: MemoryS3) -> None:
    write(tmp_path / "study/report.md", b"report")
    uploader = manager(tmp_path)
    uploader.interval = 0.01
    uploaded = threading.Event()
    original = uploader.snapshot
    calls = []

    def snapshot(*, final: bool = False) -> bool:
        calls.append(final)
        if len(calls) == 1:
            return False
        success = original(final=final)
        uploaded.set()
        return success

    uploader.snapshot = snapshot
    uploader.start()
    try:
        assert uploaded.wait(3)
    finally:
        assert uploader.finish()
    assert len(calls) >= 3
    assert calls[-1] is True
    assert latest(storage, uploader)["final"] is True


def test_safe_open_rejects_symlink_replacement_at_any_level(tmp_path: Path) -> None:
    write(tmp_path / "private/secret", b"private")
    (tmp_path / "study").symlink_to(tmp_path / "private", target_is_directory=True)
    with pytest.raises(OSError):
        r2._open_artifact(tmp_path, Path("study/secret"))


def test_snapshot_captures_initial_log_length_during_appends(
    tmp_path: Path,
    storage: MemoryS3,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "startup.log"
    write(path, b"first\n")
    original_fstat = os.fstat
    appended = False
    calls = 0

    def fstat(descriptor: int) -> os.stat_result:
        nonlocal appended, calls
        result = original_fstat(descriptor)
        if result.st_ino == path.stat().st_ino and not appended:
            # _open_artifact checks regularity first; append after its caller captures the initial size.
            calls += 1
            if calls == 2:
                with path.open("ab") as output:
                    output.write(b"appended\n")
                appended = True
        return result

    monkeypatch.setattr(r2.os, "fstat", fstat)
    uploader = manager(tmp_path)
    assert uploader.finish()
    entry = latest(storage, uploader)["files"]["startup.log"]
    assert storage.objects[entry["key"]][0] == b"first\n"
    assert path.read_bytes() == b"first\nappended\n"


@pytest.mark.parametrize("fail", [False, True])
def test_cancelled_periodic_snapshot_does_not_publish_over_final_interruption(
    tmp_path: Path, storage: MemoryS3, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    write(tmp_path / "study/report.md", b"report")
    uploader = manager(tmp_path)
    original_upload = uploader._upload_file

    def upload(relative: Path) -> dict[str, Any]:
        entry = original_upload(relative)
        uploader._stop.set()
        write(tmp_path / "uploads.json", b'{"status":"interrupted"}')
        if fail:
            raise OSError("a transfer was interrupted")
        return entry

    monkeypatch.setattr(uploader, "_upload_file", upload)
    assert not uploader.snapshot()
    assert f"{uploader.run_prefix}/latest.json" not in storage.objects
    assert json.loads((tmp_path / "uploads.json").read_text())["status"] == "interrupted"
