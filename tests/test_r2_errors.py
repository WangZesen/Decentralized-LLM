"""Expose actionable R2 failures while keeping request messages and credentials private."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from decentralized_llm.launch import r2


def denied(code: str = "Unauthorized", status: object = 401) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": "SECRET-IN-MESSAGE"},
            "ResponseMetadata": {"HTTPStatusCode": status, "HTTPHeaders": {"Authorization": "SECRET-IN-HEADER"}},
        },
        "GetObject",
    )


@pytest.mark.parametrize("code", ["Unauthorized", "AccessDenied", "SignatureDoesNotMatch", "NoSuchKey"])
def test_recognized_error_codes_are_actionable_without_request_details(code: str) -> None:
    details = r2.safe_error_details(denied(code))
    assert "HTTP 401" in details and code in details
    assert "SECRET" not in details


def test_unrecognized_response_fields_and_network_messages_are_redacted() -> None:
    assert "SECRET" not in r2.safe_error_details(denied("SECRET-CODE", "SECRET-STATUS"))
    assert r2.safe_error_details(EndpointConnectionError(endpoint_url="https://SECRET-URL")) == (
        "EndpointConnectionError"
    )


def test_download_reports_last_http_error_without_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(**kwargs: object) -> None:
        raise denied()

    monkeypatch.setattr(r2, "client_from_environment", lambda: SimpleNamespace(get_object=reject))
    monkeypatch.setattr(r2.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="HTTP 401; Unauthorized") as error:
        r2.download_spec("s3://test-bucket/spec.yaml", 1024)
    assert "SECRET" not in str(error.value)


def test_upload_status_records_safe_error_details(tmp_path: Path) -> None:
    def reject(**kwargs: object) -> None:
        raise denied()

    uploader = r2.UploadManager(
        tmp_path,
        {"bucket": "test-bucket", "run_prefix": "tuning/run", "endpoint": "https://fixture.r2.cloudflarestorage.com"},
        SimpleNamespace(put_object=reject),
        900,
    )
    assert not uploader.snapshot()
    status = json.loads((tmp_path / "uploads.json").read_text())
    assert "HTTP 401; Unauthorized" in status["error"]
    assert "SECRET" not in json.dumps(status)
