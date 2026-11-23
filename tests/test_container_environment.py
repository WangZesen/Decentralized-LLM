"""Container and SSH environment restoration without exposing secrets or changing host runs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from decentralized_llm.launch import bootstrap


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for key in bootstrap.VARIABLES:
        monkeypatch.delenv(key, raising=False)
    paths = {
        "IMAGE_MARKER": tmp_path / "marker",
        "CAPTURED_ENVIRONMENT": tmp_path / "private/environment.json",
        "PROCESS_ENVIRONMENT": tmp_path / "process-environ",
        "SYSTEM_ENVIRONMENT": tmp_path / "system-environment",
        "PRIVATE_ENVIRONMENT": tmp_path / "tuning.env",
    }
    for key, path in paths.items():
        monkeypatch.setattr(bootstrap, key, path)
    paths["IMAGE_MARKER"].touch()
    return tmp_path


def test_host_commands_do_not_import_process_or_system_environment(environment: Path) -> None:
    bootstrap.IMAGE_MARKER.unlink()
    bootstrap.SYSTEM_ENVIRONMENT.write_text("AWS_SECRET_ACCESS_KEY=should-not-be-loaded\n")
    assert bootstrap.environment_defaults() == {}
    bootstrap.restore_environment()
    assert "AWS_SECRET_ACCESS_KEY" not in os.environ


def test_ssh_recovers_settings_but_preserves_explicit_overrides_and_empty_gpu_mask(
    environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bootstrap.SYSTEM_ENVIRONMENT.write_text("TUNING_WORK_DIR=/workspace/system\n")
    bootstrap.PROCESS_ENVIRONMENT.write_bytes(
        b"TUNING_SPEC_URL=s3://bucket/tuning/spec.yaml\0AWS_SECRET_ACCESS_KEY=fixture-secret\0"
        b"CUDA_VISIBLE_DEVICES=GPU-fixture\0TUNING_WORK_DIR=/workspace/process\0UNRELATED_TOKEN=excluded\0"
    )
    monkeypatch.setenv("TUNING_WORK_DIR", "/workspace/current")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    bootstrap.restore_environment()
    assert os.environ["TUNING_SPEC_URL"] == "s3://bucket/tuning/spec.yaml"
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "fixture-secret"
    assert os.environ["TUNING_WORK_DIR"] == "/workspace/current"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert "UNRELATED_TOKEN" not in os.environ


def test_capture_is_private_and_corrections_survive_sanitized_sessions(
    environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bootstrap.PROCESS_ENVIRONMENT.write_bytes(b"AWS_SECRET_ACCESS_KEY=original\0")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "corrected")
    monkeypatch.setenv("TUNING_WORK_DIR", "/workspace/new-study")
    monkeypatch.setenv("UNRELATED_TOKEN", "excluded")
    bootstrap.capture_environment()
    path = bootstrap.CAPTURED_ENVIRONMENT
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert json.loads(path.read_text()) == {
        "AWS_SECRET_ACCESS_KEY": "corrected",
        "TUNING_WORK_DIR": "/workspace/new-study",
    }
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
    monkeypatch.delenv("TUNING_WORK_DIR")
    bootstrap.restore_environment()
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "corrected"
    assert os.environ["TUNING_WORK_DIR"] == "/workspace/new-study"


def test_private_file_overrides_fallbacks_but_not_current_process(
    environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bootstrap.PROCESS_ENVIRONMENT.write_bytes(b"AWS_SECRET_ACCESS_KEY=original\0")
    bootstrap.PRIVATE_ENVIRONMENT.write_text(
        "export AWS_SECRET_ACCESS_KEY='private-file'\nTUNING_WORK_DIR=/workspace/private\n"
    )
    bootstrap.PRIVATE_ENVIRONMENT.chmod(0o600)
    monkeypatch.setenv("TUNING_WORK_DIR", "/workspace/explicit")
    bootstrap.restore_environment()
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "private-file"
    assert os.environ["TUNING_WORK_DIR"] == "/workspace/explicit"


def test_shell_hook_quotes_values_without_executing_them(
    environment: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = environment / "injection-was-executed"
    payload = f"$(touch {marker}); 'quoted'\nnext line"
    monkeypatch.setenv("HF_TOKEN", payload)
    bootstrap.capture_environment()
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(sys, "argv", ["bootstrap", "shell"])
    bootstrap.main()
    script = capsys.readouterr().out
    result = subprocess.run(
        ["/bin/sh", "-c", script + '\nprintf "%s" "$HF_TOKEN"'],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == payload
    assert not marker.exists()


@pytest.mark.parametrize("mode", [0o644, 0o660])
def test_private_file_requires_private_permissions(environment: Path, mode: int) -> None:
    bootstrap.PRIVATE_ENVIRONMENT.write_text("AWS_SECRET_ACCESS_KEY=secret\n")
    bootstrap.PRIVATE_ENVIRONMENT.chmod(mode)
    with pytest.raises(ValueError, match="mode 600") as error:
        bootstrap.environment_defaults()
    assert "secret" not in str(error.value)


def test_missing_explicit_file_reports_configuration_error(environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNING_ENV_FILE", str(environment / "missing"))
    with pytest.raises(ValueError, match="does not exist"):
        bootstrap.environment_defaults()


def test_unset_gpu_mask_stays_unset(environment: Path) -> None:
    bootstrap.PROCESS_ENVIRONMENT.write_bytes(b"NVIDIA_VISIBLE_DEVICES=GPU-assigned\0")
    bootstrap.restore_environment()
    assert os.environ["NVIDIA_VISIBLE_DEVICES"] == "GPU-assigned"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_invalid_quoted_file_value_is_redacted(environment: Path) -> None:
    bootstrap.PRIVATE_ENVIRONMENT.write_text("AWS_SECRET_ACCESS_KEY='secret-with-unclosed-quote\n")
    bootstrap.PRIVATE_ENVIRONMENT.chmod(0o600)
    with pytest.raises(ValueError) as error:
        bootstrap.environment_defaults()
    assert "secret-with-unclosed-quote" not in str(error.value)
