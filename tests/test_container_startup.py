"""Container startup preserves experiment inputs and controller restart semantics."""

import io
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import URLError

import pytest
import torch
import yaml

from decentralized_llm import config as config_module
from decentralized_llm.config import Config, save_config
from decentralized_llm.data.cache import fingerprint
from decentralized_llm.launch import container
from decentralized_llm.launch.container import check_cuda as check_container_cuda
from decentralized_llm.tuning.spec import read_spec
from tests.conftest import make_cache


@pytest.fixture(autouse=True)
def isolated_startup_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container, "check_cuda", lambda: None)
    monkeypatch.setattr(container, "PACKAGED_CACHE_DIR", tmp_path / "image-token-cache")
    monkeypatch.delenv("TUNING_CACHE_DIR", raising=False)
    for name in (
        "R2_ENDPOINT_URL",
        "TUNING_RESULTS_URI",
        "TUNING_UPLOAD_INTERVAL_SECONDS",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def bundled_configs(tiny_config: Config, tmp_path: Path) -> Path:
    root = tmp_path / "bundle/configs"
    (root / "tunings").mkdir(parents=True)
    raw = tiny_config.model_dump(mode="json")
    raw["training"]["checkpoint_policy"] = "none"
    raw["runtime"]["training_backend"] = "packed"
    raw["runtime"]["execution_backend"] = "native"
    raw["distributed"]["gpus_per_node"] = 2
    raw["launcher"] = {"kind": "slurm", "partition": "example"}
    save_config(Config.model_validate(raw), root / "base.yaml")
    return root


@pytest.fixture
def specification() -> dict[str, Any]:
    return {
        "base": {"configs": ["../base.yaml"], "overrides": {"optimizer.beta1": 0.85}},
        "seed_start": 12,
        "screening_seeds": 1,
        "phases": [{"name": "lr", "search": {"optimizer.lr": [0.001, 0.002]}, "top_k": 1}],
        "confirmation": {"seeds": 1},
        "controller": {"max_jobs": 2, "poll_seconds": 0.001},
    }


@pytest.fixture
def work_dir(tmp_path: Path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    return path


def freeze(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, bundled_configs: Path, specification: dict[str, Any]
) -> Path:
    monkeypatch.setattr(container, "download_spec", lambda _: yaml.safe_dump(specification).encode())
    return container.freeze_inputs(work_dir, "https://example.org/sweep.yaml", config_root=bundled_configs)


def unexpected(*args: Any, **kwargs: Any) -> Any:
    pytest.fail("startup unexpectedly downloaded, prepared, or launched work")


class Response(io.BytesIO):
    def __init__(self, content: bytes, url: str = "https://example.org/spec.yaml") -> None:
        super().__init__(content)
        self.url = url

    def geturl(self) -> str:
        return self.url


@pytest.mark.parametrize("url", ["", "http://example.org/spec.yaml", "file:///tmp/spec.yaml"])
def test_spec_download_requires_https_before_network_access(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setattr(container, "urlopen", unexpected)
    with pytest.raises(ValueError, match="HTTPS|https"):
        container.download_spec(url)


def test_spec_download_uses_timeout_and_bounded_retries_without_credentials_in_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[float] = []

    def urlopen(request: Any, *, timeout: float) -> Response:
        calls.append(timeout)
        raise URLError("https://example.org/spec.yaml?signature=SECRET")

    monkeypatch.setattr(container, "urlopen", urlopen)
    monkeypatch.setattr(container.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError) as error:
        container.download_spec("https://example.org/spec.yaml?signature=SECRET")
    assert calls == [30, 30, 30]
    assert "SECRET" not in str(error.value)


def test_spec_download_recovers_after_transient_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def urlopen(request: Any, *, timeout: float) -> Response:
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("transient timeout")
        return Response(b"base: {}\n")

    monkeypatch.setattr(container, "urlopen", urlopen)
    monkeypatch.setattr(container.time, "sleep", lambda _: None)
    assert container.download_spec("https://example.org/spec.yaml") == b"base: {}\n"
    assert len(calls) == 2


def test_spec_download_rejects_oversize_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(container, "urlopen", lambda *args, **kwargs: Response(b"x" * (container.MAX_SPEC_BYTES + 1)))
    monkeypatch.setattr(container.time, "sleep", lambda _: None)
    with pytest.raises((ValueError, RuntimeError), match="large|limit|MiB|bytes"):
        container.download_spec("https://example.org/spec.yaml")


def test_spec_download_rejects_https_redirect_downgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        container, "urlopen", lambda *args, **kwargs: Response(b"base: {}", "http://example.org/spec.yaml")
    )
    monkeypatch.setattr(container.time, "sleep", lambda _: None)
    with pytest.raises((ValueError, RuntimeError)):
        container.download_spec("https://example.org/spec.yaml")


@pytest.mark.parametrize("document", [b"[unterminated", b"- a\n- sequence\n", b"base: {}\n"])
def test_invalid_spec_is_not_published(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, bundled_configs: Path, document: bytes
) -> None:
    monkeypatch.setattr(container, "download_spec", lambda _: document)
    with pytest.raises((ValueError, yaml.YAMLError)):
        container.freeze_inputs(work_dir, "https://example.org/spec.yaml", config_root=bundled_configs)
    assert not (work_dir / "inputs/spec.yaml").exists()


def test_corrected_spec_can_replace_invalid_original_until_inputs_are_frozen(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
) -> None:
    valid = yaml.safe_dump(specification).encode()
    documents = iter([b"[invalid yaml", valid])
    urls: list[str] = []

    def download(url: str) -> bytes:
        urls.append(url)
        return next(documents)

    monkeypatch.setattr(container, "download_spec", download)
    with pytest.raises(yaml.YAMLError):
        container.freeze_inputs(work_dir, "https://example.org/invalid.yaml", config_root=bundled_configs)
    assert not (work_dir / "inputs/spec.yaml").exists()
    frozen = container.freeze_inputs(work_dir, "https://example.org/corrected.yaml", config_root=bundled_configs)
    assert (work_dir / "inputs/original.yaml").read_bytes() == valid
    assert read_spec(frozen)[1].optimizer.beta1 == specification["base"]["overrides"]["optimizer.beta1"]
    assert urls == ["https://example.org/invalid.yaml", "https://example.org/corrected.yaml"]
    monkeypatch.setattr(container, "download_spec", unexpected)
    assert container.freeze_inputs(work_dir, "https://example.org/changed.yaml", config_root=bundled_configs) == frozen


def test_frozen_inputs_preserve_recipe_and_rebase_container_paths(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
) -> None:
    original = yaml.safe_dump(specification).encode()
    path = freeze(monkeypatch, work_dir, bundled_configs, specification)
    spec, base = read_spec(path)
    assert (work_dir / "inputs/original.yaml").read_bytes() == original
    assert path == work_dir / "inputs/spec.yaml"
    assert base.launcher.kind == "local"
    assert base.runtime.device == "cuda"
    assert base.runtime.training_backend == "packed"
    assert base.runtime.execution_backend == "native"
    assert base.distributed.gpus_per_node == 2
    assert base.training.batch_tokens == 24
    assert base.training.tokens_per_parameters == 0.2
    assert base.training.checkpoint_policy == "none"
    assert base.optimizer.beta1 == 0.85
    assert base.data.prepare_validation_tokens is None
    assert base.data.cache_dir == work_dir / "data/c4"
    assert base.runtime.compile_cache_dir == work_dir / "cache/compile"
    assert base.runtime.output_dir.is_relative_to(work_dir)
    assert spec.phases[0].search == specification["phases"][0]["search"]
    assert spec.seed_start == 12
    assert spec.controller.local_gpus is None
    # Once published, editing a bundled config cannot change the saved experiment.
    (bundled_configs / "base.yaml").write_text("optimizer: {beta1: 0.1}\n")
    assert read_spec(path)[1] == base


@pytest.mark.parametrize("cache_path", ["relative-cache", "/missing/prepared-cache"])
def test_packaged_cache_requires_an_existing_absolute_directory_before_downloading(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, bundled_configs: Path, cache_path: str
) -> None:
    monkeypatch.setenv("TUNING_CACHE_DIR", cache_path)
    monkeypatch.setattr(container, "download_spec", unexpected)
    with pytest.raises(ValueError, match="TUNING_CACHE_DIR.*absolute.*existing"):
        container.freeze_inputs(work_dir, "https://example.org/spec.yaml", config_root=bundled_configs)
    assert not (work_dir / "inputs/spec.yaml").exists()


def test_read_only_packaged_cache_is_used_in_place_and_frozen_across_env_changes(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
    tiny_config: Config,
) -> None:
    cache = make_cache(work_dir.parent / "packaged-cache", tiny_config, tokens=4097)
    files = list(cache.directory.iterdir())
    before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in files}
    monkeypatch.setenv("TUNING_CACHE_DIR", str(cache.directory))
    frozen = freeze(monkeypatch, work_dir, bundled_configs, specification)
    base = read_spec(frozen)[1]
    assert base.data.cache_dir == cache.directory
    assert json.loads((work_dir / "inputs/cache.json").read_text()) == {"source": "prepackaged"}
    monkeypatch.setenv("TUNING_CACHE_DIR", "/missing/replacement-cache")
    monkeypatch.setattr(container, "download_spec", unexpected)
    monkeypatch.setattr(container, "prepare", unexpected)
    calls: list[str] = []

    def execute(action: str, directory: Path, spec_path: Path, **kwargs: Any) -> dict[str, str]:
        calls.append(action)
        assert read_spec(spec_path)[1] == base
        return {"status": "complete"}

    monkeypatch.setattr(container, "execute", execute)
    for path in files:
        path.chmod(0o444)
    cache.directory.chmod(0o555)
    try:
        assert container.run(work_dir) == 0
    finally:
        cache.directory.chmod(0o755)
        for path in files:
            path.chmod(0o644)
    assert calls == ["run"]
    assert not (work_dir / "data/c4").exists()
    assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in files} == before
    assert set(cache.directory.iterdir()) == set(files)


@pytest.mark.parametrize("choice", [None, "", "override"])
def test_packaged_cache_discovered_without_ssh_environment_and_explicit_choices_win(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
    choice: str | None,
) -> None:
    bundled = container.PACKAGED_CACHE_DIR
    bundled.mkdir()
    selected = work_dir.parent / "other-cache"
    selected.mkdir()
    if choice is not None:
        monkeypatch.setenv("TUNING_CACHE_DIR", str(selected) if choice else "")
    frozen = freeze(monkeypatch, work_dir, bundled_configs, specification)
    expected = bundled if choice is None else selected if choice else work_dir / "data/c4"
    assert read_spec(frozen)[1].data.cache_dir == expected
    assert container.use_packaged_cache(work_dir) is (choice != "")
    monkeypatch.setenv("TUNING_CACHE_DIR", str(selected))
    assert freeze(monkeypatch, work_dir, bundled_configs, specification) == frozen
    assert read_spec(frozen)[1].data.cache_dir == expected


@pytest.mark.parametrize("at_default_path", [False, True])
def test_missing_frozen_packaged_cache_never_falls_back_to_preparation(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
    at_default_path: bool,
) -> None:
    directory = work_dir / "data/c4" if at_default_path else work_dir.parent / "packaged-cache"
    directory.mkdir(parents=True)
    monkeypatch.setenv("TUNING_CACHE_DIR", str(directory))
    frozen = freeze(monkeypatch, work_dir, bundled_configs, specification)
    directory.rmdir()
    monkeypatch.delenv("TUNING_CACHE_DIR")
    monkeypatch.setattr(container, "download_spec", unexpected)
    monkeypatch.setattr(container, "prepare", unexpected)
    monkeypatch.setattr(container, "execute", unexpected)
    assert container.run(work_dir) == 1
    assert frozen.exists()
    assert not directory.exists()
    assert "prepackaged cache is missing" in json.loads((work_dir / "startup.json").read_text())["reason"]


@pytest.mark.parametrize("problem", ["manifest", "checksum", "tokenizer", "revision", "capacity", "validation"])
def test_bad_packaged_cache_fails_without_preparing_or_launching(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
    tiny_config: Config,
    problem: str,
) -> None:
    cache = make_cache(work_dir.parent / "packaged-cache", tiny_config, tokens=5 if problem == "capacity" else 4097)
    manifest_path = cache.directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if problem == "manifest":
        manifest_path.write_text("{}")
    elif problem == "checksum":
        shard = cache.paths["train"][0]
        shard.write_bytes(b"\x00" * shard.stat().st_size)
    else:
        if problem == "tokenizer":
            manifest["tokenizer"] = "different/tokenizer"
        elif problem == "revision":
            specification["base"]["overrides"]["data.revision"] = "c" * 40
        elif problem == "validation":
            manifest["validation_complete"] = False
        manifest["identity"] = fingerprint({key: value for key, value in manifest.items() if key != "identity"})
        manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("TUNING_CACHE_DIR", str(cache.directory))
    freeze(monkeypatch, work_dir, bundled_configs, specification)
    before = {p.name: p.read_bytes() for p in cache.directory.iterdir()}
    monkeypatch.setattr(container, "download_spec", unexpected)
    monkeypatch.setattr(container, "prepare", unexpected)
    monkeypatch.setattr(container, "execute", unexpected)
    assert container.run(work_dir) == 1
    assert not (work_dir / "data/c4").exists()
    assert {p.name: p.read_bytes() for p in cache.directory.iterdir()} == before
    assert json.loads((work_dir / "startup.json").read_text())["status"] == "failed"


def test_packaged_cache_explicit_preparation_budget_allows_multi_pass_training(
    tiny_config: Config, tmp_path: Path
) -> None:
    cache = make_cache(tmp_path / "packaged-cache", tiny_config, tokens=33)
    tiny_config.data.cache_dir = cache.directory
    tiny_config.data.prepare_train_tokens = 32
    # The training budget is larger, but an explicitly bounded cache may be reused.
    container.verify_packaged_cache(tiny_config)
    tiny_config.data.prepare_train_tokens = None
    with pytest.raises(ValueError, match="training cache is too small"):
        container.verify_packaged_cache(tiny_config)


def test_packaged_cache_checks_bounded_validation_capacity(tiny_config: Config, tmp_path: Path) -> None:
    cache = make_cache(tmp_path / "packaged-cache", tiny_config, tokens=4097)
    tiny_config.data.cache_dir = cache.directory
    tiny_config.data.prepare_validation_tokens = cache.manifest["splits"]["validation"]["tokens"] + 1
    with pytest.raises(ValueError, match="validation cache is too small"):
        container.verify_packaged_cache(tiny_config)


@pytest.mark.parametrize("reference", ["../../outside.yaml", "/etc/passwd", "https://example.org/base.yaml"])
def test_external_or_escaping_config_reference_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
    reference: str,
) -> None:
    specification["base"]["configs"] = [reference]
    with pytest.raises((ValueError, FileNotFoundError)):
        freeze(monkeypatch, work_dir, bundled_configs, specification)
    assert not (work_dir / "inputs/spec.yaml").exists()


def test_bundled_symlink_cannot_escape_config_root(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
) -> None:
    outside = bundled_configs.parent / "outside.yaml"
    outside.write_text("training: {checkpoint_policy: none}\n")
    (bundled_configs / "linked.yaml").symlink_to(outside)
    specification["base"]["configs"] = ["../linked.yaml"]
    with pytest.raises(ValueError):
        freeze(monkeypatch, work_dir, bundled_configs, specification)


@pytest.mark.parametrize("location", ["base", "search", "initial"])
def test_checkpoint_creation_is_rejected_in_every_phase(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
    location: str,
) -> None:
    if location == "base":
        specification["base"]["overrides"]["training.checkpoint_policy"] = "final"
    elif location == "search":
        specification["phases"][0]["search"]["training.checkpoint_policy"] = ["none", "final"]
    else:
        specification["phases"][0]["initial_values"] = {"training.checkpoint_policy": "final"}
        specification["phases"].append(
            {"name": "checkpoint", "search": {"training.checkpoint_policy": ["none"]}, "top_k": 1}
        )
    with pytest.raises(ValueError, match="checkpoint"):
        freeze(monkeypatch, work_dir, bundled_configs, specification)
    assert not (work_dir / "inputs/spec.yaml").exists()


def test_prepare_and_run_use_identical_frozen_base_without_local_defaults(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
) -> None:
    path = freeze(monkeypatch, work_dir, bundled_configs, specification)
    expected_spec, expected_base = read_spec(path)
    local_defaults = config_module.LOCAL_DEFAULTS_PATH
    local_defaults.parent.mkdir(parents=True, exist_ok=True)
    local_defaults.write_text("runtime: {execution_backend: gh200}\n")
    calls: list[str] = []

    def prepare(base: Config) -> None:
        calls.append("prepare")
        assert base == expected_base

    def execute(action: str, directory: Path, spec_path: Path | None = None, **kwargs: Any) -> dict:
        calls.append(action)
        assert action == "run"
        assert directory == work_dir / "study"
        assert spec_path == path
        assert spec_path is not None
        assert kwargs.get("use_local_defaults", False) is False
        actual_spec, actual_base = read_spec(spec_path, **kwargs)
        assert actual_base == expected_base
        assert actual_spec == expected_spec
        return {"status": "complete"}

    monkeypatch.setattr(container, "download_spec", unexpected)
    monkeypatch.setattr(container, "prepare", prepare)
    monkeypatch.setattr(container, "execute", execute)
    monkeypatch.delenv("TUNING_SPEC_URL", raising=False)
    assert container.run(work_dir) == 0
    assert calls == ["prepare", "run"]
    assert json.loads((work_dir / "startup.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("status", ["running", "interrupted"])
def test_restart_resumes_saved_study_without_refetch_or_preparation(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, status: str
) -> None:
    (work_dir / "study").mkdir()
    state = {"status": status, "sentinel": "keep retries and unresolved assignments"}
    (work_dir / "study/state.json").write_text(json.dumps(state))
    monkeypatch.setattr(container, "download_spec", unexpected)
    monkeypatch.setattr(container, "prepare", unexpected)
    monkeypatch.setattr(container, "freeze_inputs", unexpected)
    calls: list[tuple] = []

    def execute(action: str, directory: Path, *args: Any, **kwargs: Any) -> dict:
        calls.append((action, directory, args, kwargs))
        return {"status": "complete"}

    monkeypatch.setattr(container, "execute", execute)
    assert container.run(work_dir) == 0
    assert len(calls) == 1 and calls[0][:2] == ("resume", work_dir / "study")
    assert not calls[0][2]
    assert not calls[0][3].get("retry_unresolved")
    assert json.loads((work_dir / "study/state.json").read_text()) == state


@pytest.mark.parametrize(("status", "exit_code"), [("complete", 0), ("failed", 1)])
def test_terminal_study_is_left_for_inspection_without_relaunch(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, status: str, exit_code: int
) -> None:
    (work_dir / "study").mkdir()
    state = {"status": status, "reason": "existing reason", "trials": {"saved": {"attempts": [1, 2]}}}
    original = json.dumps(state)
    (work_dir / "study/state.json").write_text(original)
    for name in ("download_spec", "prepare", "execute", "freeze_inputs"):
        monkeypatch.setattr(container, name, unexpected)
    assert container.run(work_dir) == exit_code
    assert (work_dir / "study/state.json").read_text() == original
    assert json.loads((work_dir / "startup.json").read_text())["status"] == status


def test_failed_preparation_retries_frozen_inputs_without_url_drift(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
) -> None:
    path = freeze(monkeypatch, work_dir, bundled_configs, specification)
    frozen = path.read_bytes()
    calls: list[Config] = []

    def prepare(base: Config) -> None:
        calls.append(base)
        raise OSError("transient preparation failure")

    monkeypatch.setattr(container, "download_spec", unexpected)
    monkeypatch.setattr(container, "execute", unexpected)
    monkeypatch.setattr(container, "prepare", prepare)
    monkeypatch.setenv("TUNING_SPEC_URL", "https://example.org/changed.yaml")
    assert container.run(work_dir) == 1
    assert container.run(work_dir) == 1
    assert len(calls) == 2 and calls[0] == calls[1]
    assert path.read_bytes() == frozen
    assert json.loads((work_dir / "startup.json").read_text())["status"] == "failed"


def test_missing_spec_url_is_an_observable_startup_failure(monkeypatch: pytest.MonkeyPatch, work_dir: Path) -> None:
    monkeypatch.delenv("TUNING_SPEC_URL", raising=False)
    monkeypatch.setattr(container, "prepare", unexpected)
    monkeypatch.setattr(container, "execute", unexpected)
    assert container.run(work_dir) == 1
    status = json.loads((work_dir / "startup.json").read_text())
    assert status["status"] == "failed"
    assert "TUNING_SPEC_URL" in json.dumps(status)


def test_cuda_failure_stops_before_data_preparation(monkeypatch: pytest.MonkeyPatch, work_dir: Path) -> None:
    def check_cuda() -> None:
        raise RuntimeError("CUDA driver is incompatible")

    monkeypatch.setenv("TUNING_SPEC_URL", "https://example.org/spec.yaml")
    monkeypatch.setattr(container, "check_cuda", check_cuda)
    monkeypatch.setattr(container, "prepare", unexpected)
    monkeypatch.setattr(container, "execute", unexpected)
    assert container.run(work_dir) == 1
    status = json.loads((work_dir / "startup.json").read_text())
    assert status["status"] == "failed"
    assert "CUDA" in json.dumps(status)


def test_cuda_preflight_rejects_unavailable_gpu_before_driver_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(container.subprocess, "run", unexpected)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        check_container_cuda()


@pytest.mark.parametrize("drivers", ["579.1\n", "580.65.05\n", "580.65.06\n579.1\n", ""])
def test_cuda_preflight_rejects_old_or_missing_driver_versions(monkeypatch: pytest.MonkeyPatch, drivers: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(container.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=drivers))
    with pytest.raises(RuntimeError, match="580.65.06"):
        check_container_cuda()


@pytest.mark.parametrize("drivers", ["580.65.06\n", "595.91.07\n595.91.07\n"])
def test_cuda_preflight_accepts_minimum_and_newer_drivers(monkeypatch: pytest.MonkeyPatch, drivers: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(container.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=drivers))
    check_container_cuda()


@pytest.mark.parametrize("failure", ["missing", "timeout", "malformed"])
def test_cuda_preflight_reports_unverifiable_driver(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def query(*args: Any, **kwargs: Any) -> SimpleNamespace:
        if failure == "missing":
            raise FileNotFoundError("nvidia-smi")
        if failure == "timeout":
            raise subprocess.TimeoutExpired("nvidia-smi", kwargs["timeout"])
        return SimpleNamespace(stdout="malformed driver version\n")

    monkeypatch.setattr(container.subprocess, "run", query)
    with pytest.raises(RuntimeError, match="Cannot verify.*nvidia-smi"):
        check_container_cuda()


def test_duplicate_start_lock_is_exclusive_and_released(work_dir: Path) -> None:
    with container.startup_lock(work_dir) as first:
        assert first is not None
        with container.startup_lock(work_dir) as second:
            assert second is None
    with container.startup_lock(work_dir) as third:
        assert third is not None


def test_background_child_keeps_lock_after_launcher_closes_its_handle(work_dir: Path) -> None:
    with container.startup_lock(work_dir) as lock:
        assert lock is not None
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; print('ready', flush=True); sys.stdin.read(1)"],
            pass_fds=(lock.fileno(),),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    try:
        # Popen has inherited the locked file description even after the parent closes it.
        with container.startup_lock(work_dir) as duplicate:
            assert duplicate is None
        stdout, stderr = child.communicate("\n", timeout=10)
        assert child.returncode == 0, stderr
        assert stdout.strip() == "ready"
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)
    with container.startup_lock(work_dir) as available:
        assert available is not None


def test_background_launch_inherits_lock_and_detaches_without_running_inline(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path
) -> None:
    monkeypatch.setenv("TUNING_WORK_DIR", str(work_dir))
    monkeypatch.setattr(sys, "argv", ["start-tuning", "--background"])
    monkeypatch.setattr(container, "run", unexpected)
    captured: dict[str, Any] = {}

    def spawn(command: list[str], **kwargs: Any) -> SimpleNamespace:
        captured.update(command=command, **kwargs)
        fd = kwargs["pass_fds"][0]
        assert int(command[-1]) == fd
        os.fstat(fd)
        with container.startup_lock(work_dir) as duplicate:
            assert duplicate is None
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(container.subprocess, "Popen", spawn)
    container.main()
    assert captured["start_new_session"] is True
    assert captured["stdin"] == subprocess.DEVNULL
    assert captured["env"]["TUNING_WORK_DIR"] == str(work_dir)
    assert "--lock-fd" in captured["command"]


def test_duplicate_background_invocation_does_not_spawn(monkeypatch: pytest.MonkeyPatch, work_dir: Path) -> None:
    monkeypatch.setenv("TUNING_WORK_DIR", str(work_dir))
    monkeypatch.setattr(sys, "argv", ["start-tuning", "--background"])
    monkeypatch.setattr(container.subprocess, "Popen", unexpected)
    with container.startup_lock(work_dir):
        container.main()


def test_termination_uses_controller_interruption_semantics() -> None:
    with pytest.raises(KeyboardInterrupt):
        container.terminate(signal.SIGTERM, None)


def test_preparation_interruption_records_restartable_status(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
) -> None:
    freeze(monkeypatch, work_dir, bundled_configs, specification)

    def prepare(base: Config) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(container, "prepare", prepare)
    monkeypatch.setattr(container, "execute", unexpected)
    assert container.run(work_dir) == 130
    assert json.loads((work_dir / "startup.json").read_text())["status"] == "interrupted"
    assert (work_dir / "inputs/spec.yaml").exists()


def test_runtime_cache_paths_are_inside_work_directory_without_exposing_token(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path
) -> None:
    monkeypatch.setenv("HF_TOKEN", "private-test-token")
    for name in ("HF_HOME", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    container.configure_environment(work_dir)
    assert Path(os.environ["HF_HOME"]).is_relative_to(work_dir)
    assert Path(tempfile.gettempdir()) == work_dir / "tmp"
    assert os.environ["HF_TOKEN"] == "private-test-token"
    for path in work_dir.rglob("*"):
        if path.is_file():
            assert b"private-test-token" not in path.read_bytes()


def test_s3_specification_uses_authenticated_bounded_download(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []

    def download(url: str, max_bytes: int) -> bytes:
        calls.append((url, max_bytes))
        return b"base: {configs: [../base.yaml]}\n"

    monkeypatch.setattr(container.r2, "download_spec", download)
    monkeypatch.setattr(container, "urlopen", unexpected)
    assert container.download_spec("s3://decentralized-llm/tuning/spec.yaml").startswith(b"base:")
    assert calls == [("s3://decentralized-llm/tuning/spec.yaml", container.MAX_SPEC_BYTES)]


class FakeUploader:
    def __init__(self, work_dir: Path, *, success: bool = True) -> None:
        self.work_dir = work_dir
        self.success = success
        self.events: list[str] = []
        self.final_status: dict[str, Any] | None = None

    def start(self) -> None:
        self.events.append("start")

    def finish(self) -> bool:
        self.events.append("finish")
        path = self.work_dir / "startup.json"
        self.final_status = json.loads(path.read_text()) if path.exists() else None
        (self.work_dir / "uploads.json").write_text(
            json.dumps({"status": "complete" if self.success else "failed", "final": True})
        )
        return self.success


@pytest.mark.parametrize(("upload_success", "exit_code"), [(True, 0), (False, 74)])
def test_r2_upload_starts_before_preparation_and_finishes_after_tuning_status(
    monkeypatch: pytest.MonkeyPatch,
    work_dir: Path,
    bundled_configs: Path,
    specification: dict[str, Any],
    upload_success: bool,
    exit_code: int,
) -> None:
    frozen = freeze(monkeypatch, work_dir, bundled_configs, specification)
    base = read_spec(frozen, use_local_defaults=False)[1]
    uploader = FakeUploader(work_dir, success=upload_success)
    monkeypatch.setattr(container.r2.UploadManager, "create", lambda _: uploader)

    def prepare(config: Config) -> None:
        assert uploader.events == ["start"]
        assert config == base
        uploader.events.append("prepare")

    def execute(action: str, directory: Path, spec_path: Path, **kwargs: Any) -> dict:
        assert action == "run"
        assert read_spec(spec_path, **kwargs)[1] == base
        uploader.events.append("run")
        return {"status": "complete"}

    monkeypatch.setattr(container, "prepare", prepare)
    monkeypatch.setattr(container, "execute", execute)
    assert container.run(work_dir) == exit_code
    assert uploader.events == ["start", "prepare", "run", "finish"]
    assert uploader.final_status is not None
    assert uploader.final_status["status"] == "complete"
    assert uploader.final_status["exit_code"] == 0


@pytest.mark.parametrize(("status", "exit_code"), [("complete", 0), ("failed", 1)])
def test_terminal_restart_retries_r2_upload_without_gpu_or_controller_work(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, status: str, exit_code: int
) -> None:
    (work_dir / "study").mkdir()
    state_path = work_dir / "study/state.json"
    state_path.write_text(json.dumps({"status": status, "trials": {"saved": {"attempts": [1, 2]}}}))
    original = state_path.read_bytes()
    uploader = FakeUploader(work_dir)
    monkeypatch.setattr(container.r2.UploadManager, "create", lambda _: uploader)
    for name in ("check_cuda", "download_spec", "prepare", "execute", "freeze_inputs"):
        monkeypatch.setattr(container, name, unexpected)
    assert container.run(work_dir) == exit_code
    assert state_path.read_bytes() == original
    assert uploader.events == ["start", "finish"]
    assert uploader.final_status is not None and uploader.final_status["status"] == status


@pytest.mark.parametrize(("status", "exit_code"), [("failed", 1), ("interrupted", 130)])
def test_failed_final_upload_preserves_controller_outcome_and_retry_records(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, status: str, exit_code: int
) -> None:
    (work_dir / "study").mkdir()
    state_path = work_dir / "study/state.json"
    state_path.write_text(json.dumps({"status": "running", "trials": {"unresolved": {"attempts": [1, 2]}}}))
    original = state_path.read_bytes()
    uploader = FakeUploader(work_dir, success=False)
    monkeypatch.setattr(container.r2.UploadManager, "create", lambda _: uploader)
    monkeypatch.setattr(container, "execute", lambda *args, **kwargs: {"status": status})
    assert container.run(work_dir) == exit_code
    assert state_path.read_bytes() == original
    assert uploader.final_status is not None
    assert uploader.final_status["status"] == status
    assert uploader.final_status["exit_code"] == exit_code
    assert json.loads((work_dir / "uploads.json").read_text())["status"] == "failed"


def test_sigterm_finalizes_upload_after_controller_interruption(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path
) -> None:
    (work_dir / "study").mkdir()
    state_path = work_dir / "study/state.json"
    state_path.write_text(json.dumps({"status": "running", "unresolved": ["keep"]}))
    original = state_path.read_bytes()
    uploader = FakeUploader(work_dir)
    monkeypatch.setattr(container.r2.UploadManager, "create", lambda _: uploader)

    def execute(*args: Any, **kwargs: Any) -> dict:
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("SIGTERM was not delivered to the controller")

    monkeypatch.setattr(container, "execute", execute)
    previous_handler = signal.getsignal(signal.SIGTERM)
    assert container._run_with_signals(work_dir) == 130
    assert signal.getsignal(signal.SIGTERM) == previous_handler
    assert state_path.read_bytes() == original
    assert uploader.events == ["start", "finish"]
    assert uploader.final_status is not None and uploader.final_status["status"] == "interrupted"


@pytest.mark.parametrize(("upload_success", "exit_code"), [(True, 0), (False, 74)])
def test_upload_only_retries_without_changing_study_or_startup_status(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, upload_success: bool, exit_code: int
) -> None:
    original = b'{"status":"complete","exit_code":0,"updated":123}\n'
    (work_dir / "startup.json").write_bytes(original)
    uploader = FakeUploader(work_dir, success=upload_success)
    monkeypatch.setattr(container.r2.UploadManager, "create", lambda _: uploader)
    for name in ("check_cuda", "download_spec", "prepare", "execute", "freeze_inputs"):
        monkeypatch.setattr(container, name, unexpected)
    assert container.run(work_dir, upload_only=True) == exit_code
    assert (work_dir / "startup.json").read_bytes() == original
    assert uploader.events == ["finish"]


def test_upload_only_requires_destination_without_changing_tuning_status(work_dir: Path) -> None:
    original = b'{"status":"failed","reason":"training failed"}\n'
    (work_dir / "startup.json").write_bytes(original)
    assert container.run(work_dir, upload_only=True) == 74
    assert (work_dir / "startup.json").read_bytes() == original
    transfer = json.loads((work_dir / "uploads.json").read_text())
    assert transfer["status"] == "failed"
    assert "TUNING_RESULTS_URI" in transfer["error"]


@pytest.mark.parametrize("upload_only", [False, True])
def test_invalid_r2_configuration_is_reported_without_gpu_work(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, upload_only: bool
) -> None:
    monkeypatch.setenv("TUNING_RESULTS_URI", "s3://decentralized-llm/tuning")
    for name in ("check_cuda", "download_spec", "prepare", "execute"):
        monkeypatch.setattr(container, name, unexpected)
    assert container.run(work_dir, upload_only=upload_only) == (74 if upload_only else 1)
    assert json.loads((work_dir / "uploads.json").read_text())["status"] == "failed"


def test_invalid_r2_credentials_do_not_relabel_completed_study(monkeypatch: pytest.MonkeyPatch, work_dir: Path) -> None:
    (work_dir / "study").mkdir()
    (work_dir / "study/state.json").write_text('{"status":"complete"}')
    monkeypatch.setenv("TUNING_RESULTS_URI", "s3://decentralized-llm/tuning")
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://example.r2.cloudflarestorage.com")
    assert container.run(work_dir) == 74
    assert json.loads((work_dir / "startup.json").read_text())["status"] == "complete"
    assert json.loads((work_dir / "uploads.json").read_text())["status"] == "failed"


def test_background_upload_only_is_forwarded_and_keeps_duplicate_lock(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path
) -> None:
    monkeypatch.setenv("TUNING_WORK_DIR", str(work_dir))
    monkeypatch.setattr(sys, "argv", ["start-tuning", "--background", "--upload-only"])
    monkeypatch.setattr(container, "run", unexpected)
    calls: list[list[str]] = []

    def spawn(command: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append(command)
        assert "--upload-only" in command
        assert int(command[-1]) == kwargs["pass_fds"][0]
        with container.startup_lock(work_dir) as duplicate:
            assert duplicate is None
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(container.subprocess, "Popen", spawn)
    container.main()
    assert len(calls) == 1


@pytest.mark.parametrize(("failure", "exit_code"), [("exception", 74), ("signal", 130)])
def test_final_upload_exception_or_signal_preserves_completed_tuning_outcome(
    monkeypatch: pytest.MonkeyPatch, work_dir: Path, failure: str, exit_code: int
) -> None:
    (work_dir / "study").mkdir()
    original = b'{"status":"complete","trials":{"saved":{"attempts":[1,2]}}}\n'
    (work_dir / "study/state.json").write_bytes(original)
    uploader = FakeUploader(work_dir)
    monkeypatch.setattr(container.r2.UploadManager, "create", lambda _: uploader)

    def finish() -> bool:
        if failure == "signal":
            raise KeyboardInterrupt
        raise RuntimeError("SDK error containing SECRET_CREDENTIAL_VALUE")

    monkeypatch.setattr(uploader, "finish", finish)
    assert container.run(work_dir) == exit_code
    assert (work_dir / "study/state.json").read_bytes() == original
    startup = json.loads((work_dir / "startup.json").read_text())
    assert startup["status"] == "complete"
    assert startup["exit_code"] == 0
    transfer = json.loads((work_dir / "uploads.json").read_text())
    assert transfer["status"] == ("interrupted" if failure == "signal" else "failed")
    assert "SECRET_CREDENTIAL_VALUE" not in (work_dir / "startup.log").read_text()
    assert "SECRET_CREDENTIAL_VALUE" not in json.dumps(transfer)
