"""Prepare and run a frozen tuning specification in a preinstalled GPU container."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import IO, Any
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import yaml
from loguru import logger

from decentralized_llm.config import Config, save_config
from decentralized_llm.launch import r2
from decentralized_llm.runtime import atomic_json
from decentralized_llm.tuning.spec import TuningSpec, grid, read_spec

MAX_SPEC_BYTES = 1024 * 1024
DOWNLOAD_ATTEMPTS = 3
DEFAULT_WORK_DIR = Path("/workspace/tuning")
CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"
PACKAGED_CACHE_DIR = Path("/opt/token-cache")


def _require_https(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("TUNING_SPEC_URL must be an HTTPS URL without embedded username/password")


class _HTTPSRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Request | None:
        _require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# Named separately so download tests can replace the transport without making requests.
urlopen = build_opener(_HTTPSRedirectHandler()).open


def download_spec(url: str) -> bytes:
    """Fetch bounded YAML; errors deliberately omit signed URLs and authentication data."""
    if urlsplit(url).scheme == "s3":
        return r2.download_spec(url, MAX_SPEC_BYTES)
    _require_https(url)
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urlopen(url, timeout=30) as response:
                _require_https(response.geturl())
                payload = response.read(MAX_SPEC_BYTES + 1)
            if len(payload) > MAX_SPEC_BYTES:
                raise ValueError("tuning specification exceeds the 1 MiB limit")
            if not payload.strip():
                raise ValueError("tuning specification is empty")
            return payload
        except ValueError:
            raise
        except Exception:
            if attempt + 1 < DOWNLOAD_ATTEMPTS:
                time.sleep(2**attempt)
    raise RuntimeError(
        "Could not download TUNING_SPEC_URL after 3 attempts; check HTTPS access and URL expiry"
    ) from None


def _atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _yaml_bytes(value: Any) -> bytes:
    return yaml.safe_dump(value, sort_keys=False).encode()


def _validate_container_spec(spec: TuningSpec, base: Config) -> None:
    if base.training.checkpoint_policy != "none":
        raise ValueError("Container tuning requires training.checkpoint_policy=none to bound disk use")
    fixed = {
        "training.checkpoint_policy": "none",
        "runtime.device": "cuda",
        "runtime.compile_cache_dir": str(base.runtime.compile_cache_dir),
    }
    for phase in spec.phases:
        for key, expected in fixed.items():
            values = [point["value"] for point in grid(phase.search[key])] if key in phase.search else []
            if key in phase.initial_values:
                values.append(phase.initial_values[key])
            if any(value != expected for value in values):
                raise ValueError(f"Container tuning cannot vary {key}; required value is {expected}")


def freeze_inputs(work_dir: Path, url: str, config_root: Path | None = None) -> Path:
    """Publish the resolved base and specification before any dataset preparation."""
    work_dir = work_dir.resolve()
    inputs = work_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    frozen = inputs / "spec.yaml"
    if frozen.exists():
        return frozen
    selected_cache = os.environ.get("TUNING_CACHE_DIR")
    if selected_cache is None:
        selected_cache = str(PACKAGED_CACHE_DIR) if PACKAGED_CACHE_DIR.is_dir() else ""
    cache_dir = Path(selected_cache) if selected_cache else work_dir / "data" / "c4"
    if selected_cache and (not cache_dir.is_absolute() or not cache_dir.is_dir()):
        raise ValueError("TUNING_CACHE_DIR must be an absolute path to an existing prepared cache directory")
    cache_dir = cache_dir.resolve()
    original = inputs / "original.yaml"
    if not url:
        raise ValueError("Set TUNING_SPEC_URL to an HTTPS or s3://bucket/key tuning YAML URL on first startup")
    # Invalid downloads remain available for diagnosis, but are not a frozen experiment.
    _atomic_bytes(original, download_spec(url))
    spec = TuningSpec.model_validate(yaml.safe_load(original.read_bytes()))
    root = (config_root or CONFIG_ROOT).resolve()
    paths = []
    for filename in spec.base.configs:
        path = (root / "tunings" / filename).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(
                f"base.configs must reference existing files inside the bundled configs directory: {filename}"
            )
        paths.append(path)
    spec.base.configs = paths
    resolved = inputs / "references.yaml"
    _atomic_bytes(resolved, _yaml_bytes(spec.model_dump(mode="json")))
    overrides = [
        "launcher.kind=local",
        "runtime.device=cuda",
        f"data.cache_dir={json.dumps(str(cache_dir))}",
        f"runtime.compile_cache_dir={json.dumps(str(work_dir / 'cache' / 'compile'))}",
        f"runtime.output_dir={json.dumps(str(work_dir / 'study'))}",
    ]
    spec, base = read_spec(resolved, overrides=overrides, use_local_defaults=False)
    _validate_container_spec(spec, base)
    base_path = inputs / "base.yaml"
    temporary_base = inputs / "base.yaml.tmp"
    save_config(base, temporary_base)
    temporary_base.replace(base_path)
    spec.base.configs = [base_path]
    spec.base.overrides = {}
    atomic_json(inputs / "cache.json", {"source": "prepackaged" if selected_cache else "prepare"})
    # The last atomic rename is the publication marker. Retries reuse this exact input.
    _atomic_bytes(frozen, _yaml_bytes(spec.model_dump(mode="json")))
    return frozen


def configure_environment(work_dir: Path) -> None:
    """Place library caches inside the writable directory before importing their users."""
    cache = work_dir / "cache"
    paths = {
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "HF_DATASETS_CACHE": cache / "huggingface" / "datasets",
        "HF_XET_CACHE": cache / "huggingface" / "xet",
        "XDG_CACHE_HOME": cache,
        "MPLCONFIGDIR": cache / "matplotlib",
        "CUDA_CACHE_PATH": cache / "cuda",
        "TORCH_HOME": cache / "torch",
        "TMPDIR": work_dir / "tmp",
    }
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    # Torch can cache the old temp directory while this module imports.
    tempfile.tempdir = str(paths["TMPDIR"])
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")


def check_cuda() -> None:
    """Reject unavailable GPUs or older host drivers before downloading training data."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; expose GPUs to the container and check the NVIDIA host driver")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        versions = [tuple(int(part) for part in line.strip().split(".")) for line in result.stdout.splitlines()]
    except OSError, subprocess.SubprocessError, ValueError:
        raise RuntimeError(
            "Cannot verify the NVIDIA driver with nvidia-smi; enable compute,utility capabilities"
        ) from None
    if not versions or any(version < (580, 65, 6) for version in versions):
        raise RuntimeError("The CUDA 13 tuning image requires NVIDIA driver 580.65.06 or newer")


def prepare(config: Config) -> None:
    # Import after configure_environment: Hugging Face reads its environment at import time.
    from decentralized_llm.data.cache import prepare as prepare_cache

    prepare_cache(config)


def verify_packaged_cache(config: Config) -> None:
    """Verify an immutable cache without importing download clients or changing files."""
    from decentralized_llm.data.cache import TokenCache, training_boundaries

    if not config.data.cache_dir.is_dir():
        raise ValueError(f"The selected prepackaged cache is missing: {config.data.cache_dir}")
    cache = TokenCache(config.data.cache_dir)
    cache.validate_config(config)
    required = (
        config.data.prepare_train_tokens
        or training_boundaries(config, config.model.parameter_count)[-1] * config.model.context_length
    )
    length = config.model.context_length
    if cache.blocks("train", length) < (required + length - 1) // length:
        raise ValueError("The prepackaged training cache is too small; select an image with more tokens")
    validation_tokens = config.data.prepare_validation_tokens
    if validation_tokens is None and not cache.manifest["validation_complete"]:
        raise ValueError("The prepackaged cache has truncated validation; this specification requires full validation")
    if validation_tokens is not None and cache.manifest["splits"]["validation"]["tokens"] < validation_tokens:
        raise ValueError("The prepackaged validation cache is too small for the requested token count")
    cache.verify()
    logger.info("Verified prepackaged cache {} ({})", config.data.cache_dir, cache.manifest["identity"][:12])


def use_packaged_cache(work_dir: Path) -> bool:
    selection = work_dir / "inputs" / "cache.json"
    if not selection.exists():
        # Frozen inputs created before packaged caches were supported prepare locally.
        return False
    source = json.loads(selection.read_text()).get("source")
    if source not in {"prepare", "prepackaged"}:
        raise ValueError("Invalid frozen cache selection in inputs/cache.json")
    return source == "prepackaged"


def execute(action: str, directory: Path, spec_path: Path | None = None, **kwargs: Any) -> dict[str, Any]:
    from decentralized_llm.tuning.controller import execute as execute_tuning

    return execute_tuning(action, directory, spec_path, **kwargs)


def _status(work_dir: Path, status: str, **details: Any) -> None:
    atomic_json(
        work_dir / "startup.json",
        {
            "status": status,
            "pid": os.getpid(),
            "updated": time.time(),
            "free_bytes": shutil.disk_usage(work_dir).free,
            **details,
        },
    )
    logger.info("Container tuning: {}", status)


def _run_study(work_dir: Path) -> int:
    """Keep upload retries independent of the controller's experiment lifecycle."""
    _status(work_dir, "starting")
    study = work_dir / "study"
    state_path = study / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        status = state["status"]
        if status in {"complete", "failed"}:
            code = 0 if status == "complete" else 1
            _status(work_dir, status, exit_code=code, reason=state.get("reason"))
            return code
        if status not in {"running", "interrupted"}:
            raise ValueError(f"Cannot automatically resume study with status {status}")
        check_cuda()
        _status(work_dir, "resuming")
        result = execute("resume", study, use_local_defaults=False)
    else:
        check_cuda()
        _status(work_dir, "resolving")
        frozen = freeze_inputs(work_dir, os.environ.get("TUNING_SPEC_URL", ""))
        spec, base = read_spec(frozen, use_local_defaults=False)
        _validate_container_spec(spec, base)
        if use_packaged_cache(work_dir):
            _status(work_dir, "verifying-cache")
            verify_packaged_cache(base)
        else:
            _status(work_dir, "preparing")
            prepare(base)
        _status(work_dir, "running")
        result = execute("run", study, frozen, use_local_defaults=False)
    status = result["status"]
    code = {"complete": 0, "interrupted": 130}.get(status, 1)
    _status(work_dir, status, exit_code=code, reason=result.get("reason"))
    return code


def _upload_failure(work_dir: Path, reason: str, status: str = "failed") -> None:
    path = work_dir / "uploads.json"
    try:
        previous = json.loads(path.read_text())
    except FileNotFoundError, ValueError:
        previous = {}
    if not isinstance(previous, dict):
        previous = {}
    atomic_json(
        path,
        {
            **previous,
            "version": 1,
            "status": status,
            "updated_at": datetime.now(UTC).isoformat(),
            "error": reason,
            "final": True,
        },
    )
    logger.error("R2 upload: {}", reason)


def run(work_dir: Path, *, upload_only: bool = False) -> int:
    """Run once with the startup lock held; terminal studies never restart implicitly."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    sink = logger.add(work_dir / "startup.log", backtrace=False, diagnose=False)
    uploader = None
    code = 1
    configuring_upload = False
    try:
        configure_environment(work_dir)
        configuring_upload = True
        uploader = r2.UploadManager.create(work_dir)
        configuring_upload = False
        if upload_only:
            if uploader is None:
                raise ValueError("Upload retry requires TUNING_RESULTS_URI or an existing frozen R2 destination")
            code = 0
        else:
            if uploader is not None:
                uploader.start()
            code = _run_study(work_dir)
    except KeyboardInterrupt:
        if not upload_only:
            _status(
                work_dir, "interrupted", exit_code=130, reason="Startup/controller interrupted; saved work is retained"
            )
        code = 130
    except Exception as error:
        # No diagnostic traceback: network errors can contain signed URLs or auth data.
        logger.error("{}: {}", type(error).__name__, error)
        if upload_only or configuring_upload:
            _upload_failure(work_dir, str(error))
        if upload_only:
            code = 74
        else:
            # An upload configuration failure must not relabel a finished study.
            try:
                saved_state = json.loads((work_dir / "study/state.json").read_text())
            except FileNotFoundError, ValueError:
                saved_state = {}
            if not isinstance(saved_state, dict):
                saved_state = {}
            if configuring_upload and saved_state.get("status") in {"complete", "failed"}:
                status = saved_state["status"]
                tuning_code = 0 if status == "complete" else 1
                _status(work_dir, status, exit_code=tuning_code, reason=saved_state.get("reason"))
                code = 74 if tuning_code == 0 else tuning_code
            else:
                _status(work_dir, "failed", exit_code=1, reason=str(error))
                code = 1
    finally:
        try:
            if uploader is not None:
                try:
                    if not uploader.finish() and code == 0:
                        code = 74
                except KeyboardInterrupt:
                    _upload_failure(work_dir, "Upload interrupted; saved tuning work is retained", "interrupted")
                    code = 130
                except Exception:
                    # SDK exceptions may contain credentials or signed URLs.
                    _upload_failure(work_dir, "Could not finish R2 upload; retry with start-tuning --upload-only")
                    if code == 0:
                        code = 74
        finally:
            logger.remove(sink)
    return code


@contextmanager
def startup_lock(work_dir: Path) -> Iterator[IO[str] | None]:
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / ".startup.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        yield handle
        # Close, never LOCK_UN: a detached worker inherits this same locked description.


def terminate(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def _run_with_signals(work_dir: Path, *, upload_only: bool = False) -> int:
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        return run(work_dir, upload_only=upload_only)
    finally:
        signal.signal(signal.SIGTERM, previous)


def main() -> None:
    # Also support direct `python -m ...container` invocations from SSH.
    from decentralized_llm.launch.bootstrap import restore_environment

    restore_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", action="store_true", help="detach startup while Vast keeps SSH available")
    parser.add_argument("--upload-only", action="store_true", help="retry R2 results upload without starting GPU work")
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    work_dir = Path(os.environ.get("TUNING_WORK_DIR", str(DEFAULT_WORK_DIR))).resolve()
    if args.lock_fd is not None:
        # stderr already goes to startup.log; run adds one file sink for Loguru records.
        logger.remove()
        with os.fdopen(args.lock_fd, "a"):
            raise SystemExit(_run_with_signals(work_dir, upload_only=args.upload_only))
    with startup_lock(work_dir) as lock:
        if lock is None:
            print(f"Tuning startup is already active; inspect {work_dir / 'startup.log'}")
            return
        if not args.background:
            raise SystemExit(_run_with_signals(work_dir, upload_only=args.upload_only))
        environment = os.environ.copy()
        environment["TUNING_WORK_DIR"] = str(work_dir)
        command = [sys.executable, "-m", "decentralized_llm.launch.container"]
        if args.upload_only:
            command.append("--upload-only")
        command.extend(["--lock-fd", str(lock.fileno())])
        try:
            with (work_dir / "startup.log").open("a") as output:
                process = subprocess.Popen(
                    command,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(lock.fileno(),),
                )
        except OSError as error:
            if args.upload_only:
                _upload_failure(work_dir, "Could not start the background upload worker")
            else:
                _status(work_dir, "failed", exit_code=1, reason=str(error))
            raise SystemExit(1) from None
        print(f"Started tuning worker {process.pid}; inspect {work_dir / 'startup.log'}")


if __name__ == "__main__":
    main()
