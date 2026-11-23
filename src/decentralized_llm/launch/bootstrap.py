"""Restore the container's tuning settings before SSH commands import CUDA libraries."""

import argparse
import json
import os
import shlex
import stat
import sys
import tempfile
from pathlib import Path

IMAGE_MARKER = Path("/etc/decentralized-llm/container")
CAPTURED_ENVIRONMENT = Path("/run/decentralized-llm/environment.json")
PROCESS_ENVIRONMENT = Path("/proc/1/environ")
SYSTEM_ENVIRONMENT = Path("/etc/environment")
PRIVATE_ENVIRONMENT = Path("/root/.config/decentralized-llm/tuning.env")
VARIABLES = frozenset(
    {
        "TUNING_SPEC_URL",
        "TUNING_RESULTS_URI",
        "TUNING_WORK_DIR",
        "TUNING_CACHE_DIR",
        "TUNING_UPLOAD_INTERVAL_SECONDS",
        "TUNING_ENV_FILE",
        "R2_ENDPOINT_URL",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "HF_TOKEN",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "LD_LIBRARY_PATH",
        "CC",
        "CXX",
    }
)


def _assignments(text: str) -> dict[str, str]:
    """Read literal dotenv assignments without executing substitutions or shell code."""
    result = {}
    for line in text.splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        name = name.strip()
        if not separator or name not in VARIABLES:
            continue
        value = value.strip()
        if value.startswith(("'", '"')):
            try:
                words = shlex.split(value, comments=True)
            except ValueError:
                raise ValueError(f"Invalid quoted assignment for {name} in tuning environment file") from None
            if len(words) != 1:
                raise ValueError(f"Invalid assignment for {name} in tuning environment file")
            value = words[0]
        result[name] = value
    return result


def _private_text(path: Path) -> str:
    """Read private regular files belonging to the current user, without following links."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("Tuning environment files must be owned by the current user with mode 600")
        text = stream.read(1024 * 1024 + 1)
        if len(text) > 1024 * 1024:
            raise ValueError("Tuning environment file exceeds 1 MiB")
        return text


def environment_defaults() -> dict[str, str]:
    """Recover only allowlisted variables; current process values always take precedence."""
    if not IMAGE_MARKER.is_file():
        return {}
    result: dict[str, str] = {}
    try:
        result.update(_assignments(SYSTEM_ENVIRONMENT.read_text()))
    except FileNotFoundError, PermissionError:
        pass
    try:
        for entry in PROCESS_ENVIRONMENT.read_bytes().split(b"\0"):
            name, separator, value = entry.partition(b"=")
            key = os.fsdecode(name)
            if separator and key in VARIABLES:
                result[key] = os.fsdecode(value)
    except FileNotFoundError, PermissionError:
        pass
    try:
        captured = json.loads(_private_text(CAPTURED_ENVIRONMENT))
        if not isinstance(captured, dict) or any(
            key not in VARIABLES or not isinstance(value, str) for key, value in captured.items()
        ):
            raise ValueError("Invalid saved tuning environment")
        result.update(captured)
    except FileNotFoundError, PermissionError:
        pass
    configured_file = os.environ.get("TUNING_ENV_FILE", result.get("TUNING_ENV_FILE"))
    private_file = Path(configured_file) if configured_file else PRIVATE_ENVIRONMENT
    try:
        result.update(_assignments(_private_text(private_file)))
    except FileNotFoundError:
        if configured_file:
            raise ValueError("TUNING_ENV_FILE does not exist") from None
    except PermissionError:
        if configured_file:
            raise ValueError("TUNING_ENV_FILE is not readable by the current user") from None
    return result


def restore_environment() -> None:
    for key, value in environment_defaults().items():
        # An explicit empty mask disables GPUs; never replace it with a broader mask.
        os.environ.setdefault(key, value)


def capture_environment() -> None:
    """Save startup variables outside results so SSH can recover them after sanitization."""
    if not IMAGE_MARKER.is_file():
        return
    values = environment_defaults()
    values.update({key: value for key, value in os.environ.items() if key in VARIABLES})
    path = CAPTURED_ENVIRONMENT
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".environment-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(values, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def start_tuning() -> None:
    restore_environment()
    if "--help" not in sys.argv and "-h" not in sys.argv and os.geteuid() == 0:
        try:
            capture_environment()
        except OSError:
            print("Could not save tuning environment for later SSH sessions; using current values.", file=sys.stderr)
    from decentralized_llm.launch.container import main

    main()


def tuning_r2() -> None:
    restore_environment()
    from decentralized_llm.launch.r2_cli import main

    main()


def cli() -> None:
    restore_environment()
    from decentralized_llm.cli import main

    main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "shell"))
    args = parser.parse_args()
    if args.action == "capture":
        capture_environment()
    else:
        # Only print missing values, quoted for literal shell evaluation by the profile hook.
        for key, value in sorted(environment_defaults().items()):
            if key not in os.environ:
                print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
