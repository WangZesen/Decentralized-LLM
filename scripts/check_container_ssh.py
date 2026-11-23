"""Check SSH login, per-container host keys, and restart identity without GPUs."""

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=60).strip()


def host_key(name: str) -> str:
    deadline = time.monotonic() + 15
    while True:
        try:
            return run("docker", "exec", name, "cat", "/etc/ssh/ssh_host_ed25519_key.pub")
        except subprocess.CalledProcessError as error:
            if time.monotonic() >= deadline:
                raise RuntimeError(error.output) from error
            time.sleep(0.2)


def login(
    name: str,
    key: Path,
    known_hosts: Path,
    public_host_key: str,
    remote_command: str = "printf 'ssh-ready\\n'",
    expected: str = "ssh-ready",
) -> None:
    port = run("docker", "port", name, "22/tcp").rsplit(":", 1)[1]
    known_hosts.write_text(f"[127.0.0.1]:{port} {public_host_key}\n")
    command = [
        "ssh",
        "-F",
        "/dev/null",
        "-i",
        str(key),
        "-p",
        port,
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ConnectTimeout=3",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "root@127.0.0.1",
        remote_command,
    ]
    deadline = time.monotonic() + 15
    while True:
        try:
            assert run(*command) == expected
            return
        except subprocess.CalledProcessError as error:
            if time.monotonic() >= deadline:
                raise RuntimeError(error.output) from error
            time.sleep(0.2)


def check(image: str) -> dict[str, object]:
    run(
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--entrypoint",
        "python",
        image,
        "-c",
        "from pathlib import Path; assert not list(Path('/etc/ssh').glob('ssh_host_*'))",
    )
    containers: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="tuning-ssh-check-") as temporary:
            directory = Path(temporary)
            key = directory / "client_key"
            run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key))
            # Only the disposable public key is mounted into the containers.
            public = key.with_suffix(".pub")
            public.chmod(0o644)
            keys = []
            for _ in range(2):
                name = f"tuning-ssh-check-{uuid.uuid4().hex[:12]}"
                containers.append(name)
                run(
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    name,
                    "-e",
                    "TUNING_SPEC_URL=s3://fixture-bucket/tuning/spec.yaml",
                    "-e",
                    "TUNING_WORK_DIR=/workspace/ssh-fixture",
                    "-e",
                    "AWS_ACCESS_KEY_ID=fixture-access",
                    "-e",
                    "AWS_SECRET_ACCESS_KEY=fixture-secret",
                    "-e",
                    "R2_ENDPOINT_URL=https://fixture.r2.cloudflarestorage.com",
                    "-e",
                    "TUNING_UPLOAD_INTERVAL_SECONDS=900",
                    "--publish",
                    "127.0.0.1::22",
                    "--mount",
                    f"type=bind,src={public},dst=/run/test-authorized_keys,readonly",
                    # Emulate Vast overriding both the image entrypoint and CMD.
                    "--entrypoint",
                    "/usr/sbin/sshd",
                    image,
                    "-D",
                    "-e",
                    "-o",
                    "UsePAM=no",
                    "-o",
                    "PasswordAuthentication=no",
                    "-o",
                    "KbdInteractiveAuthentication=no",
                    "-o",
                    "PermitRootLogin=prohibit-password",
                    "-o",
                    "AuthorizedKeysFile=/root/.ssh/authorized_keys",
                )
                # Match Vast's root-owned authorized_keys, not the bind mount's host UID.
                run(
                    "docker",
                    "exec",
                    name,
                    "/bin/sh",
                    "-ec",
                    "install -d -m 0700 /root/.ssh\n"
                    "install -m 0600 /run/test-authorized_keys /root/.ssh/authorized_keys",
                )
                public_host_key = host_key(name)
                login(name, key, directory / "known_hosts", public_host_key)
                probe = (
                    "import os,sys,boto3,botocore; "
                    "assert sys.executable=='/opt/venv/bin/python'; "
                    "assert os.environ['TUNING_SPEC_URL']=='s3://fixture-bucket/tuning/spec.yaml'; "
                    "assert os.environ['TUNING_WORK_DIR']=='/workspace/ssh-fixture'; "
                    "assert os.environ['AWS_SECRET_ACCESS_KEY']=='fixture-secret'; "
                    "assert os.environ['TUNING_UPLOAD_INTERVAL_SECONDS']=='900'; "
                    "assert 'CUDA_VISIBLE_DEVICES' not in os.environ; "
                    "print('environment-ready')"
                )
                login(
                    name,
                    key,
                    directory / "known_hosts",
                    public_host_key,
                    "python -c " + shlex.quote(probe),
                    "environment-ready",
                )
                # Even without a shell profile, the command bootstrap can recover settings.
                clean_probe = (
                    "from decentralized_llm.launch.bootstrap import restore_environment; "
                    "restore_environment(); " + probe
                )
                assert (
                    run(
                        "docker",
                        "exec",
                        name,
                        "env",
                        "-i",
                        "PATH=/usr/bin:/bin",
                        "/opt/venv/bin/python",
                        "-c",
                        clean_probe,
                    )
                    == "environment-ready"
                )
                assert (
                    run("docker", "exec", name, "stat", "-c", "%a", "/run/decentralized-llm/environment.json") == "600"
                )
                keys.append(public_host_key.split()[1])
            assert keys[0] != keys[1], "New containers must not share a host identity"
            name = containers[0]
            original = host_key(name)
            run("docker", "restart", "--time", "5", name)
            assert host_key(name) == original, "Restart must preserve the host identity"
            login(name, key, directory / "known_hosts", original)
            run("docker", "exec", name, "/usr/sbin/sshd", "-t")
            assert run("docker", "exec", name, "dpkg-divert", "--truename", "/usr/sbin/sshd") == (
                "/usr/sbin/sshd.distrib"
            )
            modes = run(
                "docker",
                "exec",
                name,
                "stat",
                "-c",
                "%a",
                "/etc/ssh/ssh_host_ed25519_key",
                "/etc/ssh/ssh_host_rsa_key",
                "/etc/ssh/ssh_host_ecdsa_key",
            )
            assert modes.splitlines() == ["600", "600", "600"]
    except Exception:
        for name in containers:
            logs = subprocess.run(
                ["docker", "logs", "--tail", "30", name], capture_output=True, text=True, check=False, timeout=60
            )
            print(logs.stdout + logs.stderr, file=sys.stderr)
        raise
    finally:
        for name in containers:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False, timeout=60)
    return {
        "image": image,
        "no_bundled_host_keys": True,
        "direct_sshd_entrypoint_login": True,
        "unique_host_keys_per_container": True,
        "restart_preserves_keys_and_login": True,
        "sshd_config_validation": True,
        "package_diversion": True,
        "private_host_key_mode": "600",
        "ssh_python_and_tuning_environment": True,
        "clean_process_environment_recovery": True,
        "private_environment_mode": "600",
        "unset_cuda_mask_preserved": True,
        "gpu_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(check(args.image), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
