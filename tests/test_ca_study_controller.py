import subprocess
from pathlib import Path

import pytest

from scripts import ca_adamw_study as study


@pytest.mark.parametrize("active_row", ["102_0|RUNNING\n", ""])
def test_controller_waits_for_every_retry_before_advancing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, active_row: str
):
    row = {"id": "trial"}
    study.write(tmp_path / "manifests/holdout.json", [row])
    for job in ("102", "103", "101"):
        study.write(tmp_path / f"slurm/{job}.json", {"job": job, "stage": "holdout", "tasks": 1})

    def sacct(args: list[str], **kwargs: object):
        assert set(args[args.index("-j") + 1].split(",")) == {"101", "102", "103"}
        output = "101_0|TIMEOUT\n103_0|CANCELLED by 1\n" + active_row
        return subprocess.CompletedProcess(args, 0, stdout=output)

    def finish_retry(delay: float):
        assert delay == 20
        study.write(tmp_path / "trials/trial/outcome.json", {"status": "complete"})

    monkeypatch.setattr(study.subprocess, "run", sacct)
    monkeypatch.setattr(study.time, "sleep", finish_retry)
    study.drive(tmp_path, 1, 1, stages=("holdout",))
