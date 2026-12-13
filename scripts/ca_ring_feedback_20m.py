"""Probe whether repeated low-precision variance exchange preserves the pair sum."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read
from ca_message4_20m import ACCOUNT
from ca_ring_timing_20m import CONTROL_SEEDS, design


def rows_for(root: Path, stage: str):
    assert stage in ("feedback", "replication")
    prior = root.parent / "ring-timing-20m"
    assert read(prior / "inputs.json")["baselines"] == read(root / "inputs.json")["baselines"]
    rows = []
    for m, v, bits, row, _ in design(prior):
        if bits != 4 or v != "after" or m not in ("off", "after"):
            continue
        if (row["seed"] in CONTROL_SEEDS) != (stage == "feedback"):
            continue
        for conserve in (False, True) if stage == "feedback" else (True,):
            settings = dict(row["values"], moment_second_weight=0.25, moment_conserve_second=conserve)
            rows.append(candidate(32000, "ring", settings, row["seed"]))
    assert len(rows) == len({r["id"] for r in rows}) == (32 if stage == "feedback" else 16)
    return sorted(rows, key=lambda r: r["id"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "drive"))
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(
            root,
            "HEAD",
            research_note=root.parents[1] / "ca-adamw/CA-AdamW_Research_Note.pdf",
            preset="20m",
            cells=[(32000, "ring")],
            account=ACCOUNT,
        )
        print(len(rows_for(root, "feedback")), "new assignments")
    else:
        drive(
            root, 1, 32, stages=("feedback", "replication"), build_rows=rows_for, prefix="ring-20m", walltime="00:35:00"
        )
