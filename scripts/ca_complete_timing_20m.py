"""Repeat the message and timing ablation at the 20M complete-graph AWC optimum."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read
from ca_message4_20m import ACCOUNT
from ca_message4_tuning import source_rows
from ca_ring_timing_20m import PREVIOUS
from ca_ring_timing_20m import design as timing_design

QUARTER = {("off", "current"), ("before", "current"), ("off", "before"), ("off", "after"), ("after", "after")}


def design(root: Path):
    previous = root.parents[1] / "ca-adamw" / PREVIOUS
    archived = {r["trial"] for r in source_rows(previous, "trials.csv")}
    for m, v, bits, row, origin in timing_design(root, "cmp"):
        yield "main" if bits == 4 else "fp32", m, v, row, origin
        if bits != 4:
            continue
        if (m, v) in QUARTER:
            quarter = dict(row["values"], moment_second_weight=0.25)
            weak = candidate(32000, "cmp", quarter, row["seed"])
            source = PREVIOUS if weak["id"] in archived else None
            yield "quarter", m, v, weak, source
            if v == "after":
                conserved = dict(quarter, moment_conserve_second=True)
                yield "conserving", m, v, candidate(32000, "cmp", conserved, row["seed"]), None
        if m in ("before", "after") and v == "off":
            weak_m = dict(row["values"], moment_first_weight=0.0625)
            yield "weak-m", m, v, candidate(32000, "cmp", weak_m, row["seed"]), None


def rows_for(root: Path, stage: str):
    assert stage == "timing"
    rows = []
    for _, _, _, row, origin in design(root):
        if origin is None:
            rows.append(row)
        else:
            trial = root.parent / origin / "trials" / row["id"]
            assert read(trial / "trial.json") == row and read(trial / "outcome.json")["status"] == "complete"
    assert len(rows) == len({r["id"] for r in rows}) == 384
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
            cells=[(32000, "cmp")],
            account=ACCOUNT,
        )
        print(len(rows_for(root, "timing")), "new assignments")
    else:
        drive(root, 1, 100, stages=("timing",), build_rows=rows_for, prefix="cmp-20m", walltime="00:35:00")
