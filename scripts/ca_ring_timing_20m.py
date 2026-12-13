"""Cross message choice, persistence, and timing for the 20M one-peer AWC ring."""

import argparse
from itertools import product
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read
from ca_message4_20m import ACCOUNT
from ca_message4_tuning import source_rows
from ca_precision_oracles_20m import PRIOR as BASELINE
from ca_precision_oracles_20m import SEEDS

PREVIOUS = "moment-correction-20m"
MODES = ("off", "current", "before", "after")
CONTROL_SEEDS = range(53, 61)


def design(root: Path, topology: str = "ring"):
    previous = root.parent / PREVIOUS
    inputs = read(root / "inputs.json")
    assert inputs["account"] == ACCOUNT and inputs["preset"] == "20m"
    (baseline,) = inputs["baselines"]
    assert topology in ("ring", "cmp") and baseline["topology"] == topology and baseline["vocab"] == 32000
    assert baseline in read(previous / "inputs.json")["baselines"]
    base: dict = dict(
        name="adamw", **{k.removeprefix("optimizer."): v for k, v in baseline["winner"]["values"].items()}
    )
    report = root.parents[1] / "ca-adamw" / PREVIOUS
    origins = {r["trial"]: PREVIOUS for r in source_rows(report, "trials.csv")}
    for r in source_rows(report, "paired-seeds.csv"):
        if r["topology"] == topology and r["arm"] == "tuned":
            origins[r["trial"]] = BASELINE
    arms = [(m, v, 4, SEEDS) for m, v in product(MODES, repeat=2)]
    arms += [(m, "after", 32, CONTROL_SEEDS) for m in ("off", "after")]
    for m, v, bits, seeds in arms:
        settings = base.copy()
        if (m, v) != ("off", "off"):
            settings.update(
                moment_first_weight=0.0 if m == "off" else 0.5,
                moment_second_weight=0.0 if v == "off" else 1.0,
                moment_scope="pair" if topology == "ring" else "global",
                moment_bits=bits,
                moment_feedback=m in ("before", "after"),
            )
            if v in ("before", "after"):
                settings["moment_second_feedback"] = True
            if m == "after":
                settings["moment_first_after_update"] = True
            if v == "after":
                settings["moment_second_after_update"] = True
        for seed in seeds:
            row = candidate(32000, topology, settings, seed)
            yield m, v, bits, row, origins.get(row["id"])


def rows_for(root: Path, stage: str):
    assert stage == "timing"
    rows = []
    for _, _, _, row, origin in design(root):
        if origin is None:
            rows.append(row)
        else:
            trial = root.parent / origin / "trials" / row["id"]
            assert read(trial / "trial.json") == row and read(trial / "outcome.json")["status"] == "complete"
    assert len(rows) == len({r["id"] for r in rows}) == 216
    return sorted(rows, key=lambda row: row["id"])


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
        print(len(rows_for(root, "timing")), "new assignments")
    else:
        drive(root, 1, 100, stages=("timing",), build_rows=rows_for, prefix="ring-20m", walltime="00:35:00")
