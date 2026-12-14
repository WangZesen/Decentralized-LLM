"""Measure the contribution of selected tensors to two-stream AWC moment correction."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read
from ca_message4_20m import ACCOUNT
from ca_precision_oracles_20m import SEEDS

TOPOLOGIES = ("cmp", "ring")
TARGETS = ("norm", "embedding", "embedding_norm", "transformer_matrices")
BITS = (4, 32)
CELLS = [(32000, topology) for topology in TOPOLOGIES]


def design(root: Path):
    inputs = read(root / "inputs.json")
    assert inputs["account"] == ACCOUNT and inputs["preset"] == "20m"
    assert [(b["vocab"], b["topology"]) for b in inputs["baselines"]] == CELLS
    assert len({b["cache"] for b in inputs["baselines"]}) == 1
    for b in inputs["baselines"]:
        top = b["topology"]
        base = dict(name="adamw", **{k.removeprefix("optimizer."): x for k, x in b["winner"]["values"].items()})
        for seed in SEEDS:
            yield "awc", 0, "tuning-20m-32000-message4", candidate(32000, top, base, seed)
            for bits in BITS:
                values = dict(
                    base,
                    moment_first_weight=0.5,
                    moment_second_weight=0.25 if top == "cmp" else 1.0,
                    moment_scope="global" if top == "cmp" else "pair",
                    moment_feedback=True,
                    moment_bits=bits,
                )
                origin = "moment-correction-20m" if top == "ring" else ("complete-timing-20m" if bits == 4 else None)
                yield "all", bits, origin, candidate(32000, top, values, seed)
                for target in TARGETS:
                    yield target, bits, None, candidate(32000, top, dict(values, moment_targets=target), seed)


def rows_for(root: Path, stage: str):
    assert stage == "layers"
    rows = []
    for _, _, source, row in design(root):
        if source is None:
            rows.append(row)
        else:
            trial = root.parent / source / "trials" / row["id"]
            assert read(trial / "trial.json") == row and read(trial / "outcome.json")["status"] == "complete"
    assert len(rows) == len({row["id"] for row in rows}) == 272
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
            cells=CELLS,
            account=ACCOUNT,
        )
        print(len(rows_for(root, "layers")), "new assignments")
    else:
        drive(root, 1, 100, stages=("layers",), build_rows=rows_for, prefix="mom20", walltime="00:25:00")
