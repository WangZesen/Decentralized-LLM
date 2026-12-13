"""Transfer the complete graph's quarter-weight temporary v blend to the one-peer ring."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read
from ca_message4_20m import ACCOUNT
from ca_precision_oracles_20m import SEEDS

CELLS = [(32000, topology) for topology in ("sync", "cmp", "ring")]


def design(root: Path):
    inputs = read(root / "inputs.json")
    assert inputs["account"] == ACCOUNT and inputs["preset"] == "20m"
    assert [(b["vocab"], b["topology"]) for b in inputs["baselines"]] == CELLS
    assert len({b["cache"] for b in inputs["baselines"]}) == 1
    for b in inputs["baselines"]:
        topology = b["topology"]
        values = {k.removeprefix("optimizer."): x for k, x in b["winner"]["values"].items()}
        base = dict(name="adamw", **values)
        recipes: dict[str, dict] = {"sync" if topology == "sync" else "awc": base}
        if topology != "sync":
            for arm, eta in (("full", 1.0), ("quarter", 0.25)):
                recipes[arm] = dict(
                    base,
                    moment_first_weight=0.5,
                    moment_second_weight=eta,
                    moment_scope="pair" if topology == "ring" else "global",
                    moment_feedback=True,
                    moment_bits=4,
                )
        for arm, settings in recipes.items():
            for seed in SEEDS:
                yield arm, candidate(b["vocab"], topology, settings, seed)


def rows_for(root: Path, stage: str):
    assert stage == "transfer"
    rows = [r for arm, r in design(root) if arm == "sync" or (r["topology"] == "ring" and arm == "quarter")]
    assert len(rows) == len({r["id"] for r in rows}) == 2 * len(SEEDS)
    return rows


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
        print(len(rows_for(root, "transfer")), "new assignments")
    else:
        drive(root, 1, 32, stages=("transfer",), build_rows=rows_for, prefix="ring-20m", walltime="00:35:00")
