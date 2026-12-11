"""Tune 4-bit momentum votes at 20M and confirm against tuned and recipe-matched AWC."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read, write
from ca_message4_tuning import VOCAB, source_rows
from ca_message4_tuning import rows_for as vote_rows
from ca_momentum_tuning import KEYS, REFINE_GRID, STAGES, TOPOS

ACCOUNT = "naiss2026-3-205-gpu"


def setup(root: Path, revision: str):
    prior = root.parents[1] / "ca-adamw/oracles/momentum-vote/tuning-32000-message4"
    selected = source_rows(prior, "selections.csv")
    history = source_rows(prior, "inputs.json")["design"]
    prepare(
        root,
        revision,
        research_note=root.parents[1] / "ca-adamw/CA-AdamW_Research_Note.pdf",
        cells=[(VOCAB, t) for t in TOPOS],
        preset="20m",
        account=ACCOUNT,
    )
    inputs = read(root / "inputs.json")
    design = {}
    for baseline in inputs["baselines"]:
        topo = baseline["topology"]
        awc = {k.split(".")[1]: v for k, v in baseline["winner"]["values"].items()}
        design[topo] = {}
        for record in (r for r in selected if r["topology"] == topo):
            arm = record["arm"]
            base = dict(history[topo][arm]["base"], **{k: float(record[k]) for k in KEYS})
            lower_lr = dict(base, lr=base["lr"] / 2)
            axes = {k: sorted({*axis, awc[k], base[k], lower_lr[k]}) for k, axis in zip(KEYS, REFINE_GRID, strict=True)}
            design[topo][arm] = dict(base=base, awc=dict(name="adamw", **awc), transfer=lower_lr, refinement_grid=axes)
    path = root / "design.json"
    if path.exists() and read(path) != design:
        raise ValueError(f"{path} differs from the frozen design")
    write(path, design)


def rows_for(root: Path, stage: str):
    votes = vote_rows(root, stage)
    if stage != "confirmation":
        return votes
    design = read(root / "design.json")
    unique = {r["id"]: r for r in votes}
    for r in votes:
        settings = r["values"]
        topo = r["topology"]
        reference = design[topo][settings["ca_vote_scope"] + "-message-4"]["awc"]
        matched = dict(name="adamw", **{k: settings[k] for k in KEYS})
        for recipe in (reference, matched):
            row = candidate(VOCAB, topo, recipe, r["seed"])
            unique[row["id"]] = row
    return sorted(unique.values(), key=lambda r: r["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "drive"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        setup(root, args.revision)
    else:
        drive(root, 1, 112, stages=STAGES, build_rows=rows_for, prefix="msg4-20m", walltime="00:35:00")
