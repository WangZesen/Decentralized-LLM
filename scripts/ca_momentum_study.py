"""Frozen confirmations of pooled momentum and quantized votes on eight packed workers."""

import argparse
import csv
from pathlib import Path

from ca_accuracy_study import arms as historical_arms
from ca_adamw_study import CELLS, candidate, drive, prepare, read, write
from ca_oracle_study import file_hash, seeds
from ca_sign_study import FIXED, reports

BITS = (1, 2, 4, 8)
SITES = ("message", "recurrent")


def scopes(topology: str):
    return ("global", "pair") if topology == "ring" else ("global",)


def arms(anchor: dict, topo: str, seed: int):
    old = historical_arms(anchor, seed)
    recipes = dict(off=old["off"], perfect=old["perfect"])
    recipes["global-count"] = old["vote"]
    for scope in scopes(topo):
        for label, src, bits in [
            ("fp32", "momentum", 32),
            ("direction", "direction", 32),
            *([("count", "count", 32)] if scope == "pair" else []),
            *((f"{site}-{b}", site, b) for site in SITES for b in BITS),
        ]:
            recipes[f"{scope}-{label}"] = dict(
                anchor["ca"],
                lr=FIXED,
                ca_oracle="momentum_vote",
                ca_vote_scope=scope,
                ca_vote_source=src,
                ca_vote_bits=bits,
            )
    return recipes


def rows_for(root: Path, stage: str):
    assert stage == "confirmation"
    anchors = read(root / "momentum-inputs.json")["anchors"]
    rows = [
        candidate(v, t, rec, s)
        for v, t in CELLS
        for s in seeds(v, t)
        for rec in arms(anchors[f"{v}-{t}"], t, s).values()
    ]
    assert len(rows) == len({row["id"] for row in rows}) == 1568
    return sorted(rows, key=lambda x: (-x["vocab"], x["id"]))


def setup(root: Path, revision: str):
    history = reports(root) / "sign-accuracy/data"
    campaign = root.parents[1] / "ca-accuracy/campaign"
    catalog = read(history / "sha256.json")
    files = ("trial-ledger.csv", "paired-seeds.csv", "inputs.json", "geometry.csv")
    hashes = {name: file_hash(history / name) for name in files}
    assert all(catalog["data/" + name] == sha for name, sha in hashes.items())
    with (history / "trial-ledger.csv").open() as stream:
        ledger = {r["trial"]: r for r in csv.DictReader(stream)}
    anchors = read(history / "inputs.json")["design"]["anchors"]
    frozen = dict(
        anchors=anchors, historical_sha256=hashes, bits=list(BITS), sites=list(SITES), retention=0.9, family=156
    )
    prepare(root, revision, research_note=reports(root).parent / "CA-AdamW_Research_Note.pdf")
    path = root / "momentum-inputs.json"
    assert not path.exists() or read(path) == frozen
    write(path, frozen)
    trials = root / "trials"
    trials.mkdir(exist_ok=True)
    for row in rows_for(root, "confirmation"):
        if row["values"].get("ca_oracle") == "momentum_vote":
            continue
        uid = row["id"]
        src = campaign / "trials" / uid
        assert read(src / "trial.json") == row and file_hash(src / "outcome.json") == ledger[uid]["outcome.json_sha256"]
        dest = trials / uid
        if dest.exists():
            assert dest.resolve() == src.resolve()
        else:
            dest.symlink_to(src, target_is_directory=True)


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
        drive(root, 2, 112, stages=("confirmation",), build_rows=rows_for, prefix="momentum", walltime="00:25:00")
