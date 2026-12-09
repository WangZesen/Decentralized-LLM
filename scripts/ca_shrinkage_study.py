"""Paired multiplier-floor study with explicit provenance for reused floor-one controls."""

import argparse
import csv
import itertools
import json
from pathlib import Path

from ca_adamw_study import CELLS, candidate, drive, prepare, ranked, read, write
from ca_oracle_study import file_hash, seeds

METHODS = ("projection", "worker")
FLOORS = ("one", "reciprocal", "zero")
STAGES = ("screen", "finalists", "holdout")
ANCHORS = ("original", "wide")


def freeze(root: Path, revision: str):
    runs = root.parents[1]
    prior = runs / "ca-oracles/campaign"
    data = runs / "ca-adamw/oracles/data"
    prepare(root, revision, research_note=runs / "ca-adamw/CA-AdamW_Research_Note.pdf")
    files = ("selected-recipes.json", "trial-ledger.csv", "inputs.json")
    hashes = read(data / "sha256.json")
    for f in files:
        assert file_hash(data / f) == hashes["data/" + f]
    recipes = read(data / files[0])
    anchors = {}
    for vocab, topo in CELLS:
        anchors[f"{vocab}-{topo}"] = {
            label: next(
                r["recipe"]
                for r in recipes
                if (r["vocab"], r["topology"], r["arm"], r["regimen"]) == (vocab, topo, "projection", regimen)
            )
            for label, regimen in zip(ANCHORS, ("fixed", "tuned"), strict=True)
        }
    inputs = dict(
        anchors=anchors,
        historical_sha256={f: hashes["data/" + f] for f in files},
        historical_commit=read(data / "inputs.json")["training"]["source_commit"],
    )
    locked = root / "shrink-inputs.json"
    if locked.exists() and read(locked) != inputs:
        raise ValueError("shrinkage campaign inputs changed")
    write(locked, inputs)
    trials = root / "trials"
    trials.mkdir(exist_ok=True)
    with (data / "trial-ledger.csv").open() as stream:
        for record in csv.DictReader(stream):
            if record["mode"] not in METHODS:
                continue
            row = candidate(int(record["vocab"]), record["topology"], json.loads(record["values"]), int(record["seed"]))
            archived = prior / "trials" / row["id"]
            assert row["id"] == record["trial"] and read(archived / "trial.json") == row
            assert file_hash(archived / "outcome.json") == record["outcome.json_sha256"]
            assert record["source"] == inputs["historical_commit"]
            dest = trials / row["id"]
            if dest.exists():
                assert dest.resolve() == archived.resolve()
            else:
                dest.symlink_to(archived, target_is_directory=True)


def with_floor(recipe: dict, method: str, floor: str) -> dict:
    values = dict(recipe, ca_oracle=method)
    if floor != "one":
        values["ca_oracle_floor"] = floor
    return values


def rank_arm(root: Path, stage: str, vocab: int, topo: str, method: str, floor: str):
    rows = [
        r
        for r in read(root / "manifests" / f"{stage}.json")
        if (r["vocab"], r["topology"], r["values"]["ca_oracle"], r["values"].get("ca_oracle_floor", "one"))
        == (vocab, topo, method, floor)
    ]
    settings = ranked(root, rows, [42] if stage == "screen" else [42, 43, 44])
    if not settings:
        raise ValueError(f"No finite recipes for {stage} {vocab} {topo} {method} {floor}")
    return settings


def rows_for(root: Path, stage: str):
    anchors = read(root / "shrink-inputs.json")["anchors"]
    unique = {}
    for (vocab, topo), method, floor in itertools.product(CELLS, METHODS, FLOORS):
        frozen = anchors[f"{vocab}-{topo}"]
        base = with_floor(frozen["original"], method, floor)
        if stage == "screen":
            settings = [
                dict(base, lr=base["lr"] * factor, ca_gamma=g)
                for factor, g in itertools.product((0.5, 1.0, 2.0), (0.25, 0.5, 1.0))
            ]
            seed_ids = [42]
        elif stage == "finalists":
            settings = rank_arm(root, "screen", vocab, topo, method, floor)[:3]
            seed_ids = [42, 43, 44]
        elif stage == "holdout":
            settings = [
                base,
                with_floor(frozen["wide"], method, floor),
                rank_arm(root, "finalists", vocab, topo, method, floor)[0],
            ]
            seed_ids = seeds(vocab, topo)
        else:
            raise ValueError(stage)
        for setting, seed in itertools.product(settings, seed_ids):
            row = candidate(vocab, topo, setting, seed)
            unique[row["id"]] = row
    # Start the largest models and teacher evaluations early to balance the array.
    return sorted(unique.values(), key=lambda r: (-r["vocab"], r["values"]["ca_oracle"] != "projection", r["id"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "drive"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--cap", type=int, default=112)
    parser.add_argument("--group", type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        freeze(root, args.revision)
    else:
        drive(root, args.group, args.cap, stages=STAGES, build_rows=rows_for, prefix="shrink")
