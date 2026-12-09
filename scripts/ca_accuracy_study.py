"""Frozen hard-gate sign-accuracy experiment and seed-matched historical controls."""

import argparse
import csv
from pathlib import Path

from ca_adamw_study import CELLS, candidate, drive, prepare, read, write
from ca_oracle_study import file_hash, seeds
from ca_sign_study import FIXED, reports, settings

GRID = (0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 0.95, 1.0)
FRACTIONS = (0.0, 0.5, 0.9)
PRIMARY = (
    ("off", "independent-0.5"),
    ("independent-0.5", "shared-0.5"),
    ("shared-0.5", "perfect"),
    ("matched_vote", "vote"),
    ("vote", "perfect"),
)


def arms(anchor: dict, seed: int):
    def recipe(source: str, p: float = 1.0):
        return dict(anchor["ca"], lr=FIXED, ca_oracle="sign_accuracy", ca_sign_source=source, ca_sign_accuracy=p)

    values = {"off": anchor["off"], "perfect": settings(anchor, "sign", FIXED, 0.0)}
    for p in GRID[:-1]:
        values[f"shared-{p:g}"] = recipe("shared", p)
        if p > 0:
            values[f"independent-{p:g}"] = recipe("independent", p)
    values.update(vote=recipe("vote"), matched_vote=recipe("matched_vote"))
    if seed in (53, 54, 55):
        values.update(off_replay=recipe("identity"), perfect_replay=recipe("shared"))
    return values


def curve_arm(source: str, p: float):
    if p == 1:
        return "perfect"
    return f"{'shared' if p == 0 else source}-{p:g}"


def rows_for(root: Path, stage: str):
    assert stage == "confirmation"
    anchors = read(root / "accuracy-inputs.json")["anchors"]
    rows = [
        candidate(v, t, rec, s) for v, t in CELLS for s in seeds(v, t) for rec in arms(anchors[f"{v}-{t}"], s).values()
    ]
    assert len(rows) == len({row["id"] for row in rows}) == 1384
    return sorted(rows, key=lambda x: (-x["vocab"], x["id"]))


def setup(root: Path, revision: str):
    history = reports(root) / "sign-only/data"
    campaign = root.parents[1] / "ca-sign/campaign"
    catalog = read(history / "sha256.json")
    files = ("trial-ledger.csv", "paired-seeds.csv", "inputs.json", "selected-recipes.json")
    hashes = {name: file_hash(history / name) for name in files}
    assert all(catalog["data/" + name] == sha for name, sha in hashes.items())
    with (history / "trial-ledger.csv").open() as stream:
        ledger = {r["trial"]: r for r in csv.DictReader(stream)}
    anchors = read(history / "inputs.json")["controls"]["anchors"]
    frozen = dict(anchors=anchors, historical_sha256=hashes, grid=GRID, fractions=FRACTIONS, primary=PRIMARY)
    prepare(root, revision, research_note=reports(root).parent / "CA-AdamW_Research_Note.pdf")
    path = root / "accuracy-inputs.json"
    if path.exists():
        import json

        assert read(path) == json.loads(json.dumps(frozen))
    write(path, frozen)
    trials = root / "trials"
    trials.mkdir(exist_ok=True)
    for row in rows_for(root, "confirmation"):
        if row["values"].get("ca_oracle") == "sign_accuracy":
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
        drive(root, 2, 112, stages=("confirmation",), build_rows=rows_for, prefix="accuracy", walltime="00:25:00")
