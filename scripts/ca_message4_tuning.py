"""Full-budget tuning for 32K-vocabulary, four-bit momentum messages."""

import argparse
import csv
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, ranked, read, write
from ca_momentum_study import arms, scopes
from ca_momentum_tuning import KEYS, REFINE_GRID, STAGES, TOPOS, TUNE_SEEDS, arm_name, screen
from ca_oracle_study import file_hash, seeds

VOCAB = 32000


def source_rows(folder: Path, name: str):
    manifest = read(folder / "data/sha256.json")
    path = folder / "data" / name
    assert file_hash(path) == manifest["data/" + name]
    if path.suffix == ".csv":
        with path.open() as stream:
            return list(csv.DictReader(stream))
    return read(path)


def setup(root: Path):
    reports = root.parents[1] / "ca-adamw/oracles"
    history = reports / "momentum-vote"
    locked = source_rows(history, "inputs.json")
    baseline = source_rows(reports, "selected-recipes.json")
    transferred = source_rows(history / "tuning-8192", "selections.csv")
    historical = {r["trial"]: r for r in source_rows(history, "trial-ledger.csv")}
    prepare(root, locked["training"]["source_commit"], research_note=reports.parent / "CA-AdamW_Research_Note.pdf")
    dest = root / "trials"
    dest.mkdir(exist_ok=True)
    design = {}
    for topo in TOPOS:
        awc = next(
            r["recipe"]
            for r in baseline
            if (r["vocab"], r["topology"], r["regimen"], r["arm"]) == (VOCAB, topo, "tuned", "awc")
        )
        recipes = arms(locked["design"]["anchors"][f"{VOCAB}-{topo}"], topo, 53)
        design[topo] = {}
        for scope in scopes(topo):
            arm = scope + "-message-4"
            base = recipes[arm]
            old = next(r for r in transferred if (r["topology"], r["arm"]) == (topo, arm))
            transfer = dict(base, **{k: float(old[k]) for k in KEYS})
            grid = {}
            for k, axis in zip(KEYS, REFINE_GRID, strict=True):
                values = {*axis, awc[k], transfer[k], base[k]}
                if k == "beta2" and awc[k] >= axis[-1]:
                    values.add(awc[k] ** 0.25)
                grid[k] = sorted(values)
            design[topo][arm] = dict(base=base, awc=awc, transfer=transfer, refinement_grid=grid)
            for s in seeds(VOCAB, topo):
                row = candidate(VOCAB, topo, base, s)
                uid = row["id"]
                origin = root.parent / "campaign/trials" / uid
                assert read(origin / "trial.json") == row
                assert file_hash(origin / "outcome.json") == historical[uid]["outcome.json_sha256"]
                target = dest / uid
                if target.exists():
                    assert target.resolve() == origin.resolve()
                else:
                    target.symlink_to(origin, target_is_directory=True)
    path = root / "design.json"
    assert not path.exists() or read(path) == design
    write(path, design)


def rows_for(root: Path, stage: str):
    assert stage in STAGES
    design = read(root / "design.json")
    dependencies = {
        "screen": (),
        "refine": ("screen",),
        "finalists": ("screen", "refine"),
        "confirmation": ("finalists",),
    }
    prior = [r for s in dependencies[stage] for r in read(root / "manifests" / f"{s}.json")]
    unique = {}
    for topo, arms_by_name in design.items():
        for arm, options in arms_by_name.items():
            base = options["base"]
            assert (
                arm == arm_name({"values": base}) and base["ca_vote_source"] == "message" and base["ca_vote_bits"] == 4
            )
            seeds_to_run = [42]
            if stage == "screen":
                values = [*screen(base, options["awc"]), options["transfer"]]
            else:
                eligible = [r for r in prior if r["topology"] == topo and arm_name(r) == arm]
                rank = ranked(root, eligible, list(TUNE_SEEDS) if stage == "confirmation" else [42])
                if not rank:
                    raise RuntimeError(f"No finite eligible recipe for {topo}/{arm} in {stage}")
                if stage == "refine":
                    values = []
                    for parent in rank[:2]:
                        for k, axis in options["refinement_grid"].items():
                            i = axis.index(parent[k])
                            values.extend(dict(parent, **{k: axis[j]}) for j in (i - 1, i + 1) if 0 <= j < len(axis))
                elif stage == "finalists":
                    values = [*rank[:3], base]
                    seeds_to_run = list(TUNE_SEEDS)
                else:
                    values = rank[:1]
                    seeds_to_run = list(seeds(VOCAB, topo))
            for recipe in values:
                for s in seeds_to_run:
                    row = candidate(VOCAB, topo, recipe, s)
                    unique[row["id"]] = row
    return sorted(unique.values(), key=lambda r: r["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "drive"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        setup(root)
    else:
        drive(root, 1, 84, stages=STAGES, build_rows=rows_for, prefix="msg4-32k", walltime="00:18:00")
