"""Full-budget, per-estimator tuning for the 8,192-vocabulary C4 momentum voters."""

import argparse
import csv
import itertools
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, ranked, read, write
from ca_momentum_study import arms, scopes
from ca_oracle_study import file_hash, seeds

VOCAB = 8192
TOPOS = ("cmp", "ring")
STAGES = ("screen", "refine", "finalists", "confirmation")
TUNE_SEEDS = (42, 43, 44)
KEYS = ("lr", "weight_decay", "beta1", "beta2")
GRID = (
    (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16),
    (0.025, 0.1, 0.2, 0.4, 0.8),
    (0.5, 0.81, 0.9, 0.948683298050514, 0.974003746425297),
    (0.81, 0.948683298050514, 0.986916281366002, 0.996712898272925, 0.999177209649191),
)
REFINE_GRID = tuple(
    (lower, *axis, upper)
    for lower, axis, upper in zip(
        (1 / 512, 0.0, 0.0, 0.5), GRID, (1 / 8, 1.6, 0.986916281366002, 0.999794238914572), strict=True
    )
)
PRECISIONS = ("fp32", *(f"{site}-{b}" for site in ("message", "recurrent") for b in (1, 2, 4, 8)))


def treatments(topology: str):
    return [f"{scope}-{label}" for scope in scopes(topology) for label in PRECISIONS]


def arm_name(row: dict):
    rec = row["values"]
    kind = rec["ca_vote_source"]
    return rec["ca_vote_scope"] + "-" + ("fp32" if kind == "momentum" else f"{kind}-{rec['ca_vote_bits']}")


def screen(base: dict, awc: dict):
    # Over F5, any two of the four columns form a bijection on the 25 design rows.
    for i, j in itertools.product(range(5), repeat=2):
        indexes = (i, j, (i + j) % 5, (i + 2 * j) % 5)
        yield dict(base, **{k: axis[q] for k, axis, q in zip(KEYS, GRID, indexes, strict=True)})
    yield base
    yield dict(base, **{k: awc[k] for k in KEYS})


def neighbors(recipe: dict):
    for k, grid in zip(KEYS, REFINE_GRID, strict=True):
        j = grid.index(recipe[k])
        for x in (grid[j - 1], grid[j + 1]):
            yield dict(recipe, **{k: x})


def rows_for(root: Path, stage: str):
    assert stage in STAGES
    frozen = read(root / "design.json")
    stages = {"screen": (), "refine": ("screen",), "finalists": ("screen", "refine"), "confirmation": ("finalists",)}
    prior = [r for s in stages[stage] for r in read(root / "manifests" / f"{s}.json")]
    unique = {}
    for topo in TOPOS:
        for name in treatments(topo):
            base = frozen["arms"][topo][name]
            seed_set = (42,)
            if stage == "screen":
                values = screen(base, frozen["awc"][topo])
            else:
                grouped = [r for r in prior if r["topology"] == topo and arm_name(r) == name]
                rank = ranked(root, grouped, list(TUNE_SEEDS) if stage == "confirmation" else [42])
                if not rank:
                    raise ValueError(f"No finite eligible recipe for {topo} {name} in {stage}")
                if stage == "refine":
                    values = [rec for parent in rank[:2] for rec in neighbors(parent)]
                elif stage == "finalists":
                    values = [*rank[:3], base]
                    seed_set = TUNE_SEEDS
                else:
                    values = rank[:1]
                    seed_set = seeds(VOCAB, topo)
            for rec in values:
                for s in seed_set:
                    row = candidate(VOCAB, topo, rec, s)
                    unique[row["id"]] = row
    return sorted(unique.values(), key=lambda r: r["id"])


def setup(root: Path):
    old = root.parent / "campaign"
    prior = root.parents[1] / "ca-adamw/oracles"
    history = prior / "momentum-vote/data"
    locked = read(history / "inputs.json")
    selection = read(prior / "data/selected-recipes.json")
    assert (
        file_hash(prior / "data/selected-recipes.json")
        == read(prior / "data/sha256.json")["data/selected-recipes.json"]
    )
    assert all(
        file_hash(history / k) == v
        for k, v in (
            (k, read(history / "sha256.json")["data/" + k])
            for k in ("trial-ledger.csv", "paired-seeds.csv", "inputs.json")
        )
    )
    prepare(root, locked["training"]["source_commit"], research_note=prior.parent / "CA-AdamW_Research_Note.pdf")
    frozen = {
        "arms": {},
        "awc": {},
        "screen_grid": dict(zip(KEYS, GRID, strict=True)),
        "refinement_grid": dict(zip(KEYS, REFINE_GRID, strict=True)),
    }
    trials = root / "trials"
    trials.mkdir(exist_ok=True)
    with (history / "trial-ledger.csv").open() as f:
        ledger = {r["trial"]: r for r in csv.DictReader(f)}
    for t in TOPOS:
        configs = arms(locked["design"]["anchors"][f"{VOCAB}-{t}"], t, 53)
        frozen["arms"][t] = {k: configs[k] for k in treatments(t)}
        frozen["awc"][t] = next(
            r["recipe"]
            for r in selection
            if (r["vocab"], r["topology"], r["regimen"], r["arm"]) == (VOCAB, t, "tuned", "awc")
        )
        for rec in frozen["arms"][t].values():
            for s in seeds(VOCAB, t):
                r = candidate(VOCAB, t, rec, s)
                src = old / "trials" / r["id"]
                assert (
                    read(src / "trial.json") == r
                    and file_hash(src / "outcome.json") == ledger[r["id"]]["outcome.json_sha256"]
                )
                dest = trials / r["id"]
                if dest.exists():
                    assert dest.resolve() == src.resolve()
                else:
                    dest.symlink_to(src, target_is_directory=True)
    path = root / "design.json"
    if path.exists():
        import json

        assert read(path) == json.loads(json.dumps(frozen))
    write(path, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "drive"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        setup(root)
    else:
        drive(root, 2, 112, stages=STAGES, build_rows=rows_for, prefix="vote8k", walltime="00:18:00")
