"""Frozen recipes, independent tuning, and fresh-seed confirmation for packed CA oracles."""

import argparse
import hashlib
import itertools
from pathlib import Path

import yaml
from ca_adamw_study import CELLS, candidate, drive, prepare, ranked, read, write

ARMS = ("estimated", "pooled_lag", "pooled", "worker", "unrestricted", "projection")
STAGES = ("pilot", "screen", "finalists", "holdout")


def file_hash(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze_inputs(root: Path, revision: str):
    runs = root.parents[1]
    prepare(root, revision, research_note=runs / "ca-adamw/CA-AdamW_Research_Note.pdf")
    selected = runs / "ca-adamw/results/selected-recipes.json"
    frozen = read(selected)
    recipes = {}
    sources = {str(selected.relative_to(runs)): file_hash(selected)}
    for vocab, topo in CELLS:
        ca = next(x["recipe"] for x in frozen if (x["vocab"], x["topology"], x["arm"]) == (vocab, topo, "CA"))
        awc = next(x["recipe"] for x in frozen if (x["vocab"], x["topology"], x["arm"]) == (vocab, topo, "Tuned AWC"))
        off = {k: v for k, v in ca.items() if not k.startswith("ca_")} | {"name": "adamw"}
        sync_path = (
            runs
            / "r-tuning"
            / ("10m-sync-8w-local-clip-512c-128bs-20tpp-lr-wd-betas-warmup4" + ("-bpe8192" if vocab == 8192 else ""))
            / "winner.yaml"
        )
        source = yaml.safe_load(sync_path.read_text())["optimizer"]
        assert source["sync_update"] == "local_clip"
        sync = {k: source[k] for k in ("lr", "weight_decay", "beta1", "beta2", "eps", "grad_clip")} | {
            "name": "ca_adamw",
            "ca_oracle": "sync",
        }
        recipes[f"{vocab}-{topo}"] = {
            "awc": awc,
            "off": off,
            "sync": sync,
            "estimated": ca,
            **{a: dict(ca, ca_oracle=a) for a in ARMS[1:]},
        }
        sources[str(sync_path.relative_to(runs))] = file_hash(sync_path)
    inputs = dict(recipes=recipes, sources=sources)
    path = root / "oracle-inputs.json"
    if path.exists() and read(path) != inputs:
        raise ValueError("oracle inputs changed")
    write(path, inputs)


def seeds(vocab: int, topo: str):
    return range(53, 85 if (vocab, topo) == (8192, "ring") else 69)


def contenders(root: Path, stage: str, vocab: int, topo: str, arm: str):
    rows = read(root / "manifests" / f"{stage}.json")
    return [
        r for r in rows if (r["vocab"], r["topology"], r["values"].get("ca_oracle", "estimated")) == (vocab, topo, arm)
    ]


def selected(root: Path, vocab: int, topo: str, arm: str):
    return ranked(root, contenders(root, "finalists", vocab, topo, arm), [42, 43, 44])[0]


def rows_for(root: Path, stage: str):
    inputs = read(root / "oracle-inputs.json")["recipes"]
    unique = {}

    def add(vocab: int, topo: str, recipe: dict, seed: int):
        row = candidate(vocab, "cmp" if recipe.get("ca_oracle") == "sync" else topo, recipe, seed)
        unique[row["id"]] = row

    for vocab, topo in CELLS:
        recipes = inputs[f"{vocab}-{topo}"]
        if stage == "pilot":
            if (vocab, topo) in ((8192, "cmp"), (32000, "ring")):
                for arm in (*ARMS, "sync"):
                    add(vocab, topo, recipes[arm], 42)
        elif stage == "screen":
            for arm, lr, gamma in itertools.product(ARMS, (0.5, 1, 2), (0.25, 0.5, 1.0)):
                recipe = recipes[arm]
                add(vocab, topo, dict(recipe, lr=lr * recipe["lr"], ca_gamma=gamma), 42)
        elif stage == "finalists":
            for arm in ARMS:
                finalists = ranked(root, contenders(root, "screen", vocab, topo, arm), [42])[:3]
                if not finalists:
                    raise ValueError(f"all settings diverged: {vocab} {topo} {arm}")
                if arm == "estimated":
                    finalists.append(recipes[arm])
                for config, seed in itertools.product(finalists, (42, 43, 44)):
                    add(vocab, topo, config, seed)
        elif stage == "holdout":
            settings = list(recipes.values()) + [selected(root, vocab, topo, a) for a in ARMS]
            for config, seed in itertools.product(settings, seeds(vocab, topo)):
                add(vocab, topo, config, seed)
        else:
            raise ValueError(stage)
    return list(unique.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "drive"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--cap", type=int, default=80)
    parser.add_argument("--group", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        freeze_inputs(root, args.revision)
    else:
        drive(root, args.group, args.cap, stages=STAGES, build_rows=rows_for, prefix="oracle", walltime="00:20:00")
