"""Independently tune four-bit moment exchange for two groups of ring tensors."""

import argparse
from itertools import product
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, ranked, read
from ca_message4_20m import ACCOUNT
from ca_momentum_tuning import KEYS
from ca_precision_oracles_20m import SEEDS as HISTORICAL

TARGETS = ("transformer_matrices", "embedding")
STAGES = ("screen", "refine", "finalists", "confirmation")
SELECTION = range(43, 47)
FRESH = range(69, 85)
STRENGTHS = ((0.5, 1.0), (0.5, 0.25), (0.125, 1.0), (0.125, 0.25), (1 / 32, 1 / 16), (1.0, 1.0))
AXES = {
    "lr": (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16),
    "weight_decay": (0.0, 0.025, 0.05, 0.1, 0.2),
    "moment_first_weight": (1 / 128, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0),
    "moment_second_weight": (1 / 64, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0),
}
BETAS = (
    (0.9, 0.948683298050514, 0.974003746425297, 0.986916281366002),
    (0.996712898272925, 0.999177209649191, 0.999794238914572, round(0.9 ** (1 / 1024), 15)),
)


def awc(root: Path):
    info = read(root / "inputs.json")
    assert info["account"] == ACCOUNT and info["preset"] == "20m"
    (base,) = info["baselines"]
    assert (base["vocab"], base["topology"]) == (32000, "ring")
    params = {k.removeprefix("optimizer."): x for k, x in base["winner"]["values"].items()}
    assert set(params) == set(KEYS)
    return dict(name="adamw", **params)


def original(base: dict, target: str):
    return dict(
        base,
        moment_targets=target,
        moment_scope="pair",
        moment_feedback=True,
        moment_bits=4,
        moment_first_weight=0.5,
        moment_second_weight=1.0,
    )


def screen(start: dict):
    for lr, wd, (alpha, eta) in product(AXES["lr"][1:4], AXES["weight_decay"][1:4], STRENGTHS):
        yield dict(start, lr=lr, weight_decay=wd, moment_first_weight=alpha, moment_second_weight=eta)


def refine(order: list[dict]):
    # Explore two promising strengths even when the best two optimizers share a strength.
    seen = set()
    for recipe in order:
        pair = recipe["moment_first_weight"], recipe["moment_second_weight"]
        if pair in seen:
            continue
        seen.add(pair)
        for beta1, beta2 in product(*BETAS):
            yield dict(recipe, beta1=beta1, beta2=beta2)
        for key, axis in AXES.items():
            pos = axis.index(recipe[key])
            for i in (pos - 1, pos + 1):
                if 0 <= i < len(axis):
                    yield dict(recipe, **{key: axis[i]})
        if len(seen) == 2:
            break


def ranking(root: Path, target: str, stages: tuple[str, ...], seeds: list[int]):
    group = [
        row
        for stage in stages
        for row in read(root / "manifests" / f"{stage}.json")
        if row["values"]["moment_targets"] == target
    ]
    order = ranked(root, group, seeds)
    if not order:
        raise ValueError(f"No finite eligible recipe for {target} in {stages}")
    return order


def controls(root: Path, target: str):
    base = awc(root)
    winner = ranking(root, target, ("finalists",), list(SELECTION))[0]
    matched = dict(name="adamw", **{k: winner[k] for k in KEYS})
    return {
        "awc": base,
        "initial": original(base, target),
        "matched_awc": matched,
        "optimizer_only": original(matched, target),
        "tuned": winner,
    }


def rows_for(root: Path, stage: str):
    base = awc(root)
    earlier = {row["id"] for prev in STAGES[: STAGES.index(stage)] for row in read(root / "manifests" / f"{prev}.json")}
    unique = {}
    for target in TARGETS:
        start = original(base, target)
        if stage == "screen":
            pairs = product(screen(start), [42])
        elif stage == "refine":
            pairs = product(refine(ranking(root, target, ("screen",), [42])), [42])
        elif stage == "finalists":
            top = ranking(root, target, ("screen", "refine"), [42])[:6]
            pairs = product([*top, start], SELECTION)
        else:
            recipes = controls(root, target)
            pairs = list(product(recipes.values(), FRESH))
            if recipes["tuned"] != start:
                pairs.extend(product([recipes["tuned"]], HISTORICAL))
        for settings, seed in pairs:
            row = candidate(32000, "ring", settings, seed)
            if row["id"] not in earlier:
                unique[row["id"]] = row
    return sorted(unique.values(), key=lambda r: r["id"])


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
        print(len(rows_for(root, "screen")), "screen assignments")
    else:
        drive(root, 1, 112, stages=STAGES, build_rows=rows_for, prefix="ring-lt", walltime="00:25:00")
