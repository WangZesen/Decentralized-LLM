"""Screen direct moment corrections on tuned 20M AWC and confirm at three precisions."""

import argparse
from collections.abc import Iterable
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, ranked, read
from ca_message4_20m import ACCOUNT
from ca_precision_oracles_20m import SCOPES, SEEDS

STAGES = ("screen", "refine", "confirmation")
VOCAB = 32000


def ordinary(recipe: dict):
    return {k: v for k, v in recipe.items() if not k.startswith("moment_")}


def rows_for(root: Path, stage: str):
    inputs = read(root / "inputs.json")
    unique = {}
    for topo, scope in SCOPES:
        baseline = next(b for b in inputs["baselines"] if b["topology"] == topo)
        base = dict(name="adamw", **{k.removeprefix("optimizer."): v for k, v in baseline["winner"]["values"].items()})

        def add(recipe: dict, seeds: Iterable[int], topo: str = topo):
            for seed in seeds:
                row = candidate(VOCAB, topo, recipe, seed)
                unique[row["id"]] = row

        def prior(name: str, seeds: list[int], topo: str = topo, scope: str = scope):
            manifest = read(root / "manifests" / f"{name}.json")
            return ranked(
                root, [r for r in manifest if r["topology"] == topo and r["values"].get("moment_scope") == scope], seeds
            )

        if stage == "screen":
            for strength in (0.0625, 0.5):
                for feedback in (False, True):
                    for variance in (0.0, 1.0):
                        add(
                            dict(
                                base,
                                moment_first_weight=strength,
                                moment_feedback=feedback,
                                moment_second_weight=variance,
                                moment_bits=4,
                                moment_scope=scope,
                            ),
                            [42],
                        )
            for variance in (0.25, 1.0):
                add(
                    dict(
                        base,
                        moment_first_weight=0.0,
                        moment_feedback=False,
                        moment_second_weight=variance,
                        moment_bits=4,
                        moment_scope=scope,
                    ),
                    [42],
                )
            add(base, [42])
        elif stage == "refine":
            winners = prior("screen", [42])[:3]
            if not winners:
                raise RuntimeError(f"No finite screen recipe for {topo} {scope}")
            for recipe in winners:
                add(recipe, (43, 44, 45))
            winner = winners[0]
            for update in (dict(lr=winner["lr"] / 2), dict(beta2=winner["beta2"] ** 2)):
                add(dict(winner, **update), (43, 44, 45))
        elif stage == "confirmation":
            winner = prior("refine", [43, 44, 45])[0]
            for bits in (4, 8, 32):
                add(dict(winner, moment_bits=bits), SEEDS)
            # Original tuned controls already exist on these seeds.
            if ordinary(winner) != base:
                add(ordinary(winner), SEEDS)
        else:
            raise ValueError(stage)
    return sorted(unique.values(), key=lambda row: row["id"])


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
            cells=[(VOCAB, "cmp"), (VOCAB, "ring")],
            account=ACCOUNT,
        )
    else:
        drive(root, 1, 80, stages=STAGES, build_rows=rows_for, prefix="moment-20m", walltime="00:35:00")
