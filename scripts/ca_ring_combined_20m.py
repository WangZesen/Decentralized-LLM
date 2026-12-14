"""Pair strong transformer correction with weak embedding correction on the 20M ring."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read
from ca_message4_20m import ACCOUNT
from ca_message4_tuning import source_rows
from ca_ring_layer_tuning_20m import FRESH as REPLICATION

PRIOR = "ring-layer-tuning-20m"
FRESH = range(85, 117)
ARMS = ("strong", "combined", "split_local", "split_combined")


def recipes(root: Path):
    info = read(root / "inputs.json")
    prior = root.parents[1] / "ca-adamw" / PRIOR
    history = source_rows(prior, "inputs.json")
    assert isinstance(history, dict)
    assert info["account"] == history["training"]["account"] == ACCOUNT
    assert info["preset"] == "20m" and info["baselines"] == history["training"]["baselines"]
    (base,) = info["baselines"]
    assert (base["vocab"], base["topology"]) == (32000, "ring")
    strong = history["recipes"]["transformer_matrices"]["tuned"]
    weak = history["recipes"]["embedding"]["tuned"]
    for recipe in (strong, weak):
        assert recipe["name"] == "adamw" and recipe["moment_bits"] == 4 and recipe["moment_feedback"]
        assert recipe["moment_scope"] == "pair" and (recipe["lr"], recipe["weight_decay"]) == (1 / 64, 0.05)
    assert strong["moment_targets"] == "transformer_matrices" and weak["moment_targets"] == "embedding"
    assert (strong["moment_first_weight"], strong["moment_second_weight"]) == (1, 1)
    assert (weak["moment_first_weight"], weak["moment_second_weight"]) == (1 / 32, 1 / 16)

    def combine(betas: dict, enabled: bool):
        group = dict(
            beta1=betas["beta1"],
            beta2=betas["beta2"],
            first_weight=weak["moment_first_weight"] if enabled else 0.0,
            second_weight=weak["moment_second_weight"] if enabled else 0.0,
        )
        return dict(strong, moment_embedding=group)

    return dict(
        strong=strong,
        combined=combine(strong, True),
        split_local=combine(weak, False),
        split_combined=combine(weak, True),
        awc=history["recipes"]["transformer_matrices"]["awc"],
        embedding=weak,
        archived_strong=strong,
    )


def design(root: Path):
    for arm, recipe in recipes(root).items():
        if arm in ARMS:
            for seed in FRESH:
                yield "fresh", arm, None, candidate(32000, "ring", recipe, seed)
        if arm != "split_local":
            origin = PRIOR if arm in ("archived_strong", "embedding", "awc") else None
            for seed in REPLICATION:
                yield "replication", arm, origin, candidate(32000, "ring", recipe, seed)


def rows_for(root: Path, stage: str):
    assert stage == "combined"
    rows = []
    for _, _, origin, row in design(root):
        if origin is None:
            rows.append(row)
        else:
            trial = root.parent / origin / "trials" / row["id"]
            assert read(trial / "trial.json") == row and read(trial / "outcome.json")["status"] == "complete"
    assert len(rows) == len({row["id"] for row in rows}) == 176
    return sorted(rows, key=lambda row: row["id"])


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
        print(len(rows_for(root, "combined")), "new assignments")
    else:
        drive(root, 1, 112, stages=("combined",), build_rows=rows_for, prefix="ring", walltime="00:25:00")
