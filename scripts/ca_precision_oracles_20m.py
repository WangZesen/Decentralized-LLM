"""Controlled 20M comparison of momentum-message precision and teacher oracles."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, prepare, read, write
from ca_message4_20m import ACCOUNT
from ca_message4_tuning import VOCAB, source_rows

PRIOR = "tuning-20m-32000-message4"
SEEDS = range(53, 69)
SCOPES = (("cmp", "global"), ("ring", "global"), ("ring", "pair"))


def setup(root: Path):
    prior = root.parents[1] / "ca-adamw/oracles/momentum-vote" / PRIOR
    training = source_rows(prior, "inputs.json")["training"]
    pairs = source_rows(prior, "paired-seeds.csv")
    old_root = root.parent / PRIOR
    assert training["account"] == ACCOUNT and training["preset"] == "20m"
    prepare(
        root,
        training["source_commit"],
        research_note=prior.parents[2] / "CA-AdamW_Research_Note.pdf",
        preset="20m",
        cells=[(VOCAB, "cmp"), (VOCAB, "ring")],
        account=ACCOUNT,
    )
    assert read(root / "inputs.json") == training
    design = {}
    for topo, scope in SCOPES:
        baseline = [r for r in pairs if (r["topology"], r["scope"]) == (topo, scope)]
        assert sorted(int(r["seed"]) for r in baseline) == list(SEEDS)
        settings = read(old_root / "trials" / baseline[0]["vote_trial"] / "trial.json")["values"]
        for r in baseline:
            assert candidate(VOCAB, topo, settings, int(r["seed"]))["id"] == r["vote_trial"]
        assert settings["ca_vote_source"] == "message" and settings["ca_vote_bits"] == 4
        assert settings["ca_vote_scope"] == scope and settings["ca_oracle"] == "momentum_vote"
        group = design.setdefault(topo, {})
        group[scope + "-8bit"] = dict(settings, ca_vote_bits=8)
        group[scope + "-fp32"] = dict(settings, ca_vote_source="momentum", ca_vote_bits=32)
        shared = {k: v for k, v in settings.items() if not k.startswith("ca_vote_")}
        oracles = {
            "teacher-sign": dict(shared, ca_oracle="teacher_sign", ca_sign_mismatch=0.0),
            "teacher-projection": dict(shared, ca_oracle="projection", ca_oracle_floor="zero"),
        }
        for name, recipe in oracles.items():
            assert group.setdefault(name, recipe) == recipe  # Both ring scopes used identical settings.
    path = root / "design.json"
    if path.exists() and read(path) != design:
        raise ValueError(f"{path} differs from the frozen design")
    write(path, design)


def rows_for(root: Path, stage: str):
    assert stage == "confirmation"
    design = read(root / "design.json")
    rows = [
        candidate(VOCAB, topo, recipe, seed)
        for topo, group in design.items()
        for recipe in group.values()
        for seed in SEEDS
    ]
    assert len(rows) == len({row["id"] for row in rows}) == 160
    return sorted(rows, key=lambda row: row["id"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "drive"))
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        setup(root)
    else:
        drive(
            root, 1, 160, stages=("confirmation",), build_rows=rows_for, prefix="prec-oracle-20m", walltime="00:25:00"
        )
