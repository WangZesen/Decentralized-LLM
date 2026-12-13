"""Remove individual correction components from the selected four-bit recipe."""

import argparse
from pathlib import Path

from ca_adamw_study import candidate, drive, read
from ca_moment_correction_20m import SCOPES

SEEDS = range(53, 61)


def alternatives(recipe: dict):
    first, second = recipe["moment_first_weight"], recipe["moment_second_weight"]
    if first and second:
        yield "remove first", dict(recipe, moment_first_weight=0.0, moment_feedback=False)
        yield "remove second", dict(recipe, moment_second_weight=0.0)
    if first:
        yield "toggle feedback", dict(recipe, moment_feedback=not recipe["moment_feedback"])


def rows_for(root: Path, stage: str):
    assert stage == "ablation"
    confirmation = read(root / "manifests/confirmation.json")
    rows = {}
    for topo, scope in SCOPES:
        (recipe,) = [
            r["values"]
            for r in confirmation
            if r["seed"] == 53
            and r["topology"] == topo
            and r["values"].get("moment_bits") == 4
            and r["values"]["moment_scope"] == scope
        ]
        for _, arm in alternatives(recipe):
            for seed in SEEDS:
                r = candidate(32000, topo, arm, seed)
                rows[r["id"]] = r
    return sorted(rows.values(), key=lambda r: r["id"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root.resolve()
    drive(root, 1, 64, stages=("ablation",), build_rows=rows_for, prefix="moment-20m", walltime="00:35:00")
