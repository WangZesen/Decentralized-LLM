"""Recompute the prespecified floor effects directly from the saved full-validation losses.

Run from the repository root after rendering the shrinkage report.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

CAMPAIGN = Path("runs/ca-shrinkage/campaign")
HISTORY = Path("runs/ca-adamw/oracles/data")


def read(path: Path):
    return json.loads(path.read_bytes())


def endpoint(row: dict):
    path = CAMPAIGN / "trials" / row["id"]
    receipt = read(path / "outcome.json")
    if receipt["status"] == "diverged":
        return np.nan
    assert receipt["status"] == "complete"
    validation = read(path / receipt["attempt"] / "result.json")["validation"]
    assert validation["split"] == "full" and validation["validation_complete"]
    return validation["loss"]


def main():
    manifest = read(CAMPAIGN / "manifests/holdout.json")
    anchors = {
        (r["vocab"], r["topology"], r["regimen"]): r["recipe"]
        for r in read(HISTORY / "selected-recipes.json")
        if r["arm"] == "projection"
    }
    with (HISTORY.parent / "shrinkage/data/paired-effects.csv").open() as stream:
        primary = [r for r in csv.DictReader(stream) if r["primary"] == "True"]
    assert len(primary) == 32
    for r in primary:
        vocab, topo = int(r["vocab"]), r["topology"]
        base = anchors[vocab, topo, "fixed" if r["regimen"] == "original" else "tuned"]
        seeds = list(range(53, 85 if (vocab, topo) == (8192, "ring") else 69))
        observations = []
        for floor in ("one", r["floor"]):
            recipe = dict(base, ca_oracle=r["method"])
            if floor != "one":
                recipe["ca_oracle_floor"] = floor
            matches = [x for x in manifest if (x["vocab"], x["topology"], x["values"]) == (vocab, topo, recipe)]
            matches.sort(key=lambda x: x["seed"])
            assert [x["seed"] for x in matches] == seeds
            observations.append(np.array([endpoint(x) for x in matches]))
        control, candidate = observations
        keep = np.isfinite(control) & np.isfinite(candidate)
        assert keep.sum() == int(r["pairs"])
        if not keep.any():
            continue
        np.testing.assert_allclose(float(r["mean_gain"]), (control - candidate)[keep].mean(), rtol=0, atol=1e-14)
        if keep.sum() < 2:
            continue
        test = ttest_rel(control[keep], candidate[keep])
        for level, lo, hi in [(0.95, "lo", "hi"), (1 - 0.05 / 32, "simultaneous_lo", "simultaneous_hi")]:
            interval = test.confidence_interval(level)
            np.testing.assert_allclose([float(r[lo]), float(r[hi])], [interval.low, interval.high], rtol=0, atol=1e-13)
    print("Verified 32 paired effects and both confidence interval families against full-validation endpoints.")


if __name__ == "__main__":
    main()
