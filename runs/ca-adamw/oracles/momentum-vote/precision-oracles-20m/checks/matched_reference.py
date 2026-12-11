"""Exploratory paired comparisons of higher-precision voters with AWC at the same settings."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

data = Path(__file__).resolve().parents[1] / "data"
with (data / "trials.csv").open() as source:
    trials = list(csv.DictReader(source))


def losses(topology, arm):
    rows = sorted(
        (r for r in trials if r["topology"] == topology and r["arm"] == arm),
        key=lambda r: int(r["seed"]),
    )
    assert [int(r["seed"]) for r in rows] == list(range(53, 69))
    assert all(r["status"] == "complete" for r in rows)
    return np.array([float(r["loss"]) for r in rows])


effects = []
for topology, scope in (("cmp", "global"), ("ring", "global"), ("ring", "pair")):
    baseline = losses(topology, "awc-matched")
    for precision in ("8bit", "fp32"):
        method = losses(topology, scope + "-" + precision)
        test = ttest_rel(baseline, method)
        lo, hi = test.confidence_interval()
        effects.append(
            dict(
                topology=topology,
                scope=scope,
                precision=precision,
                mean_gain=(baseline - method).mean(),
                lo=lo,
                hi=hi,
                wins=int((baseline > method).sum()),
                pairs=len(method),
                p=test.pvalue,
            )
        )
adjusted = 0.0
for i, row in enumerate(sorted(effects, key=lambda r: r["p"])):
    adjusted = max(adjusted, min(1.0, (len(effects) - i) * row["p"]))
    row["p_holm"] = adjusted
with (data / "exploratory-precision-vs-matched.csv").open("w") as dest:
    writer = csv.DictWriter(dest, fieldnames=effects[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(effects)
