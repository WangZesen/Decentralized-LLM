"""Recalculate the primary fixed-recipe means, intervals and retention from raw C4 endpoints."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_rel

ROOT = Path("runs/ca-sign/campaign")
DATA = Path("runs/ca-adamw/oracles/sign-only/data")


def read(path: Path):
    return json.loads(path.read_bytes())


def rows(path: str):
    with (DATA / path).open() as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    budgets = {8192: 205067297, 32000: 197411295}
    raw = read(ROOT / "manifests/holdout.json")
    tuning = read(ROOT / "manifests/tuning.json")
    selected = read(DATA / "selected-recipes.json")
    observations = {}
    for row in [*raw, *tuning]:
        folder = ROOT / "trials" / row["id"]
        receipt = read(folder / "outcome.json")
        key = (row["vocab"], row["topology"], row["seed"], json.dumps(row["values"], sort_keys=True))
        if receipt["status"] == "diverged":
            observations[key] = np.nan
        else:
            val = read(folder / receipt["attempt"] / "result.json")["validation"]
            assert val["validation_complete"] and val["split"] == "full" and val["tokens"] == budgets[row["vocab"]]
            observations[key] = val["loss"]
    effects = rows("paired-effects.csv")
    retention = rows("retention.csv")
    primary = [r for r in effects if r["primary"] == "True"]
    assert len(primary) == 16
    for v in (8192, 32000):
        for topo in ("cmp", "ring"):
            cell = f"{v}-{topo}"
            a = read(ROOT / "sign-inputs.json")["anchors"][cell]
            recipes = {}
            for lr in (0.0078125, 0.015625, 0.03125):
                for q in (0.0, 0.25, 0.5, 0.75, 1.0):
                    rec = (
                        dict(a["off"], lr=lr)
                        if q == 1
                        else dict(a["ca"], lr=lr, ca_oracle="teacher_sign", ca_sign_mismatch=q)
                    )
                    recipes[lr, q] = json.dumps(rec, sort_keys=True)
            tune_means = {
                pair: np.mean([observations[v, topo, s, rec] for s in (42, 43, 44)]) for pair, rec in recipes.items()
            }
            for regimen in ("fixed", "tuned"):
                best = min(
                    (loss, -q, lr)
                    for (lr, q), loss in tune_means.items()
                    if np.isfinite(loss) and (regimen == "tuned" or lr == 0.015625)
                )
                pick = selected[cell][regimen]["sign"]
                assert (-best[1], best[2]) == (pick["q"], pick["lr"])
                q = pick["q"]
                lr = pick["lr"]
                sign = json.loads(recipes[lr, q])
                norm = dict(sign, ca_oracle="teacher_sign_norm") if q != 1 else sign
                off = dict(a["off"], lr=selected[cell][regimen]["off"]["lr"])
                unit = dict(a["zero"], lr=selected[cell][regimen]["unit"]["lr"], ca_projection_unit_cap=True)
                arms = {
                    "off": off,
                    "sign": sign,
                    "norm": norm,
                    "unit": unit,
                    "zero": a["zero" if regimen == "fixed" else "zero_tuned"],
                    "estimated": a["ca"],
                }
                losses = {
                    m: np.array(
                        [
                            observations[v, topo, s, json.dumps(rec, sort_keys=True)]
                            for s in range(53, 85 if (v, topo) == (8192, "ring") else 69)
                        ]
                    )
                    for m, rec in arms.items()
                }
                for r in [r for r in effects if (int(r["vocab"]), r["topology"], r["regimen"]) == (v, topo, regimen)]:
                    x, y = losses[r["comparator"]], losses[r["candidate"]]
                    keep = np.isfinite(x) & np.isfinite(y)
                    assert int(r["pairs"]) == sum(keep)
                    diff = (x - y)[keep]
                    if not len(diff):
                        continue
                    assert int(r["wins"]) == sum(diff > 0)
                    np.testing.assert_allclose(float(r["mean_gain"]), diff.mean(), rtol=0, atol=1e-14)
                    if len(diff) < 2:
                        continue
                    test = ttest_rel(x[keep], y[keep])
                    for low, high, coverage in (
                        ("lo", "hi", 0.95),
                        ("simultaneous_lo", "simultaneous_hi", 1 - 0.05 / 16),
                    ):
                        if r[low]:
                            ci = test.confidence_interval(coverage)
                            np.testing.assert_allclose(
                                [float(r[low]), float(r[high])], [ci.low, ci.high], rtol=0, atol=2e-14
                            )
                r = next(r for r in retention if (int(r["vocab"]), r["topology"], r["regimen"]) == (v, topo, regimen))
                x = losses["off"] - losses["sign"]
                y = losses["off"] - losses["zero"]
                keep = np.isfinite(x) & np.isfinite(y)
                x, y = x[keep], y[keep]
                assert len(x) == int(r["pairs"])
                if not len(x) or not y.mean():
                    continue
                np.testing.assert_allclose(float(r["retained_pct"]), 100 * x.mean() / y.mean(), atol=1e-10)
                if len(x) > 1:
                    if r["confidence_set"] == "bounded":
                        assert abs(y.mean()) > t.ppf(0.975, len(x) - 1) * y.std(ddof=1) / np.sqrt(len(x))
                    for bound in ("lo_pct", "hi_pct"):
                        if r[bound]:
                            d = x - float(r[bound]) * y / 100
                            np.testing.assert_allclose(
                                abs(d.mean()),
                                t.ppf(0.975, len(x) - 1) * d.std(ddof=1) / np.sqrt(len(x)),
                                rtol=1e-8,
                                atol=1e-12,
                            )
    print("Verified selection, 56 paired contrasts, 16 simultaneous intervals and eight retention estimates.")
