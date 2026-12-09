"""Recalculate the study endpoints and confidence bounds independently from training outputs."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_1samp, ttest_rel

BASE = Path("runs/ca-accuracy/campaign")
DATA = Path("runs/ca-adamw/oracles/sign-accuracy/data")


def rows(name: str):
    with (DATA / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def read(p: Path):
    return json.loads(p.read_bytes())


def same(x: float, y: float):
    np.testing.assert_allclose(x, y, rtol=2e-8, atol=3e-13)


def name(row: dict):
    cfg = row["values"]
    if cfg["name"] == "adamw":
        return "off"
    if cfg["ca_oracle"] == "teacher_sign":
        return "perfect"
    src, p = cfg["ca_sign_source"], cfg["ca_sign_accuracy"]
    if src == "identity":
        return "off_replay"
    if src == "shared" and p == 1:
        return "perfect_replay"
    return src if src.endswith("vote") else f"{src}-{p:g}"


def main():
    obs = {}
    raw = read(BASE / "manifests/confirmation.json")
    assert len(raw) == 1384
    for row in raw:
        dest = BASE / "trials" / row["id"]
        rec = read(dest / "outcome.json")
        loss = np.nan
        if rec["status"] == "complete":
            val = read(dest / rec["attempt"] / "result.json")["validation"]
            assert val["validation_complete"] and val["split"] == "full"
            assert val["tokens"] == {8192: 205067297, 32000: 197411295}[row["vocab"]]
            loss = val["loss"]
        obs[row["vocab"], row["topology"], row["seed"], name(row)] = loss
    assert len(obs) == len(raw)
    for r in rows("paired-seeds"):
        loss = obs[int(r["vocab"]), r["topology"], int(r["seed"]), r["arm"]]
        assert (r["loss"] == "" and np.isnan(loss)) or float(r["loss"]) == loss
    counts = [0, 0, 0, 0]
    for v in (8192, 32000):
        for topo in ("cmp", "ring"):
            ids = range(53, 85 if (v, topo) == (8192, "ring") else 69)

            def losses(arm: str, v: int = v, topo: str = topo, ids: range = ids):
                return np.array([obs[v, topo, s, arm] for s in ids])

            def cell(table: str, v: int = v, topo: str = topo):
                return [r for r in rows(table) if (int(r["vocab"]), r["topology"]) == (v, topo)]

            for r in cell("primary"):
                x, y = losses(r["comparator"]), losses(r["candidate"])
                keep = np.isfinite(x) & np.isfinite(y)
                assert int(r["pairs"]) == sum(keep)
                if keep.any():
                    same(float(r["mean_gain"]), (x - y)[keep].mean())
                if sum(keep) > 1:
                    test = ttest_rel(x[keep], y[keep])
                    for low, high, c in (("lo", "hi", 0.95), ("simultaneous_lo", "simultaneous_hi", 1 - 0.05 / 20)):
                        ci = test.confidence_interval(c)
                        same(float(r[low]), ci.low)
                        same(float(r[high]), ci.high)
                counts[0] += 1
            base, perfect = losses("off"), losses("perfect")
            for r in [*cell("curves"), *cell("votes")]:
                x, y = base - losses(r["arm"]), base - perfect
                finite = np.isfinite(x) & np.isfinite(y)
                x, y = x[finite], y[finite]
                assert len(x) == int(r["retention_pairs"])
                if len(x) and y.mean():
                    same(100 * x.mean() / y.mean(), float(r["retained_pct"]))
                if len(x) > 1:
                    critical = t.ppf(0.975, len(x) - 1)
                    if abs(y.mean()) > critical * y.std(ddof=1) / np.sqrt(len(y)):
                        assert r["confidence_set"] == "bounded"
                    for key in ("lo_pct", "hi_pct"):
                        if r[key]:
                            delta = x - y * float(r[key]) / 100
                            np.testing.assert_allclose(
                                abs(delta.mean()), critical * delta.std(ddof=1) / np.sqrt(len(x)), rtol=2e-6, atol=2e-8
                            )
                counts[1] += 1
            cleared = {0.0: [], 0.5: [], 0.9: []}
            for r in cell("threshold-bounds"):
                p, f = float(r["p"]), float(r["fraction"])
                candidate = losses("perfect" if p == 1 else f"shared-{p:g}")
                d = base - candidate - f * (base - perfect)
                d = d[np.isfinite(d)]
                assert int(r["pairs"]) == len(d)
                if len(d) > 1:
                    lo = ttest_1samp(d, 0.0, alternative="greater").confidence_interval(1 - 0.05 / 96).low
                    same(lo, float(r["simultaneous_lower"]))
                    ok = len(d) == len(ids) and lo > 0
                    assert (r["clears"] == "True") == ok
                    if ok:
                        cleared[f].append(p)
                counts[2] += 1
            for r in cell("thresholds"):
                good = cleared[float(r["fraction"])]
                assert good == json.loads(r["qualifying_grid"])
                assert (float(r["lowest_supported"]) if r["lowest_supported"] else None) == min(good, default=None)
                counts[3] += 1
    assert counts == [20, 72, 96, 12]
    print(
        "Verified 1,384 raw trial outcomes, 20 primary contrasts and simultaneous intervals, "
        "72 retention comparisons, 96 simultaneous threshold bounds and 12 grid thresholds."
    )


if __name__ == "__main__":
    main()
