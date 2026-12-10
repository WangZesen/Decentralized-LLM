"""Independent raw-validation check of the prespecified precision study."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_1samp

ROOT = Path("runs/ca-momentum/campaign")
DATA = Path("runs/ca-adamw/oracles/momentum-vote/data")


def rows(name: str):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def arm(cfg: dict):
    if cfg["name"] == "adamw":
        return "off"
    mode = cfg["ca_oracle"]
    if mode == "teacher_sign":
        return "perfect"
    if mode == "sign_accuracy":
        assert cfg["ca_sign_source"] == "vote"
        return "global-count"
    assert mode == "momentum_vote"
    src = cfg["ca_vote_source"]
    bits = cfg["ca_vote_bits"]
    suffix = "fp32" if src == "momentum" else (f"{src}-{bits}" if bits < 32 else src)
    return cfg["ca_vote_scope"] + "-" + suffix


def check(value: str, expected: float):
    if np.isfinite(expected):
        np.testing.assert_allclose(float(value), expected, atol=1e-13, rtol=2e-8)
    else:
        assert not value


def main():
    raw = json.loads((ROOT / "manifests/confirmation.json").read_bytes())
    obs = {}
    for trial in raw:
        path = ROOT / "trials" / trial["id"]
        rec = json.loads((path / "outcome.json").read_bytes())
        val = np.nan
        if rec["status"] == "complete":
            f = json.loads((path / rec["attempt"] / "result.json").read_bytes())["validation"]
            assert f["validation_complete"] and f["tokens"] == {8192: 205067297, 32000: 197411295}[trial["vocab"]]
            assert f["split"] == "full"
            val = f["loss"]
        obs[trial["vocab"], trial["topology"], trial["seed"], arm(trial["values"])] = (val, trial["id"], rec["status"])
    pairs = rows("paired-seeds")
    assert len(raw) == len(obs) == len(pairs) == len({p["trial"] for p in pairs}) == 1568
    for p in pairs:
        x, uid, status = obs[int(p["vocab"]), p["topology"], int(p["seed"]), p["arm"]]
        assert uid == p["trial"] and status == p["status"]
        check(p["loss"], x)

    def values(v: int, topo: str, a: str):
        return np.array([obs[v, topo, s, a][0] for s in range(53, 85 if (v, topo) == (8192, "ring") else 69)])

    pvalues = []
    effects = rows("effects")
    for r in effects:
        v, topo, scope, src = int(r["vocab"]), r["topology"], r["scope"], r["candidate"]
        off = values(v, topo, "off")
        q = values(v, topo, scope + "-" + src)
        fp = values(v, topo, scope + "-fp32")
        count = values(v, topo, scope + "-count")
        delta = {"ordinary": off - q, "count": count - q, "retention90": (off - q) - 0.9 * (off - fp)}[r["contrast"]]
        d = delta[np.isfinite(delta)]
        assert int(r["pairs"]) == len(d) and int(r["assigned"]) == len(off)
        check(r["mean"], d.mean() if len(d) else np.nan)
        p = 1.0
        if len(d) > 1:
            ci = ttest_1samp(d, 0.0).confidence_interval(0.95)
            check(r["lo"], ci.low)
            check(r["hi"], ci.high)
            p = ttest_1samp(d, 0.0, alternative="greater").pvalue if np.ptp(d) else float(d[0] <= 0)
            check(r["p"], p)
        else:
            assert not r["p"] and not r["lo"] and not r["hi"]
        pvalues.append(p)
    assert len(effects) == 156
    order = np.argsort(pvalues)
    adjusted = np.ones(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.array(pvalues)[order] * np.arange(len(order), 0, -1)))
    passed = set()
    for r, a in zip(effects, adjusted, strict=True):
        check(r["p_holm"], a)
        ok = a <= 0.05 and r["pairs"] == r["assigned"]
        assert (r["supported"] == "True") == ok
        if ok:
            passed.add((r["vocab"], r["topology"], r["scope"], r["candidate"], r["contrast"]))
    ratios = rows("retention")
    assert len(ratios) == 48
    for r in ratios:
        v, topo, scope = int(r["vocab"]), r["topology"], r["scope"]
        off = values(v, topo, "off")
        x = off - values(v, topo, scope + "-" + r["candidate"])
        y = off - values(v, topo, scope + "-fp32")
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        assert len(y) == int(r["pairs"])
        if len(y) and y.mean():
            check(r["retained_pct"], 100 * x.mean() / y.mean())
        if len(y) > 1:
            crit = t.ppf(0.975, len(y) - 1) / np.sqrt(len(y))
            if abs(y.mean()) > crit * y.std(ddof=1):
                assert r["confidence_set"] == "bounded"
            for col in ("lo_pct", "hi_pct"):
                if r[col]:
                    u = x - float(r[col]) / 100 * y
                    np.testing.assert_allclose(abs(u.mean()), crit * u.std(ddof=1), rtol=2e-7, atol=2e-12)
    thresholds = rows("thresholds")
    assert len(thresholds) == 12
    for r in thresholds:
        key = r["vocab"], r["topology"], r["scope"]
        positive = (*key, "fp32", "ordinary") in passed
        good = []
        if positive:
            for bits in (1, 2, 4, 8):
                if all((*key, f"{r['site']}-{bits}", c) in passed for c in ("ordinary", "count", "retention90")):
                    good.append(bits)
        assert positive == (r["fp32_improves_ordinary"] == "True")
        assert good == json.loads(r["supported_bits"]) and r["lowest_supported"] == str(min(good, default=""))
    print(
        "Verified 1,568 raw endpoints, 156 paired effects and Holm tests, "
        "48 Fieller comparisons and 12 precision decisions."
    )


if __name__ == "__main__":
    main()
