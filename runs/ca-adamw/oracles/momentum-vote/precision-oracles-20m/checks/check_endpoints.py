"""Independently identify arms from recorded configurations and recompute paired tests."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import ttest_rel

OUT = Path(__file__).resolve().parents[1]
ROOT = Path("runs/ca-momentum/precision-oracles-20m")
OLD = ROOT.parent / "tuning-20m-32000-message4"
SEEDS = range(53, 69)
KEYS = ("lr", "weight_decay", "beta1", "beta2")


def read(p):
    return json.loads(p.read_bytes())


def table(p):
    with p.open() as s:
        return list(csv.DictReader(s))


def eq(x, y):
    np.testing.assert_allclose(float(x), y, rtol=2e-10, atol=1e-14)


def main():
    computed = {}
    groups = defaultdict(list)
    refs = table(OUT.parent / OLD.name / "data/paired-seeds.csv")
    old_ids = {r[k + "_trial"] for r in refs for k in ("matched", "tuned", "vote")}
    jobs = {r["job"]: r for r in table(OUT / "data/slurm-jobs.csv")}
    for row in table(OUT / "data/trials.csv"):
        t, a, seed, uid = row["topology"], row["arm"], int(row["seed"]), row["trial"]
        assert uid not in computed
        base = OLD if uid in old_ids else ROOT
        path = base / "trials" / uid
        rec = read(path / "outcome.json")
        folder = path / rec["attempt"]
        if base == ROOT:
            job = jobs[row["job"]]
            assert job["account"] == rec["account"] == "naiss2026-3-205-gpu" and job["state"] == "COMPLETED"
        cfg = next(
            e["config"]
            for line in (folder / "events.jsonl").read_text().splitlines()
            if (e := json.loads(line))["event"] == "session_start"
        )
        assert cfg["runtime"]["seed"] == seed and seed in SEEDS
        assert cfg["distributed"]["topology"] == {"cmp": "complete", "ring": "one_peer_ring"}[t]
        opt = cfg["optimizer"]
        if a.startswith("awc-"):
            assert opt["name"] == "adamw" and opt.get("ca_oracle", "none") == "none"
            alias = a.split("-")[1] + "_trial"
            assert any(r[alias] == uid and r["topology"] == t and int(r["seed"]) == seed for r in refs)
        elif a.startswith("teacher-"):
            if a == "teacher-sign":
                assert opt["ca_oracle"] == "teacher_sign" and opt["ca_sign_mismatch"] == 0
            else:
                assert (
                    a == "teacher-projection" and opt["ca_oracle"] == "projection" and opt["ca_oracle_floor"] == "zero"
                )
                assert not opt.get("ca_projection_unit_cap", False) and opt["ca_gamma"] == 0.5
        else:
            scope, p = a.split("-")
            bits = {"4bit": 4, "8bit": 8, "fp32": 32}[p]
            assert opt["ca_vote_scope"] == scope and opt["ca_vote_bits"] == bits and opt["ca_oracle"] == "momentum_vote"
            assert opt["ca_vote_source"] == ("momentum" if bits == 32 else "message")
        if a != "awc-tuned":
            assert opt["lr"] == 0.015625
            assert opt["weight_decay"] == {"cmp": 0.025, "ring": 0.05}[t]
            assert opt["beta1"] == {"cmp": 0.948683298050514, "ring": 0.974003746425297}[t]
            assert opt["beta2"] == {"cmp": 0.996712898272925, "ring": 0.999177209649191}[t]
        if rec["status"] == "complete":
            d = read(folder / "result.json")
            v = d["validation"]
            assert d["step"] == 6227 and d["cursor"] * 512 == 408092672
            assert v["tokens"] == 197411295 and v["split"] == "full" and v["validation_complete"]
            assert float(row["loss"]) == v["loss"] == rec["loss"]
            value = v["loss"]
            if a.endswith(("4bit", "8bit", "fp32")):
                diagnostic = folder / "momentum-diagnostics.json"
                assert hashlib.sha256(diagnostic.read_bytes()).hexdigest() == row["diagnostics_sha256"]
                doc = read(diagnostic)
                totals = np.asarray(doc["sums"]).sum(axis=(0, 1))
                n = dict(zip(doc["metrics"], totals, strict=True))
                eq(row["fp32_agreement"], n["fp32_agree"] / n["votes"])
                eq(row["teacher_agreement"], n["teacher_correct"] / n["teacher_nonzero"])
                eq(row["fp32_teacher_agreement"], n["fp32_teacher_correct"] / n["teacher_nonzero"])
        else:
            assert rec["status"] == "diverged" and not row["loss"]
            value = np.nan
        groups[t, a].append((seed, value))
        computed[uid] = value
    assert len(computed) == 272 and old_ids.issubset(computed) and len(old_ids) == 112
    means = table(OUT / "data/means.csv")
    assert len(groups) == len(means) == 17
    for row in means:
        g = sorted(groups[row["topology"], row["arm"]])
        assert [s for s, _ in g] == list(SEEDS)
        finite = [v for _, v in g if np.isfinite(v)]
        assert int(row["finite"]) == len(finite)
        if finite:
            eq(row["loss"], mean(finite))
    families = defaultdict(list)
    for r in table(OUT / "data/comparisons.csv"):
        t, a, b = r["topology"], r["baseline"], r["method"]
        base, method = ([v for _, v in sorted(groups[t, arm])] for arm in (a, b))
        valid = np.isfinite(base) & np.isfinite(method)
        x, y = np.array(base)[valid], np.array(method)[valid]
        d = x - y
        n = len(d)
        assert int(r["pairs"]) == n and int(r["wins"]) == sum(d > 0)
        if n:
            eq(r["mean_gain"], d.mean())
        pv = 1.0
        if n >= 2:
            if np.ptp(d) == 0:
                lo = hi = d[0]
                pv = float(d[0] == 0)
            else:
                test = ttest_rel(x, y)
                lo, hi = test.confidence_interval()
                pv = test.pvalue
            eq(r["lo"], lo)
            eq(r["hi"], hi)
        eq(r["p"], pv)
        families[r["family"]].append((pv, r))
    assert {k: len(v) for k, v in families.items()} == {
        "precision": 6,
        "precision-vs-tuned": 6,
        "teacher-vs-matched": 4,
        "teacher-vs-tuned": 4,
        "teacher-headroom": 5,
    }
    for rows in families.values():
        holm = 0.0
        for i, (p, r) in enumerate(sorted(rows, key=lambda x: x[0])):
            holm = max(holm, min(1.0, p * (len(rows) - i)))
            eq(r["p_holm"], holm)
            supported = int(r["pairs"]) == 16 and holm <= 0.05 and float(r["mean_gain"]) > 0
            assert (r["supported"] == "True") == supported
    print(
        "Verified 160 new and 112 archived assignments, optimizer settings, direction counts and 25 paired contrasts."
    )


if __name__ == "__main__":
    main()
