"""Independently replay selection, verify scope and recompute paired tests from raw 32K endpoints."""

import csv
import hashlib
import itertools
import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path("runs/ca-momentum/tuning-32000-message4")
OUT = Path(__file__).resolve().parents[1]
KEYS = ("lr", "weight_decay", "beta1", "beta2")
GROUPS = (("cmp", "global-message-4"), ("ring", "global-message-4"), ("ring", "pair-message-4"))
STAGES = ("screen", "refine", "finalists", "confirmation")
SEEDS = range(53, 69)


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def code(recipe):
    return json.dumps(recipe, sort_keys=True)


def eq(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=1e-10, atol=1e-14)


@cache
def raw(path):
    o = read(path / "outcome.json")
    assert o["account"] == "naiss2026-4-1026-gpu"
    trial = path / o["attempt"]
    if o["status"] == "diverged":
        assert any(
            e.get("kind") == "nonfinite_update"
            for e in map(json.loads, (trial / "events.jsonl").read_text().splitlines())
        )
        return None
    r = read(trial / "result.json")
    v = r["validation"]
    assert o["status"] == "complete" and v["split"] == "full" and v["validation_complete"] and v["tokens"] == 197411295
    assert r["step"] == 3001 and r["cursor"] * 512 == 196673536 and np.isfinite(v["loss"]) and v["loss"] == o["loss"]
    return v["loss"]


def ranks(rows, seeds):
    candidates = []
    for r in {r for r, _ in rows}:
        vals = [raw(ROOT / "trials" / rows[r, s]) for s in seeds]
        if all(v is not None for v in vals):
            candidates.append((mean(vals), r))
    return sorted(candidates)


def main():
    design = read(ROOT / "design.json")
    archived = {}
    for folder in (OUT.parent, OUT.parents[1]):
        for a in table(folder / "data/paired-seeds.csv"):
            if a["vocab"] == "32000" and (
                folder == OUT.parent or (a["regimen"] == "tuned" and a["arm"] in ("awc", "sync"))
            ):
                archived[a["topology"], a["arm"], int(a["seed"])] = a["trial"]
    trials = {r["trial"]: r for r in table(OUT / "data/trials.csv")}
    selected = {(r["topology"], r["arm"]): r for r in table(OUT / "data/selections.csv")}
    pairs = {(r["topology"], r["arm"], int(r["seed"])): r for r in table(OUT / "data/paired-seeds.csv")}
    effects = {(r["topology"], r["arm"], r["baseline"]): r for r in table(OUT / "data/comparisons.csv")}
    assert set(selected) == set(GROUPS) and len(pairs) == 48 and len(effects) == 9
    catalog = defaultdict(dict)
    seen = set()
    for stage in STAGES:
        for r in read(ROOT / "manifests" / (stage + ".json")):
            rec = r["values"]
            uid = r["id"]
            group = r["topology"], rec["ca_vote_scope"] + "-message-4"
            assert (
                group in GROUPS
                and rec["ca_vote_source"] == "message"
                and rec["ca_vote_bits"] == 4
                and r["vocab"] == 32000
            )
            assert hashlib.sha256(code({k: v for k, v in r.items() if k != "id"}).encode()).hexdigest()[:20] == uid
            path = ROOT / "trials" / uid
            assert read(path / "trial.json") == r
            val = raw(path)
            logged = trials[uid]
            assert stage in logged["stages"].split(",") and val == (float(logged["loss"]) if logged["loss"] else None)
            assert all(float(logged[k]) == rec[k] for k in KEYS)
            catalog[group, stage][code(rec), r["seed"]] = uid
            seen.add(uid)
    assert seen == set(trials)
    pvalues = {}
    for group in GROUPS:
        topo, arm = group
        opt = design[topo][arm]
        base = code(opt["base"])
        coarse = catalog[group, "screen"]
        assert all(seed == 42 for _, seed in coarse)
        anchors = {base, code(opt["transfer"]), code(dict(opt["base"], **{k: opt["awc"][k] for k in KEYS}))}
        core = {r for r, s in coarse} - anchors
        assert len(core) == 25 and len(coarse) == 28
        for left, right in itertools.combinations(KEYS, 2):
            assert len({(json.loads(r)[left], json.loads(r)[right]) for r in core}) == 25
        adj = set()
        for _, name in ranks(coarse, [42])[:2]:
            r = json.loads(name)
            for k, levels in opt["refinement_grid"].items():
                i = levels.index(r[k])
                for j in (i - 1, i + 1):
                    if 0 <= j < len(levels):
                        adj.add((code(dict(r, **{k: levels[j]})), 42))
        ref = catalog[group, "refine"]
        assert set(ref) == adj
        union = coarse | ref
        shortlist = {r for _, r in ranks(union, [42])[:3]} | {base}
        finalists = catalog[group, "finalists"]
        assert set(finalists) == set(itertools.product(shortlist, (42, 43, 44)))
        loss, winner = ranks(finalists, (42, 43, 44))[0]
        sel = selected[group]
        eq(sel["selection_mean"], loss)
        assert all(float(sel[k]) == json.loads(winner)[k] for k in KEYS)
        assert int(sel["recipes_seed42"]) == len(union) and int(sel["finalists"]) == len(shortlist)
        hold = catalog[group, "confirmation"]
        assert set(hold) == set(itertools.product((winner,), SEEDS))
        y = []
        baseline = defaultdict(list)
        for s in SEEDS:
            row = pairs[topo, arm, s]
            assert row["trial"] == hold[winner, s]
            x = raw(ROOT / "trials" / row["trial"])
            y.append(np.nan if x is None else x)
            assert x == (float(row["selected"]) if row["selected"] else None)
            for b in ("inherited", "awc", "sync", "fp32"):
                label = {"inherited": arm, "fp32": arm.replace("message-4", "fp32")}.get(b, b)
                tag = "ca-oracles" if b in ("awc", "sync") else "ca-momentum"
                uid = archived[topo, label, s]
                assert uid == row[b + "_trial"]
                val = raw(Path("runs") / tag / "campaign/trials" / uid)
                assert val == float(row[b])
                baseline[b].append(val)
        y = np.array(y)
        ok = np.isfinite(y)
        assert int(sel["assigned"]) == len(y) and int(sel["finite"]) == sum(ok)
        if ok.any():
            eq(sel["selected"], y[ok].mean())
        for b, refs in baseline.items():
            eq(sel[b], mean(refs))
            if b == "fp32":
                continue
            key = topo, arm, b
            e = effects[key]
            x = np.array(refs)[ok]
            d = x - y[ok]
            assert int(e["pairs"]) == len(d) and int(e["wins"]) == sum(d > 0) and int(e["ties"]) == sum(d == 0)
            if len(d):
                eq(e["mean_gain"], d.mean())
            if len(d) < 2:
                p = 1.0
                assert e["lo"] == e["hi"] == ""
            elif np.ptp(d) == 0:
                p = float(d[0] == 0)
                eq(e["lo"], d[0])
                eq(e["hi"], d[0])
            else:
                test = ttest_rel(x, y[ok])
                p = test.pvalue
                ci = test.confidence_interval()
                eq(e["lo"], ci.low)
                eq(e["hi"], ci.high)
            eq(e["p"], p)
            pvalues[key] = p
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted = np.minimum(1, np.maximum.accumulate(np.arange(9, 0, -1) * [pvalues[k] for k in ordered]))
    for k, p in zip(ordered, adjusted, strict=True):
        e = effects[k]
        eq(e["p_holm"], p)
        assert (e["supported_gain"] == "True") == bool(
            p <= 0.05 and int(e["pairs"]) == 16 and float(e["mean_gain"]) > 0
        )
    print(
        f"Verified {len(seen)} trial records, 3 four-bit searches and frozen winners, "
        "48 confirmation assignments, 9 paired intervals and Holm decisions."
    )


if __name__ == "__main__":
    main()
