"""Reconstruct the search, confirmation and paired inference directly from experiment records."""

import csv
import hashlib
import itertools
import json
import statistics
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path("runs/ca-momentum/tuning-8192")
DATA = Path(__file__).resolve().parents[1] / "data"
KEYS = ("lr", "weight_decay", "beta1", "beta2")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(name):
    with (DATA / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


@cache
def raw(path):
    receipt = load(path / "outcome.json")
    assert receipt["account"] == "naiss2026-4-1026-gpu"
    workspace = path / receipt["attempt"]
    if receipt["status"] == "diverged":
        assert any(
            e.get("kind") == "nonfinite_update"
            for e in map(json.loads, (workspace / "events.jsonl").read_text().splitlines())
        )
        return None
    final = load(workspace / "result.json")
    val = final["validation"]
    assert receipt["status"] == "complete" and final["step"] == 1606 and final["cursor"] * 512 == 105250816
    assert val["tokens"] == 205067297 and val["split"] == "full" and val["validation_complete"]
    assert val["loss"] == receipt["loss"] and np.isfinite(val["loss"])
    return val["loss"]


def serial(mapping):
    return json.dumps(mapping, sort_keys=True)


def scoped(row):
    recipe = row["values"]
    kind = recipe["ca_vote_source"]
    precision = "fp32" if kind == "momentum" else f"{kind}-{recipe['ca_vote_bits']}"
    return row["topology"], recipe["ca_vote_scope"] + "-" + precision


def close(actual, expected):
    np.testing.assert_allclose(float(actual), float(expected), rtol=2e-10, atol=1e-14)


def screen_comparators(catalog, design):
    rows = csv_rows("screen-context")
    assert len(rows) == 58
    expected = {
        (t, a, label) for t, arms in design["arms"].items() for a in arms for label in ("inherited", "screen_winner")
    }
    expected.update((t, a, "baseline") for t in design["arms"] for a in ("awc", "sync"))
    assert {(r["topology"], r["arm"], r["recipe"]) for r in rows} == expected
    baselines = load(DATA.parents[2] / "data/selected-recipes.json")
    for r in rows:
        topology, arm, label = r["topology"], r["arm"], r["recipe"]
        if label == "baseline":
            campaign = "ca-oracles" if arm == "sync" else "ca-adamw"
            path = Path("runs") / campaign / "campaign/trials" / r["trial"]
            original = next(
                b["recipe"]
                for b in baselines
                if (b["vocab"], b["topology"], b["arm"], b["regimen"]) == (8192, topology, arm, "tuned")
            )
            row = load(path / "trial.json")
            assert row["topology"] == ("cmp" if arm == "sync" else topology) and row["values"] == original
        else:
            path = ROOT / "trials" / r["trial"]
            row = load(path / "trial.json")
            group = catalog[(topology, arm), "screen"]
            assert group[serial(row["values"]), 42] == r["trial"]
            if label == "inherited":
                assert row["values"] == design["arms"][topology][arm]
            else:
                available = [raw(ROOT / "trials" / uid) for uid in group.values()]
                assert float(r["loss"]) == min(loss for loss in available if loss is not None)
        assert row["vocab"] == 8192 and row["seed"] == 42 and row["id"] == r["trial"]
        assert all(float(r[k]) == row["values"][k] for k in KEYS)
        assert float(r["loss"]) == raw(path)
        assert r["result_sha256"] == digest(path / load(path / "outcome.json")["attempt"] / "result.json")


def main():
    design = load(ROOT / "design.json")
    stages = ("screen", "refine", "finalists", "confirmation")
    manifests = {s: load(ROOT / f"manifests/{s}.json") for s in stages}
    audit_inputs = load(DATA / "inputs.json")
    assert all(audit_inputs["stage_sha256"][s] == digest(ROOT / f"manifests/{s}.json") for s in stages)
    trials = {r["trial"]: r for r in csv_rows("trials")}
    catalog = defaultdict(dict)
    seen = set()
    for stage, rows in manifests.items():
        for r in rows:
            uid = r["id"]
            content = {k: v for k, v in r.items() if k != "id"}
            assert uid == hashlib.sha256(serial(content).encode()).hexdigest()[:20]
            path = ROOT / "trials" / uid
            assert load(path / "trial.json") == r and r["vocab"] == 8192
            key = scoped(r)
            catalog[key, stage][serial(r["values"]), r["seed"]] = uid
            seen.add(uid)
            loss = raw(path)
            a = trials[uid]
            assert stage in a["stages"].split(",") and (a["topology"], a["arm"]) == key
            assert int(a["seed"]) == r["seed"] and a["receipt_sha256"] == digest(path / "outcome.json")
            assert (None if a["loss"] == "" else float(a["loss"])) == loss
            assert all(float(a[k]) == r["values"][k] for k in KEYS)
    assert seen == set(trials)
    screen_comparators(catalog, design)
    selected = {(r["topology"], r["arm"]): r for r in csv_rows("selections")}
    effects = {(r["topology"], r["arm"], r["baseline"]): r for r in csv_rows("comparisons")}
    pairs = {(r["topology"], r["arm"], int(r["seed"])): r for r in csv_rows("paired-seeds")}
    prior = DATA.parents[1] / "data/paired-seeds.csv"
    ordinary = DATA.parents[2] / "data/paired-seeds.csv"
    historical = {}
    for file in (prior, ordinary):
        with file.open() as stream:
            for r in csv.DictReader(stream):
                if r["vocab"] == "8192" and (
                    file == prior or (r["regimen"] == "tuned" and r["arm"] in ("awc", "sync"))
                ):
                    historical[r["topology"], r["arm"], int(r["seed"])] = r["trial"]
    assert len(selected) == 27 and len(effects) == 81 and len(pairs) == 720
    unadjusted = {}
    for key, selection in selected.items():
        topology, arm = key
        coarse = design["screen_grid"]
        grid = design["refinement_grid"]
        base = design["arms"][topology][arm]
        inherited = serial(base)
        awc = serial(dict(base, **{k: design["awc"][topology][k] for k in KEYS}))
        trials42 = catalog[key, "screen"]
        assert len(trials42) == 27 and all(s == 42 for _, s in trials42)
        tensor = {rec for rec, _ in trials42} - {inherited, awc}
        for k, other in itertools.combinations(KEYS, 2):
            assert {(json.loads(rec)[k], json.loads(rec)[other]) for rec in tensor} == set(
                itertools.product(coarse[k], coarse[other])
            )

        def ordered(table, seeds):
            values = []
            for rec in sorted({rec for rec, _ in table}):
                batch = [raw(ROOT / "trials" / table[rec, s]) for s in seeds]
                if all(x is not None for x in batch):
                    values.append((statistics.mean(batch), rec))
            return sorted(values)

        adjacent = set()
        for _, rec in ordered(trials42, [42])[:2]:
            parent = json.loads(rec)
            for k in KEYS:
                j = grid[k].index(parent[k])
                adjacent.update((serial(dict(parent, **{k: grid[k][j + d]})), 42) for d in (-1, 1))
        assert set(catalog[key, "refine"]) == adjacent
        joined = trials42 | catalog[key, "refine"]
        finalists = {rec for _, rec in ordered(joined, [42])[:3]} | {inherited}
        table = catalog[key, "finalists"]
        assert set(table) == set(itertools.product(finalists, (42, 43, 44)))
        score, winner = ordered(table, (42, 43, 44))[0]
        close(selection["tuning_mean"], score)
        assert all(float(selection[k]) == json.loads(winner)[k] for k in KEYS)
        assert int(selection["recipes_seed42"]) == len(joined)
        seeds = range(53, 69 if topology == "cmp" else 85)
        hold = catalog[key, "confirmation"]
        assert set(hold) == {(winner, s) for s in seeds}
        y = []
        refs = defaultdict(list)
        for s in seeds:
            p = pairs[topology, arm, s]
            uid = hold[winner, s]
            assert p["trial"] == uid
            observed = raw(ROOT / "trials" / uid)
            assert observed == (float(p["selected"]) if p["selected"] else None)
            y.append(np.nan if observed is None else observed)
            for b in ("inherited", "awc", "sync"):
                comparator = arm if b == "inherited" else b
                tag = "ca-momentum" if b == "inherited" else "ca-oracles"
                ref = historical[topology, comparator, s]
                assert p[b + "_trial"] == ref
                level = raw(Path("runs") / tag / "campaign/trials" / ref)
                assert level == float(p[b])
                refs[b].append(level)
        y = np.array(y)
        valid = np.isfinite(y)
        assert int(selection["confirmed"]) == sum(valid) and int(selection["assigned"]) == len(y)
        if valid.any():
            close(selection["selected_mean"], np.mean(y[valid]))
        for b, x in refs.items():
            close(selection[b + "_mean"], np.mean(x))
            e = effects[topology, arm, b]
            x = np.array(x)[valid]
            z = y[valid]
            assert int(e["pairs"]) == len(x) and int(e["assigned"]) == len(y)
            assert int(e["wins"]) == sum(x > z) and int(e["ties"]) == sum(x == z)
            if len(x):
                close(e["mean_gain"], np.mean(x - z))
            if len(x) < 2:
                pvalue = 1.0
                assert not e["lo"] and not e["hi"]
            elif np.ptp(x - z) == 0:
                pvalue = float(x[0] == z[0])
                close(e["lo"], x[0] - z[0])
                close(e["hi"], x[0] - z[0])
            else:
                test = ttest_rel(x, z)
                interval = test.confidence_interval()
                pvalue = test.pvalue
                close(e["lo"], interval.low)
                close(e["hi"], interval.high)
            close(e["p"], pvalue)
            unadjusted[topology, arm, b] = pvalue
    ordered_keys = sorted(unadjusted, key=unadjusted.get)
    adjusted = np.minimum(1, np.maximum.accumulate(np.arange(81, 0, -1) * [unadjusted[k] for k in ordered_keys]))
    for k, p in zip(ordered_keys, adjusted, strict=True):
        e = effects[k]
        close(e["p_holm"], p)
        assert (e["supported_gain"] == "True") == (
            p <= 0.05 and e["pairs"] == e["assigned"] and float(e["mean_gain"]) > 0
        )
    print(
        f"Verified {len(seen)} trial records, 58 screening table records, 27 searches and frozen winners, "
        "720 paired confirmation rows and 81 paired intervals, Holm tests and decisions."
    )


if __name__ == "__main__":
    main()
