"""Recompute the 20M winners, endpoint pairing and inference directly from the raw trials."""

import csv
import hashlib
import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import ttest_rel

C = Path("runs/ca-momentum/tuning-20m-32000-message4")
OUT = Path(__file__).resolve().parents[1]
KEYS = ("lr", "weight_decay", "beta1", "beta2")


def read(p):
    return json.loads(p.read_bytes())


def table(name):
    with (OUT / "data" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


@cache
def raw(uid):
    trial = C / "trials" / uid
    o = read(trial / "outcome.json")
    assert o["account"] == "naiss2026-3-205-gpu"
    path = trial / o["attempt"]
    if o["status"] == "diverged":
        return None, None
    d = read(path / "result.json")
    assert o["status"] == "complete" and d["step"] == 6227 and d["cursor"] * 512 == 408092672
    val = d["validation"]
    assert val["loss"] == o["loss"] and val["split"] == "full" and val["validation_complete"]
    assert val["tokens"] == 197411295 and np.isfinite(val["loss"])
    epochs = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    assert len(epochs) == 40
    return val["loss"], mean(e["consensus_error"] for e in epochs)


def main():
    lookup = {}
    groups = defaultdict(list)
    for stage in ("screen", "refine", "finalists", "confirmation"):
        for r in read(C / "manifests" / (stage + ".json")):
            uid = r["id"]
            assert (
                hashlib.sha256(
                    json.dumps({k: v for k, v in r.items() if k != "id"}, sort_keys=True).encode()
                ).hexdigest()[:20]
                == uid
            )
            settings = r["values"]
            key = tuple(settings[k] for k in KEYS)
            group = r["topology"], settings.get("ca_vote_scope", "awc")
            if group[1] != "awc":
                assert settings["ca_vote_source"] == "message" and settings["ca_vote_bits"] == 4
            assert read(C / "trials" / uid / "trial.json") == r
            lookup[group, key, r["seed"]] = uid
            groups[group, stage].append((key, r["seed"], uid))
    selections = table("selections")
    pairs = {(r["topology"], r["scope"], int(r["seed"])): r for r in table("paired-seeds")}
    effects = {(r["topology"], r["scope"], r["comparator"]): r for r in table("comparisons")}
    assert len(selections) == 3 and len(pairs) == 48 and len(effects) == 6
    expect = {"tuned": [], "matched": []}
    for sel in selections:
        t, s = group = (sel["topology"], sel["scope"])
        winner = tuple(float(sel[k]) for k in KEYS)
        finalist = groups[group, "finalists"]
        ranked = []
        for key in {x[0] for x in finalist}:
            losses = [raw(lookup[group, key, seed])[0] for seed in range(42, 45)]
            if None not in losses:
                ranked.append((mean(losses), key))
        assert winner == min(ranked)[1]
        np.testing.assert_allclose(float(sel["selection_mean"]), min(ranked)[0], rtol=1e-12)
        assert sorted((k, seed) for k, seed, _ in groups[group, "confirmation"]) == [
            (winner, seed) for seed in range(53, 69)
        ]
        study = f"20m-awc-8w-{t}-512c-128bs-20tpp-lr-wd-betas-warmup4"
        archive = read(Path("runs/r-tuning") / study / "report.json")["winner"]["values"]
        awc = tuple(archive["optimizer." + k] for k in KEYS)
        for label, reference in (("tuned", awc), ("matched", winner)):
            losses = []
            for seed in range(53, 69):
                row = pairs[t, s, seed]
                pair_vals = []
                for name, uid in (("vote", lookup[group, winner, seed]), (label, lookup[(t, "awc"), reference, seed])):
                    assert row[name + "_trial"] == uid
                    loss, error = raw(uid)
                    if loss is not None:
                        np.testing.assert_allclose(
                            [float(row[name]), float(row[name + "_consensus"])], [loss, error], rtol=1e-12
                        )
                    else:
                        assert row[name] == row[name + "_consensus"] == ""
                    pair_vals.append(loss)
                if None not in pair_vals:
                    losses.append(pair_vals)
            effect = effects[t, s, label]
            assert int(effect["pairs"]) == len(losses)
            p = 1.0
            if losses:
                vote, ref = np.array(losses).T
                delta = ref - vote
                np.testing.assert_allclose(float(effect["mean_gain"]), np.mean(delta), rtol=1e-12, atol=1e-14)
                assert int(effect["wins"]) == sum(delta > 0) and int(effect["ties"]) == sum(delta == 0)
                if len(losses) > 1:
                    if np.ptp(delta) == 0:
                        lo = hi = delta[0]
                        p = float(delta[0] == 0)
                    else:
                        test = ttest_rel(ref, vote)
                        p = test.pvalue
                        lo, hi = test.confidence_interval()
                    np.testing.assert_allclose(
                        [float(effect[k]) for k in ("lo", "hi")], [lo, hi], rtol=1e-10, atol=1e-14
                    )
            np.testing.assert_allclose(float(effect["p"]), p, rtol=1e-9, atol=1e-14)
            expect[label].append((p, effect))
    for family in expect.values():
        prev = 0
        for i, (p, effect) in enumerate(sorted(family, key=lambda item: item[0])):
            adj = min(1.0, max(prev, (3 - i) * p))
            prev = adj
            np.testing.assert_allclose(float(effect["p_holm"]), adj, rtol=1e-9, atol=1e-14)
            supported = int(effect["pairs"]) == 16 and adj <= 0.05 and float(effect["mean_gain"]) > 0
            assert (effect["supported"] == "True") == supported
    print(
        "Verified three winners, 48 vote assignments, both ordinary AWC controls, consensus errors and six tests."
    )


if __name__ == "__main__":
    main()
