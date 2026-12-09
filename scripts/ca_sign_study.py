"""Controlled sign-only teacher study. Recipes and archived inputs are frozen before confirmation."""

import argparse
import csv
import itertools
from pathlib import Path
from statistics import mean

from ca_adamw_study import CELLS, candidate, drive, prepare, read, result, write
from ca_oracle_study import file_hash, seeds

LRS = (0.0078125, 0.015625, 0.03125)
FIXED = 0.015625
MULT = (0.0, 0.25, 0.5, 0.75, 1.0)
TUNE = (42, 43, 44)


def reports(root: Path):
    return root.parents[1] / "ca-adamw/oracles"


def setup(root: Path, revision: str):
    prior = reports(root)
    prepare(root, revision, research_note=prior.parent / "CA-AdamW_Research_Note.pdf")
    sources = {}
    archived = {}
    for folder, campaign in ((prior, "ca-oracles"), (prior / "shrinkage", "ca-shrinkage")):
        data = folder / "data"
        catalog = read(data / "sha256.json")
        for name in ("selected-recipes.json", "trial-ledger.csv", "paired-seeds.csv", "inputs.json"):
            path = data / name
            assert file_hash(path) == catalog[f"data/{name}"]
            sources[str(path.relative_to(prior))] = catalog[f"data/{name}"]
        with (data / "trial-ledger.csv").open() as stream:
            for row in csv.DictReader(stream):
                if campaign == "ca-shrinkage" and row["origin"] == "historical":
                    continue
                archived[row["trial"]] = (campaign, row["outcome.json_sha256"])
    old = read(prior / "data/selected-recipes.json")
    shrink = read(prior / "shrinkage/data/selected-recipes.json")
    original = {(x["vocab"], x["topology"], x["arm"]): x["recipe"] for x in old if x["regimen"] == "fixed"}
    projections = {
        (x["vocab"], x["topology"], x["regimen"]): x["recipe"]
        for x in shrink
        if x["method"] == "projection" and x["floor"] == "zero"
    }
    anchors = {
        f"{v}-{t}": dict(
            off=original[v, t, "off"],
            ca=original[v, t, "estimated"],
            zero=projections[v, t, "original"],
            zero_tuned=projections[v, t, "tuned"],
        )
        for v, t in CELLS
    }
    path = root / "sign-inputs.json"
    frozen = dict(anchors=anchors, historical_sha256=sources)
    if path.exists() and read(path) != frozen:
        raise ValueError("Archived baselines changed")
    write(path, frozen)
    # Only link trials that feature in the design, including the three possible baseline learning rates.
    trials = root / "trials"
    trials.mkdir(exist_ok=True)
    for v, t in CELLS:
        a = anchors[f"{v}-{t}"]
        for values in [*a.values(), *(dict(a["off"], lr=lr) for lr in LRS)]:
            for seed in (*TUNE, *seeds(v, t)):
                row = candidate(v, t, values, seed)
                uid = row["id"]
                if uid in archived:
                    campaign, h = archived[uid]
                    src = root.parents[1] / campaign / "campaign/trials" / uid
                    assert read(src / "trial.json") == row and file_hash(src / "outcome.json") == h
                    dest = trials / uid
                    if dest.exists():
                        assert dest.resolve() == src.resolve()
                    else:
                        dest.symlink_to(src, target_is_directory=True)


def settings(a: dict, mode: str, lr: float, q: float = 1.0):
    if mode == "off" or (mode in ("sign", "norm") and q == 1):
        return dict(a["off"], lr=lr)
    if mode == "unit":
        return dict(a["zero"], lr=lr, ca_projection_unit_cap=True)
    return dict(a["ca"], lr=lr, ca_oracle="teacher_sign_norm" if mode == "norm" else "teacher_sign", ca_sign_mismatch=q)


def select(root: Path, v: int, t: str, a: dict, mode: str, regimen: str):
    scores = []
    for lr, q in itertools.product((FIXED,) if regimen == "fixed" else LRS, MULT if mode == "sign" else (1.0,)):
        rec = settings(a, mode, lr, q)
        endpoints = [result(root, candidate(v, t, rec, s)) for s in TUNE]
        if all(x and x["status"] == "complete" for x in endpoints):
            score = mean(x["loss"] for x in endpoints if x)
            scores.append((score, -q, lr))
    if not scores:
        raise ValueError(f"No finite three-seed candidate for {v} {t} {mode} {regimen}")
    score, negative_q, lr = min(scores)
    return dict(lr=lr, q=-negative_q, three_seed_loss=score)


def selections(root: Path):
    anchors = read(root / "sign-inputs.json")["anchors"]
    frozen = {}
    for v, t in CELLS:
        a = anchors[f"{v}-{t}"]
        frozen[f"{v}-{t}"] = {
            reg: {m: select(root, v, t, a, m, reg) for m in ("sign", "unit", "off")} for reg in ("fixed", "tuned")
        }
    path = root / "selected-recipes.json"
    if path.exists() and read(path) != frozen:
        raise ValueError("Frozen sign selection changed")
    write(path, frozen)
    return frozen


def rows_for(root: Path, stage: str):
    anchors = read(root / "sign-inputs.json")["anchors"]
    frozen = selections(root) if stage == "holdout" else {}
    rows = {}
    for v, t in CELLS:
        a = anchors[f"{v}-{t}"]
        if stage == "tuning":
            values = [settings(a, "sign", lr, q) for lr, q in itertools.product(LRS, MULT)]
            values.extend(settings(a, "unit", lr) for lr in LRS)
            seed_ids = TUNE
        else:
            assert stage == "holdout"
            values = [settings(a, "sign", FIXED, q) for q in MULT]
            values.extend([a["ca"], a["zero"], a["zero_tuned"]])
            # Observe disagreement under identity scaling as well as on attenuated trajectories.
            values.append(settings(a, "sign_diagnostic", FIXED, 1.0))
            for reg in ("fixed", "tuned"):
                best = frozen[f"{v}-{t}"][reg]
                for m in ("sign", "norm", "unit", "off"):
                    pick = best["sign" if m == "norm" else m]
                    values.append(settings(a, m, pick["lr"], pick["q"]))
            seed_ids = seeds(v, t)
        for rec, s in itertools.product(values, seed_ids):
            row = candidate(v, t, rec, s)
            rows[row["id"]] = row
    return sorted(rows.values(), key=lambda x: (-x["vocab"], x["id"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "drive"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        setup(root, args.revision)
    else:
        drive(root, 1, 112, stages=("tuning", "holdout"), build_rows=rows_for, prefix="sign", walltime="00:12:00")
